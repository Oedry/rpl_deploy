#!/usr/bin/env python3
"""m4_cmd_bridge.py — pont de commande autonome ROS 2 -> contrôleur RPL (M4.1).

Le contrôleur natif RPL reste l'unique contrôleur de locomotion : ce pont ne
transmet QUE des consignes de vitesse (vx, wz) via une mailbox thread-safe.
Il n'écrite jamais les articulations ni target_cmd lui-même : c'est le thread
simulateur (LocomotionController.step, 50 Hz) qui consomme un snapshot cohérent.

Architecture (REPORT_M4.md §architecture) :
  ROS 2 /cmd_vel (Twist) ──▶ callback (thread ROS, mailbox verrouillée uniquement)
  /g1_pipeline/mission_mode (String) ──▶ arbitrage manuel | autonome
  thread simulateur ──▶ snapshot() ──▶ validation/limites/watchdog ──▶ target_cmd

Règles :
  - vy NON supporté par rpl_lane.step() (forcé à 0) : toute commande latérale
    non nulle est REJETÉE entièrement (compteur + statut), jamais convertie ;
  - limites PROVISOIRES (config cmd_bridge) : clamp vx/wz traçable ;
  - watchdog temps mural monotone (time.monotonic(), indépendant du temps sim) :
    expiration -> plus aucune réutilisation de commande, stratégie d'arrêt
    explicite côté contrôleur (stance forcée, PAS un simple cmd_vel=0) ;
  - changement de mode -> mailbox vidée : une commande ancienne n'est jamais
    réutilisée après un changement de mode ;
  - démarrage en mode manual (config session.default_mode) ;
  - aucun traitement bloquant dans le callback (mailbox uniquement).
"""
from __future__ import annotations

import json
import math
import os
import threading
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

DEFAULT_CFG = {
    "cmd_topic": "/cmd_vel",
    "mode_topic": "/g1_pipeline/mission_mode",
    "status_topic": "/g1_pipeline/cmd_status",
    "watchdog_timeout_s": 0.5,      # provisional : à caractériser (M5a)
    "stand_settle_s": 1.0,          # provisional : délai avant stance forcée
    "vx_max_m_s": 0.5,              # borne haute validée M5a (vx=0.5 PUR)
    "wz_max_rad_s": 0.4,            # validé M5a (rotation sur place wz<=0.4) ;
                                    # 0.8 NON caractérisé (chute E2E observée)
    "vy_eps": 1e-3,
    # PROVISOIRE — enveloppe COMBINÉE vx/wz, PAS caractérisée physiquement :
    # à wz=wz_max, vx est plafonné à vx_max * combo_vx_scale_at_max_wz
    # (interpolation linéaire entre 0 et wz_max). Justification : E2E
    # m5_sim8 t≈242 s — vx=0.45 + wz=±0.4 alternés -> bond (z 0.76->0.92)
    # puis chute. M5a a validé les limites PURES, pas la combinaison.
    "combo_vx_scale_at_max_wz": 0.5,
    # PROVISOIRE — cap de lacet en VIRAGE EN MARCHE (vx et wz simultanés) ;
    # la rotation sur place (vx=0) garde wz_max. Justification : chute E2E
    # m5_sim9 t≈319 s — vx≈0.41 + wz≈0.15 ont suffi à déstabiliser.
    "wz_transit_max_rad_s": 0.25,
}


def _load_cmd_config(config_path: str = "") -> dict:
    import yaml
    path = config_path or os.environ.get(
        "PAD_INTEGRATION_CONFIG",
        os.path.join(REPO_ROOT, "integration", "config", "integrated_session.yaml"))
    cfg = dict(DEFAULT_CFG)
    try:
        with open(path) as f:
            full = yaml.safe_load(f) or {}
    except OSError:
        return cfg
    block = full.get("cmd_bridge", {}) or {}
    for k in DEFAULT_CFG:
        if k in block and block[k] is not None:
            cfg[k] = block[k]
    #Override env : PAD_WATCHDOG_TIMEOUT_S (mission M5 : le scan_manager
    # marque des pauses légitimes entre waypoints / pendant la stabilisation ;
    # 0.5 s est calibré pour la cadence manette, 5 s couvre ces pauses tout
    # en détectant un publisher mort).
    if os.environ.get("PAD_WATCHDOG_TIMEOUT_S"):
        try:
            cfg["watchdog_timeout_s"] = float(os.environ["PAD_WATCHDOG_TIMEOUT_S"])
        except ValueError:
            pass
    # Overrides env limites de commande (M5c) : PAD_VX_MAX_M_S /
    # PAD_WZ_MAX_RAD_S. Usage : borne la mission à l'enveloppe VALIDÉE M5a
    # (rotation sur place wz<=0.4 ; wz=0.8 NON caractérisé — chute observée
    # en E2E avec renversement wz +0.64/-0.80, cf. M5_INTEGRATION_REPORT).
    for env_key, cfg_key in (("PAD_VX_MAX_M_S", "vx_max_m_s"),
                             ("PAD_WZ_MAX_RAD_S", "wz_max_rad_s"),
                             ("PAD_COMBO_VX_SCALE", "combo_vx_scale_at_max_wz"),
                             ("PAD_WZ_TRANSIT_MAX", "wz_transit_max_rad_s")):
        if os.environ.get(env_key):
            try:
                cfg[cfg_key] = float(os.environ[env_key])
            except ValueError:
                pass
    return cfg


class M4CmdBridge:
    """Mailbox de commande autonome ROS 2. Thread simulateur : snapshot()/debug_state().
    Thread ROS : callbacks + publication de statut. Jamais l'inverse."""

    def __init__(self, config_path: str = ""):
        self._cfg = _load_cmd_config(config_path)
        self._lock = threading.Lock()
        self._cmd = {"vx": 0.0, "vy": 0.0, "wz": 0.0, "seq": 0, "clamped": False}
        # Source manuelle UI (M5d) : /cmd_vel_manual — consommée par le chemin
        # manuel du contrôleur quand la manette est absente/neutre.
        self._manual = None  # {"vx","wz","stamp"} | None
        self._estop = False
        self._last_stamp = -1e9            # time.monotonic() du dernier /cmd_vel accepté
        self._mode = "manual"              # manual | autonomous (jamais les deux)
        self._counters = {"received": 0, "accepted": 0, "rejected_lateral": 0,
                          "rejected_out_of_mode": 0, "clamped": 0, "mode_changes": 0,
                          "manual_accepted": 0, "estop_count": 0}
        self._stop = threading.Event()
        self.quit_requested = False
        self._we_initialized_rclpy = False

        import rclpy
        from geometry_msgs.msg import Twist
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from std_msgs.msg import String

        try:
            rclpy.init(args=None)
            self._we_initialized_rclpy = True
        except RuntimeError:
            pass  # déjà initialisé (ex. pont M3 dans le même process)
        self._node = Node("m4_cmd_bridge")
        n = self._node
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        n.create_subscription(Twist, self._cfg["cmd_topic"], self._on_cmd_vel, qos)
        n.create_subscription(String, self._cfg["mode_topic"], self._on_mode, qos)
        from geometry_msgs.msg import Twist
        n.create_subscription(
            Twist,
            self._cfg.get("manual_cmd_topic", "/cmd_vel_manual"),
            self._on_cmd_vel_manual, 5)
        from std_msgs.msg import Bool as _Bool
        n.create_subscription(_Bool, "/estop", self._on_estop, 5)
        self._pub_status = n.create_publisher(String, self._cfg["status_topic"], qos)
        self._node.declare_parameter("watchdog_timeout_s", float(self._cfg["watchdog_timeout_s"]))
        self._node.declare_parameter("vx_max_m_s", float(self._cfg["vx_max_m_s"]))
        self._node.declare_parameter("wz_max_rad_s", float(self._cfg["wz_max_rad_s"]))
        self._node.declare_parameter("combo_vx_scale_at_max_wz",
                                     float(self._cfg["combo_vx_scale_at_max_wz"]))
        self._node.declare_parameter("wz_transit_max_rad_s",
                                     float(self._cfg["wz_transit_max_rad_s"]))

        self._thr_ros = threading.Thread(target=self._ros_loop, name="m4-cmd", daemon=True)
        self._thr_ros.start()
        print(
            f"[M4] pont de commande actif : cmd={self._cfg['cmd_topic']} "
            f"(vx ±{self._cfg['vx_max_m_s']} m/s, wz ±{self._cfg['wz_max_rad_s']} rad/s "
            f"PROVISOIRE, vy rejeté), mode={self._cfg['mode_topic']}, "
            f"watchdog={self._cfg['watchdog_timeout_s']} s, statut={self._cfg['status_topic']}",
            flush=True)

    # ------------------------------------------------------------------ ROS
    def _ros_loop(self) -> None:
        import rclpy
        from std_msgs.msg import String
        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(self._node)
        last_pub = 0.0
        try:
            while not self._stop.is_set():
                executor.spin_once(timeout_sec=0.05)
                now = time.monotonic()
                if now - last_pub >= 0.2:  # statut 5 Hz
                    last_pub = now
                    msg = String()
                    msg.data = json.dumps(self.debug_state())
                    self._pub_status.publish(msg)
        except Exception:
            if not self._stop.is_set():
                import traceback
                traceback.print_exc()

    def _on_cmd_vel(self, msg) -> None:
        """Callback ROS : mailbox uniquement (aucun calcul lourd, aucun accès MjData)."""
        self._counters["received"] += 1
        vx, vy, wz = float(msg.linear.x), float(msg.linear.y), float(msg.angular.z)
        if not all(math.isfinite(v) for v in (vx, vy, wz)):
            return  # NaN/Inf : ignoré (commande invalide)
        with self._lock:
            if self._mode != "autonomous":
                self._counters["rejected_out_of_mode"] += 1
                return
            if abs(vy) > float(self._cfg["vy_eps"]):
                self._counters["rejected_lateral"] += 1
                self._last_stamp = time.monotonic()  # la lane est « vivante » mais refusée
                return
            clamped = False
            vx_max = float(self._cfg["vx_max_m_s"])
            wz_max = float(self._cfg["wz_max_rad_s"])
            if abs(vx) > vx_max:
                vx = _clamp(vx, vx_max)
                clamped = True
            if abs(wz) > wz_max:
                wz = _clamp(wz, wz_max)
                clamped = True
            # Enveloppe combinée PROVISOIRE (cf. DEFAULT_CFG) : en virage en
            # marche (vx et wz simultanés), cap du lacet puis réduction de
            # la vitesse linéaire selon le budget de virage.
            combo = float(self._cfg["combo_vx_scale_at_max_wz"])
            if abs(vx) > 1e-3 and abs(wz) > 1e-3:
                wz_transit = float(self._cfg["wz_transit_max_rad_s"])
                if abs(wz) > wz_transit:
                    wz = _clamp(wz, wz_transit)
                    clamped = True
            wz_frac = abs(wz) / wz_max if wz_max > 0 else 0.0
            vx_max_combo = vx_max * (1.0 - (1.0 - combo) * wz_frac)
            if abs(vx) > vx_max_combo:
                vx = _clamp(vx, vx_max_combo)
                clamped = True
            if clamped:
                self._counters["clamped"] += 1
            self._cmd = {"vx": vx, "vy": 0.0, "wz": wz, "seq": self._cmd["seq"] + 1,
                         "clamped": clamped}
            self._last_stamp = time.monotonic()
            self._counters["accepted"] += 1

    def _on_cmd_vel_manual(self, msg) -> None:
        """Callback ROS : conduite manuelle UI (M5d). Mailbox uniquement.

        Rejeté si estop actif ; vy rejeté (non supporté) ; clamp identique à
        la voie autonome (limites + enveloppes combinées PROVISOIRES)."""
        vx, vy, wz = float(msg.linear.x), float(msg.linear.y), float(msg.angular.z)
        if not all(math.isfinite(v) for v in (vx, vy, wz)):
            return
        with self._lock:
            if self._estop:
                return
            if abs(vy) > float(self._cfg["vy_eps"]):
                self._counters["rejected_lateral"] += 1
                return
            vx_max = float(self._cfg["vx_max_m_s"])
            wz_max = float(self._cfg["wz_max_rad_s"])
            vx = _clamp(vx, vx_max)
            wz = _clamp(wz, wz_max)
            combo = float(self._cfg["combo_vx_scale_at_max_wz"])
            if abs(vx) > 1e-3 and abs(wz) > 1e-3:
                wz_transit = float(self._cfg["wz_transit_max_rad_s"])
                wz = _clamp(wz, wz_transit)
            wz_frac = abs(wz) / wz_max if wz_max > 0 else 0.0
            vx = _clamp(vx, vx_max * (1.0 - (1.0 - combo) * wz_frac))
            self._manual = {"vx": vx, "wz": wz, "stamp": time.monotonic()}
            self._counters["manual_accepted"] += 1

    def _on_estop(self, msg) -> None:
        """Callback ROS : arrêt d'urgence opérateur (/estop Bool).

        True -> mailbox autonome et manuelle purgées, mode rendu au manuel ;
        False -> relâche l'estop (ni le simulateur ni le contrôleur ne sont
        touchés directement : l'arrêt passe par la stance du contrôleur)."""
        active = bool(msg.data)
        with self._lock:
            if active and not self._estop:
                self._counters["estop_count"] += 1
            self._estop = active
            if active:
                self._cmd = {"vx": 0.0, "vy": 0.0, "wz": 0.0,
                             "seq": self._cmd["seq"] + 1, "clamped": False}
                self._manual = None
                if self._mode != "manual":
                    self._mode = "manual"
                    self._counters["mode_changes"] += 1

    def manual_snapshot(self) -> dict | None:
        """Dernière commande manuelle UI si fraîche (timeout mural), sinon None.

        Consommé par le chemin manuel du contrôleur (50 Hz) : l'UI ne pilote
        que si la manette est absente/neutre — jamais de concurrence."""
        timeout = float(self._cfg.get("manual_timeout_s", 0.5))
        with self._lock:
            if self._estop or self._manual is None:
                return None
            if time.monotonic() - self._manual["stamp"] > timeout:
                return None
            return {"vx": self._manual["vx"], "wz": self._manual["wz"]}

    def _on_mode(self, msg) -> None:
        req = str(msg.data).strip().lower()
        if req in ("manual", "autonomous"):
            self.set_mode(req)
        else:
            with self._lock:
                self._counters["rejected_out_of_mode"] += 1

    # ------------------------------------------------------- arbitrage / API
    def set_mode(self, mode: str) -> None:
        with self._lock:
            if self._mode != mode:
                self._mode = mode
                self._cmd = {"vx": 0.0, "vy": 0.0, "wz": 0.0,
                             "seq": self._cmd["seq"] + 1, "clamped": False}
                self._counters["mode_changes"] += 1

    def get_mode(self) -> str:
        with self._lock:
            return self._mode

    @property
    def stand_settle_s(self) -> float:
        """Délai avant stance forcée après expiration watchdog (consommé par le contrôleur)."""
        return float(self._cfg["stand_settle_s"])

    def snapshot(self) -> dict:
        """Consommé par le thread simulateur (50 Hz). Le watchdog est évalué en
        temps mural monotone : il expirera même si le temps simulé est arrêté."""
        timeout = float(self._cfg["watchdog_timeout_s"])
        with self._lock:
            mode = self._mode
            age = (time.monotonic() - self._last_stamp) if self._last_stamp > 0 else float("inf")
            cmd = dict(self._cmd)
            estop = self._estop
        return {
            "mode": mode,
            "vx": cmd["vx"], "vy": cmd["vy"], "wz": cmd["wz"],
            "seq": cmd["seq"], "clamped": cmd["clamped"],
            "watchdog_expired": mode == "autonomous" and age > timeout,
            "last_cmd_age_s": age if age != float("inf") else -1.0,
            "estop": estop,
        }

    def debug_state(self) -> dict:
        with self._lock:
            mode = self._mode
            age = (time.monotonic() - self._last_stamp) if self._last_stamp > 0 else -1.0
            cmd = dict(self._cmd)
            counters = dict(self._counters)
        return {
            "mode": mode,
            "watchdog": "expired" if (mode == "autonomous" and
                                      age > float(self._cfg["watchdog_timeout_s"])) else "ok",
            "estop": self._estop,
            "watchdog_timeout_s": float(self._cfg["watchdog_timeout_s"]),
            "last_cmd": {k: cmd[k] for k in ("vx", "vy", "wz")},
            "last_cmd_age_s": round(age, 3) if age >= 0 else -1.0,
            "counters": counters,
            "limits_provisional": {"vx_max_m_s": float(self._cfg["vx_max_m_s"]),
                                   "wz_max_rad_s": float(self._cfg["wz_max_rad_s"]),
                                   "combo_vx_scale_at_max_wz":
                                       float(self._cfg["combo_vx_scale_at_max_wz"]),
                                   "wz_transit_max_rad_s":
                                       float(self._cfg["wz_transit_max_rad_s"])},
        }

    def close(self) -> None:
        self._stop.set()
        self._thr_ros.join(timeout=2.0)
        try:
            self._node.destroy_node()
        except Exception:
            pass
        if self._we_initialized_rclpy:
            import rclpy
            try:
                rclpy.shutdown()
            except Exception:
                pass
        print("[M4] pont de commande arrêté.", flush=True)


def _clamp(v: float, lim: float) -> float:
    return max(-lim, min(lim, v))
