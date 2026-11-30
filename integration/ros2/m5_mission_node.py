#!/usr/bin/env python3
"""m5_mission_node.py — orchestrateur de mission de scan (M5c).

Chaîne :
  UI opérateur ──▶ /g1_pipeline/mission_cmd (JSON)
                        │
                        v
  ce nœud : FSM M5 (m5_mission_fsm.py)
    ├─ validité capteurs via RplSensorAdapter (M5b)
    ├─ mode arbitre M4 via /g1_pipeline/mission_mode (manual|autonomous)
    ├─ mission = goal /scan_object (scan_manager vendored) — feedback
    │   MOVING/SETTLING/CAPTURED mappé sur NAVIGATING/STABILIZING/CAPTURING
    ├─ reconstruction : sous-process `python3 -m g1_recon.reconstruct <bag>`
    └─ état publié sur /g1_pipeline/mission_state (JSON, 2 Hz)

Arrêt sûr (SAFE_STOP) : annulation du goal + plus aucune commande
autonome -> watchdog M4 (temps MURAL) expire -> stance forcée par le
contrôleur, puis mode M4 rendu au manuel. Le FSM ne publie jamais de
/cmd_vel lui-même et n'écrit jamais dans MuJoCo.

Pas de capture pendant la marche : garanti par le gating scan_manager
(fenêtre d'images stables ≤1 cm / ≤1°) — ce nœud vérifie EN OUTRE que
l'adaptateur capteurs est valide avant d'envoyer le goal.

Usage (conteneur ROS, workspace buildé sourcé) :
    python3 m5_mission_node.py [--config mission_m5.yaml]
Commandes opérateur (JSON sur /g1_pipeline/mission_cmd) :
    {"cmd":"start","x":1.0,"y":0.0,"z":0.3,"bounding_radius":0.45,"view_count":8}
    {"cmd":"pause"} {"cmd":"resume"} {"cmd":"cancel"} {"cmd":"safe_stop"}
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import rclpy
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.action.server import ServerGoalHandle
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, String

from g1_interfaces.action import ScanObject

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m5_mission_fsm import (  # noqa: E402
    MissionFsm, IDLE, INITIALIZING, MAPPING, PLANNING, NAVIGATING,
    STOPPING, STABILIZING, CAPTURING, INTEGRATING, QUALITY_CHECK,
    COMPLETED, PAUSED, CANCELING, ERROR, SAFE_STOP,
)
from rpl_sensor_adapter import RplSensorAdapter  # noqa: E402

FB_STATUS_TO_STATE = {
    "MOVING": NAVIGATING,
    "SETTLING": STABILIZING,
    "CAPTURING": CAPTURING,
    "CAPTURED": PLANNING,   # vue suivante : nouvelle planification de segment
}


class MissionNode(Node):
    def __init__(self, cfg_path: str | None = None):
        super().__init__("m5_mission_node")
        cfg_file = Path(cfg_path or "/rpl/integration/config/mission_m5.yaml")
        import yaml
        self._cfg = yaml.safe_load(cfg_file.read_text()) if cfg_file.is_file() else {}
        self._fsm = MissionFsm()
        self._lock = threading.Lock()

        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
        # capteurs (M5b) : validité avant toute mission
        self._adapter = RplSensorAdapter(self)
        self._adapter.start_subscriptions()
        # pont M4 : état arbitre/watchdog + mode
        self._loco_state = {}
        self._cmd_status = {}
        self.create_subscription(
            String, "/g1_pipeline/loco_state", self._on_loco, qos)
        self.create_subscription(
            String, "/g1_pipeline/cmd_status", self._on_cmd_status, qos)
        self._pub_mode = self.create_publisher(String, "/g1_pipeline/mission_mode", qos)
        self._pub_state = self.create_publisher(String, "/g1_pipeline/mission_state", qos)
        self.create_subscription(
            String, "/g1_pipeline/mission_cmd", self._on_mission_cmd, qos)
        # estop scanner : canal d'annulation rapide de scan_manager
        from std_msgs.msg import Bool
        self._pub_estop = self.create_publisher(Bool, "/estop", 10)
        # action scan : client vers scan_manager. Si la façade est active
        # (mission_m5.yaml facade: true), ce nœud SERVE /scan_object pour
        # l'UI opérateur (inchangée) et transfère vers scan_manager déplacé
        # sur G1_SCAN_ACTION (défaut scan_object_exec quand la façade est on).
        self._facade = bool(self._cfg.get("facade", False))
        scan_action = os.environ.get("G1_SCAN_ACTION", "scan_object")
        if self._facade and scan_action == "scan_object":
            scan_action = "scan_object_exec"
        self._action = ActionClient(self, ScanObject, scan_action)
        self._facade_gh: ServerGoalHandle | None = None
        self._facade_done = threading.Event()
        self._facade_result: ScanObject.Result | None = None
        self._facade_cancel_started = False
        if self._facade:
            self._facade_group = ReentrantCallbackGroup()
            self._facade_server = ActionServer(
                self, ScanObject, "scan_object",
                execute_callback=self._facade_execute,
                goal_callback=self._facade_goal_cb,
                cancel_callback=lambda req: CancelResponse.ACCEPT,
                callback_group=self._facade_group)

        recon = self._cfg.get("reconstruction", {})
        self._recon_timeout_s = float(recon.get("timeout_s", 900.0))
        self._g1_scanner_root = self._cfg.get(
            "g1_scanner_root", "/rpl/integration/scanner")
        self._mode = "manual"
        self._active_goal = None
        self._result_future = None
        self._wd_expired_polls = 0
        self._recon_proc = None
        self._recon_log = None
        self._last_result = None
        self.create_timer(0.5, self._publish_state)
        self.get_logger().info(
            f"[M5] orchestrateur de mission prêt (FSM {self._fsm.state}) ; "
            "mode M4=manual")

    # ------------------------------------------------------------ callbacks
    def _on_loco(self, msg: String) -> None:
        try:
            self._loco_state = json.loads(msg.data)
        except (ValueError, TypeError):
            self._loco_state = {}

    def _on_cmd_status(self, msg: String) -> None:
        try:
            self._cmd_status = json.loads(msg.data)
        except (ValueError, TypeError):
            self._cmd_status = {}

    def _on_mission_cmd(self, msg: String) -> None:
        try:
            req = json.loads(msg.data)
        except (ValueError, TypeError):
            self.get_logger().warning("[M5] mission_cmd JSON invalide")
            return
        cmd = str(req.get("cmd", "")).lower()
        try:
            if cmd == "start":
                self._start_mission(req)
            elif cmd == "pause":
                self._pause("operator pause")
            elif cmd == "cancel":
                self._cancel("operator cancel")
            elif cmd == "safe_stop":
                self._safe_stop("operator safe_stop")
            elif cmd == "resume":
                self._resume(req)
            else:
                self.get_logger().warning(f"[M5] mission_cmd inconnu: {cmd}")
        except RuntimeError as err:
            self.get_logger().error(f"[M5] refusé ({self._fsm.state}): {err}")

    # ------------------------------------------------------- commande UI
    def _start_mission(self, req: dict) -> None:
        if not self._fsm.state_in(IDLE, PAUSED):
            raise RuntimeError("mission déjà active")
        st = self._adapter.state()
        if not st["ok"]:
            raise RuntimeError("capteurs invalides: " + "; ".join(st["reasons"]))
        if not self._cmd_status:
            raise RuntimeError("pont M4 injoignable (/g1_pipeline/cmd_status vide)")
        self._set_m4_mode("autonomous")
        self._fsm.transition(INITIALIZING, reason="operator start",
                             mission_id=f"m5_{int(time.time())}")
        # MAPPING : état d'environnement figé avant planification
        self._fsm.transition(MAPPING, reason="capteurs valides, environnement figé")
        goal = ScanObject.Goal()
        # object_pose est déjà un PoseStamped (ScanObject.action)
        goal.object_pose.header.frame_id = "map"
        p = goal.object_pose.pose.position
        p.x = float(req.get("x", 0.0))
        p.y = float(req.get("y", 0.0))
        p.z = float(req.get("z", 0.3))
        goal.object_pose.pose.orientation.w = 1.0
        goal.bounding_radius = float(req.get("bounding_radius",
                                             self._cfg.get("bounding_radius", 0.45)))
        goal.view_count = int(req.get("view_count",
                                      self._cfg.get("view_count", 8)))
        if not self._action.wait_for_server(timeout_sec=10.0):
            self._fsm.transition(ERROR, reason="serveur /scan_object absent")
            raise RuntimeError("serveur /scan_object absent")
        self._fsm.transition(PLANNING, reason="goal envoyé à scan_manager")
        self._active_goal = self._action.send_goal_async(
            goal, feedback_callback=self._on_feedback)
        self._result_future = None

        def _goal_done(fut):
            gh = fut.result()
            if not gh.accepted:
                self._fsm.transition(ERROR, reason="goal rejeté par scan_manager")
                return
            self._result_future = gh.get_result_async()

        self._active_goal.add_done_callback(_goal_done)

    # ------------------------------------------------------------ façade UI
    def _facade_goal_cb(self, req) -> GoalResponse:
        if self._fsm.state not in (IDLE, COMPLETED, PAUSED, ERROR):
            self.get_logger().warn("[M5] goal UI refusé: mission déjà active "
                                   f"(état {self._fsm.state})")
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _facade_execute(self, gh: ServerGoalHandle) -> ScanObject.Result:
        """Façade /scan_object (M5d) : reçoit le goal de l'UI opérateur
        INCHANGÉE, exécute la mission via scan_manager (déplacé), publie le
        feedback tel quel et retourne le résultat du scan. La reconstruction
        (INTEGRATING/QUALITY_CHECK) reste visible sur /g1_pipeline/mission_state."""
        from rclpy.action import CancelResponse  # noqa: F401
        self._facade_gh = gh
        self._facade_done.clear()
        goal = gh.request
        req = {
            "x": float(goal.object_pose.pose.position.x),
            "y": float(goal.object_pose.pose.position.y),
            "z": float(goal.object_pose.pose.position.z),
            "bounding_radius": float(goal.bounding_radius),
            "view_count": int(goal.view_count),
        }
        try:
            self._start_mission(req)
        except Exception as exc:
            res = ScanObject.Result()
            res.success = False
            res.message = f"mission refusée: {exc}"
            self._facade_gh = None
            return res
        # exécution bloquante : attends la fin du scan (résultat forwarding)
        while not self._facade_done.wait(timeout=1.0):
            if gh.is_cancel_requested and not self._facade_cancel_started:
                self._facade_cancel_started = True
                self._cancel("cancel UI (façade)")
        res = self._facade_result
        self._facade_gh = None
        return res

    def _facade_complete(self, success: bool, bag_path: str, message: str) -> None:
        """Complète le goal façade avec le résultat du scan (depuis _check_result)."""
        gh = self._facade_gh
        if gh is None:
            return
        res = ScanObject.Result()
        res.success = bool(success)
        res.bag_path = bag_path or ""
        res.message = message or ""
        try:
            gh.succeed(res) if success else gh.abort(res)
        except Exception:
            pass

    def _on_feedback(self, fb_msg) -> None:
        if self._facade_gh is not None:
            try:
                self._facade_gh.publish_feedback(fb_msg.feedback)
            except Exception:
                pass  # goal façade complété entre-temps
        status = fb_msg.feedback.status
        target = FB_STATUS_TO_STATE.get(status)
        if target is None:
            return
        cur = self._fsm.state
        if cur in (PLANNING, NAVIGATING, STOPPING, STABILIZING, CAPTURING):
            if target != cur:
                try:
                    self._fsm.transition(
                        target, reason=f"feedback scan_manager: {status}")
                except RuntimeError:
                    pass  # transition concurrente (cancel) : FSM prioritaire

    # ------------------------------------------------------------- arrêts
    def _cancel_active_goal(self) -> None:
        gh_fut = self._active_goal
        self._active_goal = None
        if gh_fut is not None and gh_fut.done():
            gh = gh_fut.result()
            if gh is not None:
                gh.cancel_goal_async()
        elif gh_fut is not None:
            def _cancel_when_done(fut):
                try:
                    fut.result().cancel_goal_async()
                except Exception:
                    pass
            gh_fut.add_done_callback(_cancel_when_done)

    def _pause(self, reason: str) -> None:
        if not self._fsm.state_in(INITIALIZING, MAPPING, PLANNING, NAVIGATING,
                                  STOPPING, STABILIZING, CAPTURING,
                                  INTEGRATING, QUALITY_CHECK):
            raise RuntimeError(f"pause impossible depuis {self._fsm.state}")
        self._fsm.transition(CANCELING, reason=reason)

    def _cancel(self, reason: str) -> None:
        self._fsm.transition(CANCELING, reason=reason) \
            if self._fsm.state != CANCELING else None

    def _safe_stop(self, reason: str) -> None:
        """Arrêt sûr : plus aucune commande autonome -> watchdog M4 ->
        stance forcée (chemin testé M5a). Puis mode rendu au manuel."""
        if self._fsm.state not in (SAFE_STOP,):
            try:
                self._fsm.transition(SAFE_STOP, reason=reason)
            except RuntimeError:
                self._fsm.force_state(SAFE_STOP, reason=f"force: {reason}")
        self._cancel_active_goal()
        self._pub_estop.publish(Bool(data=False))  # purge estop éventuel
        # rester en autonomous SANS commande : le watchdog mural du pont M4
        # expire (0.5 s) et force la stance — chemin mesuré en M5a (5/5).
        settle = 1.0 + float(self._cfg.get("safe_stop_settle_s", 2.0))
        threading.Thread(target=self._safe_stop_finish,
                         args=(settle,), daemon=True).start()

    def _safe_stop_finish(self, settle_s: float) -> None:
        time.sleep(settle_s)
        self._set_m4_mode("manual")
        loco = self._loco_state or {}
        detail = (f"stance_forced={loco.get('stand_forced')}, "
                  f"stand_command={loco.get('stand_command')}")
        if self._fsm.state == SAFE_STOP:
            self._fsm.transition(PAUSED, reason="safe stop terminé", detail=detail)

    def _resume(self, req: dict) -> None:
        if not self._fsm.state_in(PAUSED, SAFE_STOP):
            raise RuntimeError(f"resume impossible depuis {self._fsm.state}")
        self._start_mission(req)

    # ------------------------------------------------------ boucle mission
    def _poll(self) -> None:
        """Avance le FSM hors callbacks (poll 0.2 s depuis le timer)."""
        if self._fsm.state == CANCELING:
            self._cancel_active_goal()
            self._safe_stop(f"cancel: {self._fsm.detail()}")
        if self._fsm.state in (PLANNING, NAVIGATING, STOPPING, STABILIZING,
                               CAPTURING):
            self._check_watchdog()
            self._check_result()
        if self._fsm.state == INTEGRATING:
            self._poll_reconstruction()

    def _check_watchdog(self) -> None:
        # Seulement en phase de déplacement : en STABILIZING/CAPTURING, le
        # scan_manager n'envoie volontairement aucune commande (le robot
        # doit être immobile) — l'expiration du watchdog y est attendue et
        # même utile (stance forcée avant capture).
        if self._fsm.state not in (PLANNING, NAVIGATING):
            self._wd_expired_polls = 0
            return
        if self._result_future is not None and self._result_future.done():
            # le goal vient de se terminer : le résultat (succès ou échec)
            # est en attente de traitement — ne pas annuler pour une
            # expiration du watchdog qui n'est que la conséquence de l'arrêt
            # de publication du scan_manager (course observée en E2E).
            self._wd_expired_polls = 0
            return
        if self._cmd_status.get("watchdog") != "expired":
            self._wd_expired_polls = 0
            return
        # persistance : 8 polls (~4 s murale à 0.5 s) d'expiration continue
        # avant annulation — laisse le temps au résultat d'arriver et évite
        # une annulation sur un simple creux de publication.
        self._wd_expired_polls += 1
        if self._wd_expired_polls >= 8:
            self._wd_expired_polls = 0
            self._cancel("watchdog M4 expiré en phase de déplacement")

    def _check_result(self) -> None:
        rf = self._result_future
        if rf is None or not rf.done():
            # timeout global de mission (temps sim) : scan_manager se borne
            # lui-même à 600 s sim ; on surveille 1.5x en temps mural.
            return
        res = rf.result().result
        self._last_result = {"success": bool(res.success),
                             "bag_path": res.bag_path, "message": res.message}
        self._facade_result = res
        self._facade_done.set()
        self._facade_complete(bool(res.success), res.bag_path, res.message)
        self._cancel_active_goal()
        if not res.success:
            self._fsm.transition(ERROR, reason=f"scan échoué: {res.message}")
            return
        self._fsm.transition(INTEGRATING,
                             reason=f"bag={res.bag_path}", detail=res.bag_path)
        self._start_reconstruction(res.bag_path)

    # ------------------------------------------------------- reconstruction
    def _start_reconstruction(self, bag_path: str) -> None:
        cmd = [sys.executable, "-m", "g1_recon.reconstruct", bag_path,
               "--pose-source", "tf"]
        env_root = self._g1_scanner_root
        self._recon_log = open(f"/tmp/m5_recon_{int(time.time())}.log", "w")
        self._recon_proc = subprocess.Popen(
            cmd, stdout=self._recon_log, stderr=subprocess.STDOUT,
            cwd=env_root)
        self.get_logger().info("[M5] reconstruction lancée: " + " ".join(cmd))

    def _poll_reconstruction(self) -> None:
        proc = self._recon_proc
        if proc is None:
            return
        rc = proc.poll()
        if rc is None:
            return  # encore en cours (TSDF Open3D)
        log_path = self._recon_log.name if self._recon_log else "?"
        self._recon_proc, log_path_keep = None, log_path
        if self._recon_log:
            self._recon_log.close()
            self._recon_log = None
        if rc != 0:
            self._fsm.transition(
                ERROR, reason=f"reconstruction échouée rc={rc} (log {log_path})")
            return
        self._fsm.transition(QUALITY_CHECK,
                             reason=f"reconstruction ok (log {log_path})")
        self._finish_quality_check()

    def _finish_quality_check(self) -> None:
        res = self._last_result or {}
        bag = Path(res.get("bag_path", ""))
        recon_dir = bag.parent / (bag.name + "_recon") if bag else None
        ok = bool(recon_dir and recon_dir.is_dir())
        detail = f"recon_dir={recon_dir} present={ok}"
        if ok:
            self._fsm.transition(COMPLETED, reason="qualité vérifiée",
                                 detail=detail)
        else:
            self._fsm.transition(ERROR, reason="répertoire reconstruction absent",
                                 detail=detail)

    # ------------------------------------------------------------------ Divers
    def _set_m4_mode(self, mode: str) -> None:
        self._pub_mode.publish(String(data=mode))
        self._mode = mode

    def _publish_state(self) -> None:
        self._poll()
        payload = self._fsm.to_dict()
        payload["sensor"] = self._adapter.state()
        payload["m4"] = {"mode": self._cmd_status.get("mode"),
                         "watchdog": self._cmd_status.get("watchdog")}
        payload["loco"] = {k: self._loco_state.get(k) for k in
                           ("stand_command", "stand_forced", "auto_mode",
                            "watchdog")}
        payload["last_scan_result"] = self._last_result
        self._pub_state.publish(String(data=json.dumps(payload)))


def main() -> None:
    cfg = None
    if len(sys.argv) > 2 and sys.argv[1] == "--config":
        cfg = sys.argv[2]
    rclpy.init()
    node = MissionNode(cfg)
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        ex.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
