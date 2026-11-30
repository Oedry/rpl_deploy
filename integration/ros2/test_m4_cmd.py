#!/usr/bin/env python3
"""test_m4_cmd.py — tests d'intégration M4.1 : pont de commande, arbitrage,
watchdog, limites, mouvement autonome contrôlé.

Exécution (conteneur g1_scan:m2, ROS_DOMAIN_ID dédié, depuis la racine) :
  MUJOCO_GL=egl PAD_ALLOW_NO_PAD=1 ROS_DOMAIN_ID=77 \
    python3 integration/ros2/test_m4_cmd.py

Partie A (unitaire, sans simulation) : sémantique mailbox / clamp / rejet vy /
watchdog / vidage au changement de mode.
Partie B (intégration, session réelle headless en temps réel) : scénario
complet — manuel, passage autonome, marche avant, arrêt, rotation, clamp,
rejet latéral, expiration watchdog + stance forcée, reprise, retour manuel,
estop en marche (P6.D : stand->0 malgré commandes continues, arrêt, pas de chute).
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from types import SimpleNamespace

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "integration", "ros2"))
sys.path.insert(0, os.path.join(REPO, "deploy", "deploy_mujoco"))

RESULTS = []


def check(name: str, cond: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""), flush=True)


# ================================================================ partie A
def unit_tests() -> None:
    from m4_cmd_bridge import M4CmdBridge

    bridge = M4CmdBridge(config_path=os.path.join(REPO, "integration", "config", "integrated_session.yaml"))

    def cmd(vx=0.0, vy=0.0, wz=0.0):
        return SimpleNamespace(linear=SimpleNamespace(x=vx, y=vy), angular=SimpleNamespace(z=wz))

    # mode par défaut = manual : commande ignorée
    bridge._on_cmd_vel(cmd(vx=0.3))
    snap = bridge.snapshot()
    check("A1 mode manual par défaut", snap["mode"] == "manual")
    check("A2 cmd ignorée hors mode autonome", snap["vx"] == 0.0 and
          bridge.debug_state()["counters"]["rejected_out_of_mode"] == 1)

    # changement de mode -> mailbox vidée (pas de commande ancienne réutilisée)
    bridge.set_mode("autonomous")
    bridge._on_cmd_vel(cmd(vx=0.4))
    bridge.set_mode("manual")
    bridge.set_mode("autonomous")
    snap = bridge.snapshot()
    check("A3 mailbox vidée au changement de mode", snap["vx"] == 0.0)

    # commande autonome acceptée
    bridge._on_cmd_vel(cmd(vx=0.2, wz=0.1))
    snap = bridge.snapshot()
    check("A4 commande autonome acceptée", snap["vx"] == 0.2 and snap["wz"] == 0.1 and snap["seq"] > 0)
    check("A5 watchdog alimenté", snap["watchdog_expired"] is False)

    # vy rejeté entièrement (jamais converti)
    bridge._on_cmd_vel(cmd(vx=0.2, vy=0.2))
    snap = bridge.snapshot()
    check("A6 commande latérale rejetée", snap["vx"] == 0.2 and snap["vy"] == 0.0 and
          bridge.debug_state()["counters"]["rejected_lateral"] == 1)

    # clamp traçable (limites validées M5a) + enveloppes combinées PROVISOIRES :
    # wz=9 -> 0.4 (max), virage en marche -> cap transit 0.25, combo
    # wz_frac=0.625 -> vx <= 0.5*(1-0.5*0.625)=0.34375
    bridge._on_cmd_vel(cmd(vx=5.0, wz=9.0))
    snap = bridge.snapshot()
    check("A7 clamp vx/wz + enveloppes combinées",
          abs(snap["vx"] - 0.34375) < 1e-6 and abs(snap["wz"] - 0.25) < 1e-6
          and snap["clamped"] is True,
          f"vx={snap['vx']} wz={snap['wz']}")

    # enveloppe combinée : interpolation linéaire vx_max selon wz
    bridge._on_cmd_vel(cmd(vx=0.5, wz=0.2))   # wz=0.2 < cap 0.25 : inchangé ;
    # combo wz_frac=0.5 -> vx <= 0.5*(1-0.5*0.5)=0.375
    snap = bridge.snapshot()
    check("A7b combo wz=0.2 -> vx<=0.375 (pas de cap transit)",
          abs(snap["vx"] - 0.375) < 1e-6 and abs(snap["wz"] - 0.2) < 1e-6,
          f"vx={snap['vx']} wz={snap['wz']}")
    bridge._on_cmd_vel(cmd(vx=0.5, wz=0.0))   # wz=0 -> vx jusqu'à 0.5
    snap = bridge.snapshot()
    check("A7c combo wz=0 -> vx=0.5", snap["vx"] == 0.5 and snap["clamped"] is False)
    bridge._on_cmd_vel(cmd(vx=0.0, wz=0.4))   # rotation PURE (vx=0) : wz non capé
    snap = bridge.snapshot()
    check("A7d rotation pure : wz=max inchangé", snap["wz"] == 0.4)

    # watchdog temps mural : last_stamp ancien -> expiré
    bridge._last_stamp = time.monotonic() - 10.0
    snap = bridge.snapshot()
    check("A8 watchdog expiré (temps mural)", snap["watchdog_expired"] is True)
    bridge._last_stamp = time.monotonic()

    # NaN/Inf ignorés (delta de compteur : robuste aux cas A7 ajoutés)
    n0 = bridge.debug_state()["counters"]["accepted"]
    bridge._on_cmd_vel(cmd(vx=float("nan")))
    check("A9 commande NaN ignorée",
          bridge.debug_state()["counters"]["accepted"] == n0)

    # mode inconnu rejeté
    bridge._on_mode(SimpleNamespace(data="turbo"))
    check("A10 mode inconnu rejeté", bridge.get_mode() == "autonomous")

    bridge.close()


# ================================================================ partie B
def integration_tests() -> None:
    import rclpy
    try:
        rclpy.init(args=None)   # la partie A a fermé le contexte
    except RuntimeError:
        pass
    from geometry_msgs.msg import Twist
    from m4_stab_sim import run_sim
    from std_msgs.msg import String

    rows = {}

    def _sim():
        try:
            rows.update(run_sim(
                40.0, os.environ.get("M4_TEST_CSV", ""), realtime=True, live=rows))
        except Exception as exc:   # surface l'erreur, ne pas laisser un fil muet
            import traceback
            rows["error"] = repr(exc)
            traceback.print_exc()

    sim_thread = threading.Thread(target=_sim, daemon=True)
    sim_thread.start()

    # nœud de test : statut + publishers
    statuses = []
    node = rclpy.create_node("m4_cmd_test")
    node.create_subscription(
        String, "/g1_pipeline/cmd_status",
        lambda m: statuses.append(json.loads(m.data)), 10)
    spin_stop = threading.Event()
    threading.Thread(target=lambda: _spin(node, spin_stop), daemon=True).start()
    pub = node.create_publisher(Twist, "/cmd_vel", 10)
    pub_mode = node.create_publisher(String, "/g1_pipeline/mission_mode", 10)

    # attente découverte DDS + démarrage sim (statut reçu)
    t0 = time.monotonic()
    while not statuses and time.monotonic() - t0 < 15.0:
        time.sleep(0.1)
    check("B0 statut du pont reçu", bool(statuses))
    time.sleep(3.0)  # init loco (modèle + ONNX) : le robot stance en manuel

    # base temporelle : temps SIM courant (les fenêtres sont relatives)
    t_base = rows.get("rows", [(0.0,)])[-1][0]

    def send(vx=0.0, vy=0.0, wz=0.0, dur=1.0, rate=10.0):
        n = max(1, int(dur * rate))
        for _ in range(n):
            m = Twist()
            m.linear.x, m.linear.y, m.angular.z = vx, vy, wz
            pub.publish(m)
            time.sleep(1.0 / rate)

    def set_mode(mode: str) -> None:
        m = String()
        m.data = mode
        pub_mode.publish(m)
        time.sleep(0.3)

    def w(a: float, b: float):
        return [r for r in rows.get("rows", []) if t_base + a <= r[0] <= t_base + b]

    def wait_until_sim(rel_end: float, timeout: float = 20.0) -> bool:
        t_deadline = time.monotonic() + timeout
        while time.monotonic() < t_deadline:
            rs = rows.get("rows", [])
            if rs and rs[-1][0] >= t_base + rel_end:
                return True
            time.sleep(0.05)
        return False

    def hspeed(rows_win) -> float:
        if len(rows_win) < 5:
            return 1.0
        return max(abs(rows_win[i + 1][2] - rows_win[i][2]) / max(rows_win[i + 1][0] - rows_win[i][0], 1e-3)
                   for i in range(len(rows_win) - 1))

    COL = {"z": 1, "x": 2, "y": 3, "yaw": 6, "stand": 10, "mode": 24, "wd": 25}

    # B1 : phase manuelle initiale (avant passage autonome)
    w_pre = [r for r in rows.get("rows", []) if r[0] <= t_base]
    check("B1 phase initiale en mode manual", bool(w_pre) and all(r[COL["mode"]] == "manual" for r in w_pre))

    # B2 : passage autonome + commandes nulles -> immobile, watchdog alimenté
    set_mode("autonomous")
    send(0.0, 0.0, 0.0, dur=2.5)
    win = w(0.5, 2.5)
    dx = abs(win[-1][COL["x"]] - win[0][COL["x"]]) if len(win) > 2 else 1.0
    check("B2 commandes nulles autonomes : immobile", dx < 0.10, f"dx={dx:.3f}")
    check("B2b mode autonomous vu par le sim", any(r[COL["mode"]] == "autonomous" for r in win))
    check("B2c watchdog alimenté (pas d'expiration)", all(r[COL["wd"]] != "expired" for r in win))

    # B3 : marche avant lente
    z_before = min((r[COL["z"]] for r in w(0.0, 2.5)), default=0.0)
    x0 = w(2.5, 2.9)[-1][COL["x"]]
    send(vx=0.2, dur=4.0)                       # rel 2.9 -> 6.9
    win = w(6.3, 6.9)
    dx = (win[-1][COL["x"]] - x0) if win else 0.0
    check("B3 marche avant : déplacement > 0.15 m", dx > 0.15, f"dx={dx:.3f}")
    z_after = min((r[COL["z"]] for r in w(2.9, 6.9)), default=0.0)
    check("B3b aucune chute pendant la marche", z_after > 0.5 and z_before > 0.5,
          f"zmin={z_after:.3f}")

    # B4 : arrêt (commandes nulles) rel 6.9 -> 9.9
    send(0.0, 0.0, 0.0, dur=3.0)
    v = hspeed(w(9.2, 9.9))
    check("B4 arrêt : vitesse ~0", v < 0.10, f"v={v:.3f}")

    # B5 : rotation sur place rel 9.9 -> 12.9
    wait_until_sim(10.3)
    y0 = w(9.9, 10.3)[-1][COL["yaw"]]
    send(wz=0.3, dur=3.0)
    win = w(12.3, 12.9)
    dyaw = abs(win[-1][COL["yaw"]] - y0) if win else 0.0
    check("B5 rotation : |dyaw| > 0.15 rad", dyaw > 0.15, f"dyaw={dyaw:.3f}")
    send(0.0, 0.0, 0.0, dur=1.0)                # rel 12.9 -> 13.9

    # B6 : rejet latéral (aucune conversion, aucun déplacement latéral) rel 13.9 -> 14.9
    wait_until_sim(14.3)
    y0 = w(13.9, 14.3)[-1][COL["y"]]
    send(vy=0.2, dur=1.0)
    st = statuses[-1]["counters"] if statuses else {}
    win = w(14.4, 14.9)
    dy = abs(win[-1][COL["y"]] - y0) if win else 1.0
    check("B6 commande latérale rejetée par le pont", st.get("rejected_lateral", 0) >= 1, str(st))
    check("B6b aucun déplacement latéral", dy < 0.06, f"dy={dy:.3f}")

    # B7 : watchdog — plus aucune publication (silence total après B6).
    # timeout 0.5 s puis settle 1.0 s -> stance forcée. Vérification ÉTAT-DÉPENDANTE
    # (poll) et non calendaire : la fenêtre d'immobilité est prise AVANT la reprise B8.
    t_deadline = time.monotonic() + 15.0
    forced_at = None
    while time.monotonic() < t_deadline:
        forced = [r for r in rows.get("rows", [])
                  if r[COL["wd"]] == "expired" and r[COL["stand"]] == 0.0]
        if forced and wait_until_sim(forced[0][0] - t_base + 1.0, timeout=10.0):
            forced_at = forced[0][0]
            break
        time.sleep(0.05)
    check("B7 watchdog expiré puis stance forcée (stand_command -> 0)", forced_at is not None)
    win = [r for r in rows.get("rows", []) if forced_at is not None and forced_at <= r[0] <= forced_at + 1.0]
    # critère stationnarité mesuré : déplacement total faible (le transitoire
    # d'établissement de la stance est exclu de la vitesse finale)
    dxw = abs(win[-1][2] - win[0][2]) if len(win) > 2 else 1.0
    check("B7c déplacement après stance forcée < 0.05 m", dxw < 0.05, f"dx={dxw:.3f}")
    v = hspeed([r for r in win if r[0] >= forced_at + 0.6])
    check("B7c-v vitesse résiduelle en fin de fenêtre < 0.10", v < 0.10, f"v={v:.3f}")

    # B8 : reprise après watchdog — vérification ÉTAT-DÉPENDANTE (poll) :
    # une reprise fiable remet stand_command à 1 dès que les commandes
    # reprennent. Les fenêtres calendaires sim sont sujettes au drift
    # mural/sim du harnais (attente silencieuse -> re-expiration du
    # watchdog pendant l'attente), cf. run m5_regress5.
    send(vx=0.2, dur=3.0)
    resumed_at = None
    t_deadline = time.monotonic() + 12.0
    anchor = (forced_at or 0.0)
    while time.monotonic() < t_deadline:
        rs = [r for r in rows.get("rows", [])
              if r[0] > anchor + 0.5 and r[COL["stand"]] == 1.0]
        if rs:
            resumed_at = rs[0][0]
            break
        time.sleep(0.05)
    check("B8 reprise de marche après watchdog (stand->1)", resumed_at is not None,
          f"resumed_at={resumed_at} anchor={anchor}")

    # B9 : retour manuel -> commandes autonomes ignorées
    set_mode("manual")
    n_before = (statuses[-1]["counters"]["rejected_out_of_mode"] if statuses else 0)
    send(vx=0.3, dur=1.0)
    n_after = (statuses[-1]["counters"]["rejected_out_of_mode"] if statuses else 0)
    check("B9 commandes ignorées après retour manuel", n_after > n_before,
          f"{n_before} -> {n_after}")

    # B12 (P6.D) : arrêt d'urgence EN MARCHE — /estop True pendant que des
    # commandes de marche continuent d'arriver. L'estop doit primer : cible 0,
    # stance explicite (stand_command -> 0 via stand_forced), aucune commande
    # acceptée tant que l'estop est actif.
    from std_msgs.msg import Bool as _Bool
    pub_estop = node.create_publisher(_Bool, "/estop", 10)

    def send_estop(active: bool) -> None:
        m = _Bool()
        m.data = active
        pub_estop.publish(m)
        time.sleep(0.2)

    set_mode("autonomous")
    anchor2 = (rows.get("rows", [(0.0,)]))[-1][0] - t_base
    send_estop(True)
    stopped_at = None
    t_deadline = time.monotonic() + 8.0
    while time.monotonic() < t_deadline:
        m = Twist()                       # commandes de marche CONTINUENT d'arriver
        m.linear.x = 0.2
        pub.publish(m)
        time.sleep(0.1)
        rs = [r for r in rows.get("rows", [])
              if r[0] > anchor2 + 0.3 and r[COL["stand"]] == 0.0]
        if rs:
            stopped_at = rs[0][0]
            break
    check("B12 estop en marche : stand_command -> 0 malgré commandes continues",
          stopped_at is not None, f"stopped_at={stopped_at}")
    # attente des lignes futures (temps sim < temps mural : mesurer trop tôt
    # donnerait une fenêtre vide, cf. B7c)
    t_deadline = time.monotonic() + 15.0
    while time.monotonic() < t_deadline:
        rs = rows.get("rows", [])
        if rs and rs[-1][0] >= stopped_at + 1.2:
            break
        time.sleep(0.05)
    win = [r for r in rows.get("rows", [])
           if stopped_at is not None and stopped_at <= r[0] <= stopped_at + 1.0]
    v = hspeed([r for r in win if r[0] >= stopped_at + 0.6])
    check("B12b vitesse résiduelle après estop < 0.10", v < 0.10, f"v={v:.3f}")
    zmin_e = min((r[COL["z"]] for r in win), default=0.0)
    check("B12c aucune chute pendant l'estop", zmin_e > 0.5, f"z_min={zmin_e:.3f}")
    send_estop(False)
    set_mode("manual")

    # fin : aucune chute sur toute la session
    all_rows = rows.get("rows", [])
    zmin = min((r[COL["z"]] for r in all_rows), default=0.0)
    check("B10 aucune chute sur la session complète", zmin > 0.5, f"z_min={zmin:.3f}")
    check("B11 pas d'erreur du fil simulation", "error" not in rows, str(rows.get("error")))

    spin_stop.set()
    time.sleep(0.5)
    node.destroy_node()
    sim_thread.join(timeout=30.0)


def _spin(node, stop_event) -> None:
    import rclpy
    try:
        while not stop_event.is_set():
            rclpy.spin_once(node, timeout_sec=0.1)
    except Exception:
        pass


def main() -> int:
    print("=== Partie A : unitaire (mailbox/arbitre/watchdog) ===", flush=True)
    unit_tests()
    print("=== Partie B : intégration (session réelle headless, temps réel) ===", flush=True)
    integration_tests()
    n_fail = sum(1 for _, ok in RESULTS if not ok)
    print(f"\n[SUMMARY] {len(RESULTS) - n_fail}/{len(RESULTS)} PASS, {n_fail} FAIL", flush=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
