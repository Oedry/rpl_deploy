#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# demo_crouch_scan_viewer.py — démo VISUELLE interactive (viewer MuJoCo) du
# crouch + scan, SANS manette, sur la lane RPL (G1 43 dof, mains 3 doigts).
#
# Réutilise RplLane.step étendu (base_height / waist_dofs / stand optionnels,
# verrou crouch != walk intégré) + les bornes du yaml (default_cmd_height,
# min_cmd_height, max_cmd_height, max_waist_yaw). Aucun fichier de production
# n'est modifié : deploy_mujoco_pad.py garde son comportement par défaut
# (RplLane.step appelé sans les nouveaux paramètres = production identique).
#
# Modes :
#   --viewer (défaut)  : ouvre mujoco.viewer.launch_passive, boucle 50 Hz en
#                        temps réel. --auto rejoue la séquence complète une fois
#                        (--loop en boucle) ; sinon touches clavier (voir --help).
#   --headless         : même boucle sans fenêtre (vérification CI/EGL).
#
# Séquence auto : stance -> walk fwd -> walk back -> stance -> CROUCH (h cible)
#   -> LOCK test (walk refusé tant que h < 0.70) -> SCAN waist ±0.5 rad ->
#   remontée -> stance.
#
# Touches (mode interactif) :
#   1 stance neutre   2 walk (fwd+back)   3 crouch   4 SCAN   5 remontée
#   6 test verrou     r rejoue la séquence auto   l boucle auto on/off   q quitte
#
# Lancement (depuis la racine du dépôt, display X requis pour le viewer) :
#   cd /home/daniel/unitree/unitree_rl_gym
#   DISPLAY=:1 PYTHONPATH=deploy/deploy_mujoco OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 \
#     ~/unitree_env/bin/python deploy/deploy_mujoco/demo_crouch_scan_viewer.py \
#     --config configs/rpl_lane_43dof.yaml --auto
#   (--crouch-min 0.45 pour la variante, --headless pour tourner sans écran)
# ---------------------------------------------------------------------------
import argparse
import csv
import os
import select
import sys
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(SCRIPT_DIR, "..")))  # deploy_mujoco (rpl_lane)
sys.path.insert(0, os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "..")))  # racine repo (legged_gym)
from legged_gym import LEGGED_GYM_ROOT_DIR  # noqa: E402

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("ORT_NUM_THREADS", "1")

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402,F401  (charge le sous-module viewer, comme deploy_mujoco_pad.py)

from rpl_lane import RplLane  # noqa: E402
from test_crouch_and_locomotion_headless import (  # noqa: E402
    RATE_CMD,
    RATE_HEIGHT,
    RATE_WAIST,
    build_joint_mapping,
    classify_contacts,
    load_config_and_paths,
    quat_to_rpy,
)

HELP = """Touches : 1=stance  2=walk(fwd+back)  3=crouch  4=SCAN(waist ±0.5)  5=remontée
         6=test verrou (walk refusé si h<%.2f)   r=séquence auto   l=boucle auto   q=quitte"""


def build_phases(crouch_min, lock_h, nominal_h):
    """Phases de démo : (touche, nom, durée s, cible dict)."""
    P = []

    def add(key, name, dur, **kw):
        c = dict(vx=0.0, vy=0.0, wz=0.0, h=nominal_h, waist=(0.0, 0.0, 0.0), stand=0)
        c.update(kw)
        P.append((key, name, dur, c))

    add("1", "stance_neutre", 3.0)
    add("2", "walk_fwd", 3.0, vx=0.30, stand=1)
    add("2", "walk_back", 3.0, vx=-0.30, stand=1)
    add("1", "stance_apres_walk", 2.0)
    # crouch : la rampe (RATE_HEIGHT) descend progressivement ; durée = rampe + maintien
    ramp_s = (nominal_h - crouch_min) / RATE_HEIGHT
    add("3", f"CROUCH_h={crouch_min:.2f}", ramp_s + 2.0, h=crouch_min, waist=(0.0, 0.0, 0.10), stand=0)
    add("6", "LOCK_test_walk_refuse", 4.0, vx=0.30, h=crouch_min, waist=(0.0, 0.0, 0.10), stand=0)
    add("4", "SCAN_yaw+0.5", 2.5, h=crouch_min, waist=(+0.50, 0.0, 0.10), stand=0)
    add("4", "SCAN_yaw-0.5", 4.5, h=crouch_min, waist=(-0.50, 0.0, 0.10), stand=0)
    add("4", "SCAN_center", 2.5, h=crouch_min, waist=(0.0, 0.0, 0.10), stand=0)
    add("5", "remontee", (nominal_h - crouch_min) / RATE_HEIGHT + 2.0, h=nominal_h, waist=(0.0, 0.0, 0.0), stand=0)
    add("1", "stance_finale", 3.0)
    return P


class DemoSequencer:
    """Cibles de phase + rampes + verrou crouch!=walk (niveau commande, en plus
    du verrou intégré à RplLane.step)."""

    def __init__(self, phases, control_dt, lock_height, lock_waist_yaw):
        self.phases = phases
        self.control_dt = control_dt
        self.lock_height = lock_height
        self.lock_waist_yaw = lock_waist_yaw
        self.idx = -1
        self.phase_t = 0.0
        self.cur = dict(vx=0.0, vy=0.0, wz=0.0, h=phases[0][3]["h"], waist=np.zeros(3), stand=0.0)
        self.refused = False
        self._refused_printed = False

    def goto(self, i):
        if 0 <= i < len(self.phases):
            self.idx = i
            self.phase_t = 0.0
            self._refused_printed = False
            print(f"[DEMO] -> phase '{self.phases[i][1]}' (touche {self.phases[i][0]})", flush=True)

    def update(self):
        self.phase_t += self.control_dt
        if self.idx < 0 or self.phase_t >= self.phases[self.idx][2]:
            return False  # phase terminée (appelant décide de la suite)
        tgt = self.phases[self.idx][3]
        # verrou : tant que h courant < lock_height ou |waist_yaw| > seuil, pas de marche
        self.refused = False
        if (self.cur["h"] < self.lock_height or abs(self.cur["waist"][0]) > self.lock_waist_yaw) and (
                abs(tgt["vx"]) > 1e-3 or abs(tgt["vy"]) > 1e-3 or abs(tgt["wz"]) > 1e-3):
            if not self._refused_printed:
                print(f"[LOCK] marche vx={tgt['vx']:+.2f} wz={tgt['wz']:+.2f} REFUSÉE : "
                      f"h={self.cur['h']:.2f} < {self.lock_height:.2f} ou |waist_yaw|={abs(self.cur['waist'][0]):.2f} "
                      f"> {self.lock_waist_yaw:.2f} -> vx=vy=wz=0, stand=0", flush=True)
                self._refused_printed = True
            tgt = dict(tgt, vx=0.0, vy=0.0, wz=0.0, stand=0)
            self.refused = True
        dt = self.control_dt
        self.cur["vx"] += np.clip(tgt["vx"] - self.cur["vx"], -RATE_CMD[0] * dt, RATE_CMD[0] * dt)
        self.cur["vy"] += np.clip(tgt["vy"] - self.cur["vy"], -RATE_CMD[1] * dt, RATE_CMD[1] * dt)
        self.cur["wz"] += np.clip(tgt["wz"] - self.cur["wz"], -RATE_CMD[2] * dt, RATE_CMD[2] * dt)
        self.cur["h"] += np.clip(tgt["h"] - self.cur["h"], -RATE_HEIGHT * dt, RATE_HEIGHT * dt)
        tw = np.asarray(tgt["waist"], dtype=np.float64)
        self.cur["waist"] = self.cur["waist"] + np.clip(tw - self.cur["waist"], -RATE_WAIST * dt, RATE_WAIST * dt)
        self.cur["stand"] = float(tgt["stand"])
        return True

    @property
    def phase_name(self):
        return self.phases[self.idx][1] if 0 <= self.idx < len(self.phases) else "idle"


def run(args):
    config_path, config, policy_path, xml_path = load_config_and_paths(args)
    print(f"[DEMO] config={config_path}")
    print(f"[DEMO] policy={policy_path}")
    print(f"[DEMO] scene={xml_path}")

    simulation_dt = float(config["simulation_dt"])
    decimation = int(config["control_decimation"])
    control_dt = simulation_dt * decimation
    kps = np.array(config["kps"], dtype=np.float32)
    kds = np.array(config["kds"], dtype=np.float32)
    ndof = int(config["num_actions"])
    max_cmd = np.array(config.get("max_cmd", [1.0, 0.0, 1.0]), dtype=np.float32)

    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    m.opt.timestep = simulation_dt
    qposadr, dofadr, rpl_act = build_joint_mapping(m, ndof)

    lane = RplLane(policy_path, config, m, d)
    print(f"[DEMO] bornes lane : h∈[{lane.min_cmd_height:.2f},{lane.max_cmd_height:.2f}] "
          f"nominal={lane.default_cmd_height:.2f} lock_h={lane.lock_height:.2f} "
          f"|waist_yaw|max={lane.max_waist_yaw:.2f} lock_waist={lane.lock_waist_yaw:.2f}")
    spawn_xy = [float(v) for v in os.environ.get("DEMO_SPAWN_XY", "").split(",")] \
        if os.environ.get("DEMO_SPAWN_XY") else list(config.get("spawn_xy", [0.0, 0.0]))
    lane.spawn(d, float(config.get("spawn_z", 0.78)), spawn_xy)
    mujoco.mj_forward(m, d)

    phases = build_phases(args.crouch_min, lane.lock_height, lane.default_cmd_height)
    seq = DemoSequencer(phases, control_dt, lane.lock_height, lane.lock_waist_yaw)

    csv_f = open(args.log, "w", newline="") if args.log else None
    writer = csv.writer(csv_f) if csv_f else None
    if writer:
        writer.writerow(["t", "phase", "stand", "vx", "vy", "wz", "h_cmd", "waist_yaw", "waist_roll",
                         "waist_pitch", "lock_refused", "act_min", "act_max", "act_absmax", "act_sat_n",
                         "x", "y", "z_pelvis", "roll", "pitch", "yaw", "foot_contacts", "hand_selfcol",
                         "waist_yaw_q"])
    waist_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "waist_yaw_joint")
    waist_qadr = m.jnt_qposadr[waist_jid]

    auto = args.auto or args.loop
    auto_idx = -1
    loop = args.loop
    tick = 0
    counter = 0
    fallen = False
    t0 = time.time()
    target_dof_pos = lane.default_angles.copy()

    if args.headless:
        print("[DEMO] mode HEADLESS (pas de viewer) — Ctrl-C pour arrêter", flush=True)
    else:
        print("[DEMO] mode VIEWER — " + (HELP % lane.lock_height), flush=True)

    tty_raw = False
    old_tty = None
    if not args.headless and sys.stdin.isatty():
        try:
            import termios
            import tty
            old_tty = termios.tcgetattr(sys.stdin.fileno())
            tty.setcbreak(sys.stdin.fileno())  # touches sans Entrée
            tty_raw = True
        except Exception:
            pass

    def read_keys():
        if args.headless or not sys.stdin.isatty():
            return []
        keys = []
        while select.select([sys.stdin], [], [], 0)[0]:
            ch = sys.stdin.read(1)
            if ch:
                keys.append(ch)
            else:
                break
        return keys

    def handle_key(ch):
        nonlocal auto, auto_idx, loop
        if ch == "q":
            return False
        if ch == "r":
            auto, auto_idx, loop = True, -1, False
            print("[DEMO] séquence auto lancée", flush=True)
        elif ch == "l":
            loop = not loop
            auto = auto or loop
            print(f"[DEMO] boucle auto : {'ON' if loop else 'OFF'}", flush=True)
        else:
            for i, (k, *_rest) in enumerate(phases):
                if k == ch:
                    auto = False
                    seq.goto(i)
                    break
        return True

    def viewer_ctx():
        if args.headless:
            import contextlib
            return contextlib.nullcontext(None)
        return mujoco.viewer.launch_passive(m, d)

    with viewer_ctx() as viewer:
        running = True
        while running:
            step_start = time.time()
            if viewer is not None and not viewer.is_running():
                print("[DEMO] fenêtre fermée -> arrêt", flush=True)
                break
            if counter % decimation == 0:
                # avance la séquence AU RYTHME POLICY (50 Hz), pas à chaque pas physique
                if auto:
                    if not seq.update():
                        auto_idx += 1
                        if auto_idx >= len(phases):
                            if loop:
                                auto_idx = 0
                            else:
                                auto = False
                                seq.goto(0)
                                print("[DEMO] séquence terminée — stance neutre (touches 1-6, r, q)", flush=True)
                        seq.goto(auto_idx)
                else:
                    if seq.idx < 0:
                        seq.goto(0)
                    elif not seq.update():
                        if seq.idx == 0:
                            seq.phase_t = 0.0  # maintien stance silencieux
                        else:
                            seq.goto(0)  # après une phase manuelle, retour stance neutre
                for ch in read_keys():
                    if not handle_key(ch):
                        running = False
                        break
                if not running:
                    break
                cur = seq.cur
                cmd = np.array([cur["vx"], cur["vy"], cur["wz"]], dtype=np.float32)
                cmd[0] = np.clip(cmd[0], -max_cmd[0], max_cmd[0])
                cmd[1] = np.clip(cmd[1], -max_cmd[1], max_cmd[1])
                cmd[2] = np.clip(cmd[2], -max_cmd[2], max_cmd[2])
                target_dof_pos = lane.step(d, cmd, base_height=cur["h"],
                                           waist_dofs=cur["waist"], stand=cur["stand"])
                tick += 1

            # PD à chaque pas de physique (identique au harness prod)
            tau = (target_dof_pos - d.qpos[qposadr]) * kps - d.qvel[dofadr] * kds
            if rpl_act is not None:
                d.ctrl[:] = 0.0
                d.ctrl[rpl_act] = tau
            else:
                d.ctrl[:] = np.concatenate([np.zeros(m.nu - ndof), tau])
            mujoco.mj_step(m, d)
            counter += 1

            if counter % decimation == 0:
                t = tick * control_dt
                a = lane.last_action[0]
                z = float(d.qpos[2])
                roll, pitch, yaw = quat_to_rpy(d.qpos[3:7])
                n_foot, n_hand = classify_contacts(m, d)
                wq = float(d.qpos[waist_qadr])
                if writer:
                    writer.writerow([f"{t:.3f}", seq.phase_name, f"{seq.cur['stand']:.0f}",
                                     f"{cmd[0]:+.3f}", f"{cmd[1]:+.3f}", f"{cmd[2]:+.3f}", f"{seq.cur['h']:.3f}",
                                     f"{seq.cur['waist'][0]:+.3f}", f"{seq.cur['waist'][1]:+.3f}", f"{seq.cur['waist'][2]:+.3f}",
                                     int(seq.refused), f"{a.min():+.3f}", f"{a.max():+.3f}", f"{float(np.abs(a).max()):.3f}",
                                     int(np.sum(np.abs(a) > 5.0)), f"{d.qpos[0]:+.3f}", f"{d.qpos[1]:+.3f}",
                                     f"{z:.3f}", f"{roll:+.3f}", f"{pitch:+.3f}", f"{yaw:+.3f}",
                                     n_foot, n_hand, f"{wq:+.3f}"])
                if tick % 50 == 0:
                    print(f"[DEMO] t={t:6.1f}s {seq.phase_name:<22s} stand={seq.cur['stand']:.0f} "
                          f"cmd=[{cmd[0]:+.2f},{cmd[1]:+.2f},{cmd[2]:+.2f}] h={seq.cur['h']:.2f} "
                          f"waist_yaw={seq.cur['waist'][0]:+.2f} (q={wq:+.2f}) |act|max={np.abs(a).max():.2f} "
                          f"z={z:.3f} pitch={pitch:+.3f} roll={roll:+.3f} foot={n_foot} hand_selfc={n_hand}"
                          + (" [REFUSÉ]" if seq.refused else ""), flush=True)
                if z < 0.30 or abs(roll) > 0.8 or abs(pitch) > 0.8:
                    fallen = True
                    print(f"[DEMO] CHUTE t={t:.1f}s z={z:.3f} phase={seq.phase_name}", flush=True)
                    running = False

            if viewer is not None:
                viewer.sync()
            # pacing temps réel en mode viewer ; headless = le plus vite possible
            if not args.headless:
                dt_wall = time.time() - step_start
                if dt_wall < m.opt.timestep:
                    time.sleep(m.opt.timestep - dt_wall)
            if args.headless and counter * simulation_dt >= args.max_sim_s:
                break

    if tty_raw and old_tty is not None:
        try:
            import termios
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, old_tty)
        except Exception:
            pass
    if csv_f:
        csv_f.close()
    wall = time.time() - t0
    print(f"[DEMO] fini : {tick} ticks policy ({tick * control_dt:.1f} s sim) en {wall:.1f} s wall, "
          f"chute={'OUI' if fallen else 'non'}" + (f", log={args.log}" if args.log else ""), flush=True)
    return not fallen


def main():
    p = argparse.ArgumentParser(description="Démo viewer interactive crouch+scan lane RPL (sans manette)")
    p.add_argument("--config", default="configs/rpl_lane_43dof.yaml")
    p.add_argument("--scene", default="")
    p.add_argument("--crouch-min", type=float, default=0.40, help="hauteur cible du crouch (m), défaut 0.40")
    p.add_argument("--headless", action="store_true", help="pas de viewer (vérification sans écran)")
    p.add_argument("--auto", action="store_true", help="rejoue la séquence complète au démarrage")
    p.add_argument("--loop", action="store_true", help="boucle la séquence en continu")
    p.add_argument("--max-sim-s", type=float, default=120.0, help="cap durée en mode headless")
    p.add_argument("--log", default="/tmp/demo_crouch_scan_log.csv")
    args = p.parse_args()
    ok = run(args)
    print(f"[DEMO] DIAGNOSTIC : {'OK' if ok else 'CHUTE'}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
