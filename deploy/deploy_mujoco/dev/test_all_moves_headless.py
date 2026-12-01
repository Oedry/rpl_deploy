#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# test_all_moves_headless.py — test headless de TOUS les déplacements du robot
# en injectant des consignes manette virtuelles dans le VRAI LocomotionController
# (run_sim.py), sans manette physique (PAD_ALLOW_NO_PAD=1) :
#   stance, avancer ~1 m, reculer, tourner G/D, pas de côté G/D (lane OpenHomie),
#   diagonale avant+latéral, rotation+latéral, retour stance.
# Vérifie à chaque mouvement : pas de chute (z<0.30 ou |roll|/|pitch|>0.8) et
# déplacement effectif dans le bon sens (x / y / yaw).
# 100 % ADDITIF. Scène 43 dof (rpl_terrain_43dof.xml), config rpl_lane_43dof.yaml.
#
#   cd deploy/deploy_mujoco/dev
#   PYTHONPATH=../.. PAD_ALLOW_NO_PAD=1 SDL_VIDEODRIVER=dummy \
#     ~/unitree_env/bin/python test_all_moves_headless.py
#   options : --log /tmp/all_moves.csv --render-dir /tmp/all_moves (frames PNG)
# ---------------------------------------------------------------------------
import argparse
import csv
import math
import os
import sys
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DEPLOY = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, _DEPLOY)
sys.path.insert(0, os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "..")))
from legged_gym import LEGGED_GYM_ROOT_DIR  # noqa: E402

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("ORT_NUM_THREADS", "1")
os.environ["PAD_ALLOW_NO_PAD"] = "1"          # manette virtuelle (pas de /dev/input)
os.environ["SDL_VIDEODRIVER"] = "dummy"

import mujoco  # noqa: E402
import yaml  # noqa: E402

from arbiter import JointArbiter  # noqa: E402
from controllers.locomotion import LocomotionController  # noqa: E402
from rpl_lane import BODY_JOINT_NAMES  # noqa: E402
from test_crouch_and_locomotion_headless import (  # noqa: E402
    _DummyRenderer,
    build_joint_mapping,
    probe_gl,
    quat_to_rpy,
)
from utils.math_tools import pd_control  # noqa: E402

# séquence : (nom, cmd (vx,vy,wz), durée s, axe attendu, déplacement min attendu)
#   axe 'x' -> dx, 'y' -> dy, 'yaw' -> dyaw, 'none' -> juste stabilité
SEQUENCE = [
    ("stance",        (0.0,  0.0, 0.0), 3.0, "none", 0.0),
    ("avancer_1m",    (0.5,  0.0, 0.0), 3.0, "x",    0.5),
    ("reculer",       (-0.4, 0.0, 0.0), 2.5, "x",   -0.3),
    ("tourner_gauche", (0.0, 0.0, 0.8), 2.0, "yaw",  0.8),
    ("tourner_droite", (0.0, 0.0, -0.8), 2.0, "yaw", -0.8),
    ("pas_cote_+y",   (0.0,  0.4, 0.0), 3.0, "y",    0.4),
    ("pas_cote_-y",   (0.0, -0.4, 0.0), 3.0, "y",   -0.4),
    # combinés vx+vy bloqués par side_vx_max -> exécutés en RPL pur (vy ignoré)
    ("diagonale",     (0.4,  0.3, 0.0), 3.0, "x",    0.4),
    ("rot+lat",       (0.0, -0.3, 0.5), 3.0, "yaw",  0.5),
    ("stance_final",  (0.0,  0.0, 0.0), 3.0, "none", 0.0),
]


def main():
    p = argparse.ArgumentParser(description="Test headless tous les mouvements (manette virtuelle)")
    p.add_argument("--config", default="configs/rpl_lane_43dof.yaml")
    p.add_argument("--scene", default="scene/rpl_terrain_43dof.xml")
    p.add_argument("--log", default="/tmp/all_moves.csv")
    p.add_argument("--render-dir", default="")
    p.add_argument("--video", default="", help="chemin mp4 de sortie (ex: /tmp/all_moves.mp4)")
    args = p.parse_args()

    with open(os.path.join(_DEPLOY, args.config)) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    policy_path = config["policy_path"].replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)
    xml_path = os.path.join(_DEPLOY, args.scene)

    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    m.opt.timestep = float(config["simulation_dt"])
    sim_dt = float(config["simulation_dt"])
    decim = int(config["control_decimation"])

    gl = probe_gl(m)
    orig_renderer = mujoco.Renderer
    if not gl:
        mujoco.Renderer = _DummyRenderer
    loco = LocomotionController(m, d, config, policy_path, xml_path, _DEPLOY)
    mujoco.Renderer = orig_renderer
    print(f"[ALL] side lane chargée : {loco.side_lane is not None} "
          f"(vy_min={loco.side_vy_min}, watchdog z<{loco.side_watchdog_z} rp<{loco.side_watchdog_rp})")

    arbiter = JointArbiter(m, loco.default_angles, list(BODY_JOINT_NAMES), lock_arms_for_manip=False)
    qposadr, dofadr, rpl_act = build_joint_mapping(m, int(config["num_actions"]))

    # manette virtuelle : on injecte la consigne courante dans target_cmd
    cur_cmd = np.zeros(3, dtype=np.float32)
    loco._autonomous_tick = lambda: False          # force le chemin manuel
    def fake_manual():
        loco.target_cmd[:] = cur_cmd
    loco._manual_input_step = fake_manual

    renderer = None
    free_cam = None
    frame_idx = 0
    video_writer = None
    if args.render_dir or args.video:
        if args.render_dir:
            os.makedirs(args.render_dir, exist_ok=True)
        if gl:
            renderer = mujoco.Renderer(m, height=480, width=640)
            free_cam = mujoco.MjvCamera()
            free_cam.azimuth = 55.0
            free_cam.elevation = -30.0
            free_cam.distance = 3.5
            free_cam.lookat[:] = [0.0, 0.0, 0.70]
            if args.video:
                import cv2
                video_writer = cv2.VideoWriter(args.video, cv2.VideoWriter_fourcc(*"mp4v"),
                                               10.0, (640, 480))
                print(f"[ALL] vidéo -> {args.video}")

    csv_f = open(args.log, "w", newline="")
    w = csv.writer(csv_f)
    w.writerow(["t", "move", "cmd_vx", "cmd_vy", "cmd_wz", "side_on", "w",
                "x", "y", "z", "roll", "pitch", "yaw"])

    counter = 0
    tick = 0
    results = []
    fallen = False
    mv_idx = -1
    mv_t0 = 0.0
    x0 = y0 = yaw0 = 0.0
    zmin_g = 1e9
    rpmax_g = 0.0
    t_end_total = sum(s[2] for s in SEQUENCE)
    t0 = time.time()
    print(f"[ALL] séquence : {len(SEQUENCE)} mouvements, {t_end_total:.0f}s sim max")

    while counter * sim_dt < t_end_total and not fallen:
        t = counter * sim_dt
        # avance la séquence
        while mv_idx + 1 < len(SEQUENCE) and t >= sum(s[2] for s in SEQUENCE[:mv_idx + 1]):
            mv_idx += 1
            name, c, dur, axe, _ = SEQUENCE[mv_idx]
            cur_cmd[:] = c
            x0, y0 = float(d.qpos[0]), float(d.qpos[1])
            _, _, yaw0 = quat_to_rpy(d.qpos[3:7])
            mv_t0 = t
            print(f"[ALL] t={t:5.1f}s -> {name} cmd={c}", flush=True)
        if mv_idx < 0:
            mv_idx = 0
            x0, y0 = float(d.qpos[0]), float(d.qpos[1])
            _, _, yaw0 = quat_to_rpy(d.qpos[3:7])
            mv_t0 = 0.0
            cur_cmd[:] = SEQUENCE[0][1]
        name = SEQUENCE[mv_idx][0]

        # PD à chaque pas physique (comme run_sim.py, avec blend kps/kds de la lane side)
        kps_now, kds_now = loco.kps_kds()
        tau = pd_control(arbiter.body_target, d.qpos[qposadr], kps_now,
                         np.zeros_like(kds_now), d.qvel[dofadr], kds_now)
        d.ctrl[:] = 0.0
        d.ctrl[rpl_act] = tau
        mujoco.mj_step(m, d)
        counter += 1

        if counter % decim == 0:
            body_cmd = loco.step(counter)
            arbiter.update_locomotion(body_cmd)
            tick += 1
            r, p_, yw = quat_to_rpy(d.qpos[3:7])
            zmin_g = min(zmin_g, float(d.qpos[2]))
            rpmax_g = max(rpmax_g, abs(r), abs(p_))
            w.writerow([f"{t:.3f}", name, f"{loco.cmd[0]:+.3f}", f"{loco.cmd[1]:+.3f}",
                        f"{loco.cmd[2]:+.3f}", int(loco._side_on), f"{loco._side_w:.2f}",
                        f"{d.qpos[0]:+.4f}", f"{d.qpos[1]:+.4f}", f"{d.qpos[2]:.3f}",
                        f"{r:+.3f}", f"{p_:+.3f}", f"{yw:+.3f}"])
            if tick % 25 == 0:
                print(f"[ALL] t={t:5.1f}s {name:<15s} cmd=[{loco.cmd[0]:+.2f},{loco.cmd[1]:+.2f},{loco.cmd[2]:+.2f}] "
                      f"side={int(loco._side_on)} w={loco._side_w:.2f} pos=({d.qpos[0]:+.2f},{d.qpos[1]:+.2f},{d.qpos[2]:.3f}) "
                      f"r={r:+.3f} p={p_:+.3f} yaw={yw:+.2f}", flush=True)
            if renderer is not None and tick % 10 == 0:
                free_cam.lookat[:] = [float(d.qpos[0]), float(d.qpos[1]), float(d.qpos[2]) - 0.1]
                renderer.update_scene(d, camera=free_cam)
                img = renderer.render()
                import cv2
                bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                if args.render_dir:
                    cv2.imwrite(os.path.join(args.render_dir, f"f{frame_idx:04d}_t{t:05.1f}_{name}.png"), bgr)
                if video_writer is not None:
                    video_writer.write(bgr)
                frame_idx += 1
            if d.qpos[2] < 0.30 or abs(r) > 0.8 or abs(p_) > 0.8:
                fallen = True
                print(f"[ALL] CHUTE pendant '{name}' t={t:.1f}s z={d.qpos[2]:.3f} r={r:+.2f} p={p_:+.2f}", flush=True)

    csv_f.close()
    if video_writer is not None:
        video_writer.release()
        print(f"[ALL] vidéo écrite : {args.video} ({frame_idx} frames)")

    # verdict par mouvement (regroupe les lignes du CSV par mouvement)
    import collections
    per = collections.OrderedDict()
    with open(args.log) as f:
        for row in csv.DictReader(f):
            per.setdefault(row["move"], []).append(row)
    print("=" * 78)
    print(f"[ALL] RÉSULTATS PAR MOUVEMENT (fallen={fallen}) :")
    all_ok = not fallen
    for name, c, dur, axe, mini in SEQUENCE:
        rows = per.get(name, [])
        if not rows:
            print(f"  {name:<15s} NON ATTEINT")
            all_ok = False
            continue
        zmin = min(float(r["z"]) for r in rows)
        rpmax = max(max(abs(float(r["roll"])), abs(float(r["pitch"]))) for r in rows)
        dx = float(rows[-1]["x"]) - float(rows[0]["x"])
        dy = float(rows[-1]["y"]) - float(rows[0]["y"])
        dyaw = float(rows[-1]["yaw"]) - float(rows[0]["yaw"])
        if dyaw > math.pi:
            dyaw -= 2 * math.pi
        if dyaw < -math.pi:
            dyaw += 2 * math.pi
        depl = {"x": dx, "y": dy, "yaw": dyaw, "none": 0.0}[axe]
        ok = zmin >= 0.30 and rpmax <= 0.8 and (axe == "none" or (depl * mini >= 0 and abs(depl) >= abs(mini) * 0.5))
        all_ok = all_ok and ok
        print(f"  {name:<15s} {'OK ' if ok else 'FAIL'} dx={dx:+.2f} dy={dy:+.2f} dyaw={dyaw:+.2f} "
              f"zmin={zmin:.3f} |r/p|max={rpmax:.3f} (attendu {axe} {mini:+.2f})")
    print(f"[ALL] global: zmin={zmin_g:.3f} |r/p|max={rpmax_g:.3f} fallen={fallen} "
          f"verdict={'TOUS OK' if all_ok else 'ÉCHEC'} ({time.time()-t0:.1f}s wall) log={args.log}")
    print("=" * 78)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
