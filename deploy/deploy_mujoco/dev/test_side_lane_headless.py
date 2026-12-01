#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# test_side_lane_headless.py — validation headless de la lane « side » OpenHomie
# (pas de côté vy uniquement) avec les garde-fous de prod (locomotion.py) :
#   - hystérésis : activation si |vy| > side_vy_min, maintien side_hold_s après
#     le retour de vy sous le seuil (anti-pompage)
#   - blend side_blend_s des cibles articulaires ET des gains PD (kps/kds)
#   - reset_history() des 6x76 obs Homie à l'activation
#   - watchdog : z < side_watchdog_z ou |roll|/|pitch| > side_watchdog_rp -> vy
#     coupé, retour RPL
# 100 % ADDITIF. Scène 43 dof de prod, config configs/rpl_lane_43dof.yaml.
#
# Séquence : RPL stance 3 s -> vy=+V T s -> RPL 3 s -> vy=-V T s -> RPL 3 s.
# Verdict : OK si pas de chute ET |Δy| >= 0.05 m sur une phase side.
#
#   PYTHONPATH=../.. ~/unitree_env/bin/python test_side_lane_headless.py
#   ... --vy 0.50 --side-s 3.0 --render-dir /tmp/side_demo   (frames PNG)
# ---------------------------------------------------------------------------
import argparse
import csv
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

import mujoco  # noqa: E402
import yaml  # noqa: E402

from homie_lane import HOMIE_KD29, HOMIE_KP29, HomieLane  # noqa: E402
from rpl_lane import RplLane, quat_rotate_inverse  # noqa: E402
from test_crouch_and_locomotion_headless import (  # noqa: E402
    _DummyRenderer,
    build_joint_mapping,
    probe_gl,
    quat_to_rpy,
)

RATE_VY = 1.5  # m/s^2, rampe manette production


def main():
    p = argparse.ArgumentParser(description="Test headless lane side OpenHomie (garde-fous prod)")
    p.add_argument("--config", default="configs/rpl_lane_43dof.yaml")
    p.add_argument("--vy", type=float, default=0.30)
    p.add_argument("--side-s", type=float, default=3.0)
    p.add_argument("--stance-s", type=float, default=3.0)
    p.add_argument("--log", default="/tmp/test_side_lane_log.csv")
    p.add_argument("--render-dir", default="")
    args = p.parse_args()

    with open(os.path.join(_DEPLOY, args.config)) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    policy_path = config["policy_path"].replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)
    side_path = config["side_policy_path"].replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)
    xml_path = config["xml_path"].replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)
    vy_min = float(config.get("side_vy_min", 0.08))
    hold_s = float(config.get("side_hold_s", 0.4))
    blend_s = float(config.get("side_blend_s", 0.4))
    wd_z = float(config.get("side_watchdog_z", 0.66))
    wd_rp = float(config.get("side_watchdog_rp", 0.35))
    print(f"[SIDE] policy RPL={policy_path}")
    print(f"[SIDE] policy side (Homie)={side_path} |vy|>{vy_min} hold={hold_s}s blend={blend_s}s "
          f"watchdog z<{wd_z} |r/p|>{wd_rp}")

    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    sim_dt = float(config["simulation_dt"])
    m.opt.timestep = sim_dt
    decim = int(config["control_decimation"])
    cdt = sim_dt * decim
    gl = probe_gl(m)
    orig_renderer = mujoco.Renderer
    if not gl:
        mujoco.Renderer = _DummyRenderer
    try:
        rpl = RplLane(policy_path, config, m, d)
    finally:
        mujoco.Renderer = orig_renderer
    cfg_side = dict(config)
    cfg_side["cmd_scale"] = config.get("side_cmd_scale", [2.0, 2.0, 0.25])
    cfg_side["default_cmd_height"] = float(config.get("side_default_height", 0.74))
    cfg_side["min_cmd_height"] = float(config.get("side_min_height", 0.60))
    cfg_side["max_cmd_height"] = float(config.get("side_max_height", 0.74))
    homie = HomieLane(side_path, cfg_side, m, d)
    rpl.spawn(d, float(config.get("spawn_z", 0.78)), list(config.get("spawn_xy", [0.0, 0.0])))
    mujoco.mj_forward(m, d)
    qposadr, dofadr, rpl_act = build_joint_mapping(m, int(config["num_actions"]))
    kps_base = np.array(config["kps"], np.float32)
    kds_base = np.array(config["kds"], np.float32)

    renderer = None
    free_cam = None
    frame_idx = 0
    if args.render_dir:
        os.makedirs(args.render_dir, exist_ok=True)
        if gl:
            print(f"[SIDE] rendu offscreen GL={gl} -> {args.render_dir}")
            renderer = mujoco.Renderer(m, height=480, width=640)
            free_cam = mujoco.MjvCamera()
            free_cam.azimuth = 55.0
            free_cam.elevation = -35.0
            free_cam.distance = 3.5
            free_cam.lookat[:] = [0.0, 0.0, 0.70]

    # séquence : [vy cible, durée] — phases paires = side (vy != 0), impaires = RPL
    seq = [(0.0, args.stance_s), (+args.vy, args.side_s), (0.0, args.stance_s),
           (-args.vy, args.side_s), (0.0, args.stance_s)]
    t_end = sum(s[1] for s in seq)

    vy_cur = 0.0
    target = rpl.default_angles.copy()
    counter = 0
    tick = 0
    phase_idx = -1
    side_on = False
    side_w = 0.0
    hold_until = 0.0
    now = 0.0
    zmin = 1e9
    rpmax = 0.0
    fallen = False
    n_watchdog = 0
    n_switch = 0
    side_dy = {1: 0.0, 3: 0.0}
    y_side_start = None
    csv_f = open(args.log, "w", newline="")
    w = csv.writer(csv_f)
    w.writerow(["t", "side_on", "w", "vy_cmd", "x", "y", "z", "roll", "pitch", "vx_body", "vy_body", "watchdog"])
    t0 = time.time()
    while counter * sim_dt < t_end:
        t = counter * sim_dt
        now = t
        while phase_idx + 1 < len(seq) and t >= sum(s[1] for s in seq[:phase_idx + 2]):
            phase_idx += 1
            print(f"[SIDE] t={t:5.1f}s -> phase {phase_idx} vy={seq[phase_idx][0]:+.2f}", flush=True)
            if phase_idx in (1, 3):
                y_side_start = float(d.qpos[1])
        if phase_idx < 0:
            phase_idx = 0
        vy_tgt = seq[phase_idx][0]
        vy_cur += np.clip(vy_tgt - vy_cur, -RATE_VY * cdt, RATE_VY * cdt)
        cmd = np.array([0.0, vy_cur, 0.0], dtype=np.float32)

        if counter % decim == 0:
            # --- logique de commutation = miroir de controllers/locomotion.py ---
            want_side = abs(cmd[1]) > vy_min
            if want_side:
                if not side_on:
                    side_on = True
                    n_switch += 1
                    homie.reset_history(d, cmd, base_height=float(config.get("default_cmd_height", 0.75)))
                    print(f"[SIDE] activation Homie (vy={cmd[1]:+.2f})", flush=True)
                hold_until = now + hold_s
            elif side_on and now >= hold_until and abs(cmd[1]) <= 0.5 * vy_min:
                side_on = False
                print(f"[SIDE] fin pas de côté -> RPL (t={t:.1f}s)", flush=True)
            if side_on:
                side_w = min(1.0, side_w + cdt / max(blend_s, 1e-3))
            else:
                side_w = max(0.0, side_w - cdt / max(blend_s, 1e-3))

            if side_w > 0.0:
                r, p_, _ = quat_to_rpy(d.qpos[3:7])
                if d.qpos[2] < wd_z or abs(r) > wd_rp or abs(p_) > wd_rp:
                    n_watchdog += 1
                    vy_cur = 0.0
                    cmd[1] = 0.0
                    side_on = False
                    print(f"[SIDE] WATCHDOG t={t:.1f}s z={d.qpos[2]:.3f} r={r:+.2f} p={p_:+.2f} -> vy coupé, RPL",
                          flush=True)
                    target = rpl.step(d, cmd)
                else:
                    rpl_target = rpl.step(d, cmd)  # RPL tourne (vy forcé 0) pour le blend
                    homie_target = homie.step(d, cmd, base_height=float(config.get("default_cmd_height", 0.75)))
                    target = (1.0 - side_w) * rpl_target + side_w * homie_target
            else:
                target = rpl.step(d, cmd)
            tick += 1

        kps_now = (1.0 - side_w) * kps_base + side_w * HOMIE_KP29
        kds_now = (1.0 - side_w) * kds_base + side_w * HOMIE_KD29
        tau = (target - d.qpos[qposadr]) * kps_now - d.qvel[dofadr] * kds_now
        d.ctrl[:] = 0.0
        d.ctrl[rpl_act] = tau
        mujoco.mj_step(m, d)
        counter += 1

        if counter % decim == 0:
            r, p_, _ = quat_to_rpy(d.qpos[3:7])
            zmin = min(zmin, float(d.qpos[2]))
            rpmax = max(rpmax, abs(r), abs(p_))
            if phase_idx in side_dy and y_side_start is not None:
                side_dy[phase_idx] = max(side_dy[phase_idx], abs(float(d.qpos[1]) - y_side_start))
            v_b = quat_rotate_inverse(d.qpos[3:7], d.qvel[0:3])
            w.writerow([f"{t:.3f}", int(side_on), f"{side_w:.2f}", f"{vy_cur:+.3f}",
                        f"{d.qpos[0]:+.4f}", f"{d.qpos[1]:+.4f}", f"{d.qpos[2]:.3f}",
                        f"{r:+.3f}", f"{p_:+.3f}", f"{v_b[0]:+.3f}", f"{v_b[1]:+.3f}",
                        1 if (side_on and (d.qpos[2] < wd_z or abs(r) > wd_rp or abs(p_) > wd_rp)) else 0])
            if tick % 25 == 0:
                print(f"[SIDE] t={t:5.1f}s side={int(side_on)} w={side_w:.2f} vy={vy_cur:+.2f} "
                      f"y={d.qpos[1]:+.3f} z={d.qpos[2]:.3f} r={r:+.3f} p={p_:+.3f}", flush=True)
            if renderer is not None and tick % 10 == 0:
                renderer.update_scene(d, camera=free_cam)
                img = renderer.render()
                import cv2
                cv2.imwrite(os.path.join(args.render_dir, f"frame_{frame_idx:04d}_t{t:05.1f}_{'side' if side_on else 'rpl'}.png"),
                            cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                frame_idx += 1
            if d.qpos[2] < 0.30 or abs(r) > 0.8 or abs(p_) > 0.8:
                fallen = True
                print(f"[SIDE] CHUTE t={t:.1f}s z={d.qpos[2]:.3f} r={r:+.2f} p={p_:+.2f}", flush=True)
                break
    csv_f.close()
    dy1, dy3 = side_dy[1], side_dy[3]
    ok = (not fallen) and max(dy1, dy3) >= 0.05
    verdict = "OK" if ok else ("CHUTE" if fallen else "PAS_DE_LATERAL")
    print(f"[SIDE] FIN verdict={verdict} |dy+|={dy1:.3f}m |dy-|={dy3:.3f}m zmin={zmin:.3f} "
          f"|r/p|max={rpmax:.3f} watchdogs={n_watchdog} switches={n_switch} ({time.time()-t0:.1f}s wall) log={args.log}",
          flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
