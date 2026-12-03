#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# CHANGEMENTS (hackathon, 100 % ADDITIF) : test_rpl_singlecam_headless.py —
# mesure PAR LA MESURE si la policy RPL (lane rpl_lane.py, non modifiée)
# tolère, pour la MARCHE AVANT uniquement :
#   - BASELINE : lane RPL standard (2 caméras torse) sur scene/rpl_terrain_29dof.xml,
#     spawn (0,0), vx=0.6 pendant 30 s, 3 runs.
#   - TEST A   : sous-classe FrozenBackRplLane — canal cam_back_depth figé sur le
#     rendu au spawn (sol plat dégagé), canal avant normal. 3 runs + stance 60 s.
#   - TEST B   : scène copiée scene/rpl_terrain_29dof_headcam.xml (cam_front_depth en
#     pose tête D435i pos="0.06 0 0.45" euler="0 0 -1.57" fovy="58") + sous-classe
#     HeadCamRplLane qui émule la D435i (depth < 0.3 m -> FAR_CLIP 2.0 m) sur le canal
#     avant. 3 runs.
#   - RECUL    : 2 runs de 10 s à vx=-0.3 sur sol plat dégagé pour (a) la lane homie
#     (homie_deploy_g1_27dof.onnx) et (b) la lane motion.pt (deploy/pre_train/g1/motion.pt).
#
# Aucun fichier existant n'est modifié : ce harnais importe RplLane et en dérive des
# sous-classes qui surchargent UNIQUEMENT render_depth (production de depth).
#
# Métriques par run : distance x parcourue (dx = x_fin - x_0), z min, chute
# (z < 0.30 ou |roll| > 0.8 ou |pitch| > 0.8, mêmes seuils que test_all_moves_headless),
# nombre d'obstacles franchis. Estimation des obstacles franchis, DOCUMENTÉE :
# on lit les geoms box du worldbody du modèle (hors floor, plane) ; un obstacle est
# "franchi" quand x_robot dépasse x_centre + demi-largeur-x ET |y_robot - y_centre|
# < demi-largeur-y + 0.25 m (marge ~ demi-largeur du robot). Sur la trajectoire
# y≈0 du spawn (0,0), les obstacles de la scène sont aux rangées y=-2.0 / y=-3.75 :
# 0 obstacle attendu sur cette trajectoire, pour toutes les variantes.
#
# Lancement (depuis deploy/deploy_mujoco) :
#   MUJOCO_GL=egl PYTHONPATH=../.. ~/rpl_deploy/venv/bin/python \
#     dev/test_rpl_singlecam_headless.py --mode all --runs 3
#   modes : baseline | testA | testB | stance | recul | all
# ---------------------------------------------------------------------------
import argparse
import csv
import json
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
os.environ["MUJOCO_GL"] = "egl"  # mode headless requis (règle 3)

import cv2  # noqa: E402
import mujoco  # noqa: E402
import yaml  # noqa: E402

from rpl_lane import (  # noqa: E402
    BODY_JOINT_NAMES,
    DEPTH_H,
    DEPTH_W,
    FAR_CLIP,
    NEAR_CLIP,
    RPL_KD,
    RPL_KP,
    RplLane,
)
from test_crouch_and_locomotion_headless import (  # noqa: E402
    build_joint_mapping,
    probe_gl,
    quat_to_rpy,
)

ROOT = LEGGED_GYM_ROOT_DIR
POL = os.path.join(_DEPLOY, "policies")
SCENE_29 = os.path.join(_DEPLOY, "scene", "rpl_terrain_29dof.xml")
SCENE_29_HEAD = os.path.join(_DEPLOY, "scene", "rpl_terrain_29dof_headcam.xml")
CFG_RPL = os.path.join(_DEPLOY, "configs", "rpl_lane.yaml")
CFG_HOMIE = os.path.join(_DEPLOY, "configs", "homie_lane_43dof.yaml")
POLICY_RPL = os.path.join(POL, "rpl_holosoma_model_19999.onnx")
POLICY_HOMIE = os.path.join(POL, "homie_deploy_g1_27dof.onnx")
POLICY_MOTION = os.path.join(ROOT, "deploy", "pre_train", "g1", "motion.pt")

# seuils de chute = ceux de test_all_moves_headless.py (ne rien inventer)
FALL_Z = 0.30
FALL_RP = 0.8
D435I_MIN_DEPTH = 0.3  # depth min RealSense D435i (brief)

# motion.pt (lane motion / deploy_real g1.yaml) — repris de test_lateral_headless.py
MOTION_LEG_KPS = np.array([100, 100, 100, 150, 40, 40] * 2, dtype=np.float32)
MOTION_LEG_KDS = np.array([2, 2, 2, 4, 2, 2] * 2, dtype=np.float32)
MOTION_ARM_KPS = np.array([300, 300, 300, 100, 100, 50, 50, 20, 20, 20,
                           100, 100, 50, 50, 20, 20, 20], dtype=np.float32)
MOTION_ARM_KDS = np.array([3, 3, 3, 2, 2, 2, 2, 1, 1, 1,
                           2, 2, 2, 2, 1, 1, 1], dtype=np.float32)
MOTION_DEFAULT = np.array([-0.1, 0.0, 0.0, 0.3, -0.2, 0.0] * 2 + [0.0] * 17, dtype=np.float32)
MOTION_CMD_SCALE = np.array([2.0, 2.0, 0.25], dtype=np.float32)
MOTION_MAX_CMD = np.array([0.8, 0.5, 1.57], dtype=np.float32)
MOTION_ACTION_SCALE = 0.25
MOTION_NUM_OBS = 47
MOTION_NUM_ACT = 12


def get_gravity_orientation(q):
    qw, qx, qy, qz = q
    return np.array([
        2 * (-qz * qx + qw * qy),
        -2 * (qz * qy + qw * qx),
        1 - 2 * (qw * qw + qz * qz),
    ])


# ---------------------------------------------------------------------------
# Sous-classes RplLane (surcharge UNIQUEMENT de la production de depth)
# ---------------------------------------------------------------------------
class FrozenBackRplLane(RplLane):
    """TEST A : canal cam_back_depth (index 1) remplacé par une image FIGÉE capturée
    une seule fois au spawn (capture_frozen_back, sol plat dégagé derrière le robot).
    Canal avant (index 0) : rendu normal. Le pipeline delay 1 frame / historique 2
    est conservé tel quel."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._frozen_back = None

    def _process_raw(self, idx, dep):
        """Hook capteur : no-op pour le Test A (Test B l'étend pour la D435i)."""
        return dep

    def _frame_from_raw(self, dep):
        f = cv2.resize(dep, (DEPTH_W, DEPTH_H), interpolation=cv2.INTER_CUBIC)
        f = np.clip(f, NEAR_CLIP, FAR_CLIP)
        f = (f - NEAR_CLIP) / (FAR_CLIP - NEAR_CLIP) - 0.5
        return f[None].astype(np.float32)

    def capture_frozen_back(self, d):
        """Capture unique du canal arrière au spawn (t=0)."""
        self.renderer.update_scene(d, camera=self.cam_ids[1])
        dep = self.renderer.render()
        self._frozen_back = self._frame_from_raw(dep)

    def render_depth(self, d):
        frames = []
        for i, cid in enumerate(self.cam_ids):
            if i == 1 and self._frozen_back is not None:
                f = self._frozen_back
            else:
                self.renderer.update_scene(d, camera=cid)
                dep = self._process_raw(i, self.renderer.render())
                f = self._frame_from_raw(dep)
            frames.append(f)
        img = np.stack(frames, axis=0)  # [2,1,27,48]
        self.depth_delay.append(img.copy())
        served = self.depth_delay[0] if len(self.depth_delay) < 2 else self.depth_delay[-2]
        return served


class HeadCamRplLane(FrozenBackRplLane):
    """TEST B : Test A + émulation RealSense D435i sur le canal AVANT (index 0) :
    tout pixel de depth brute < 0.3 m (depth min D435i) est remplacé par FAR_CLIP
    (2.0 m) AVANT le resize/pipeline normal."""

    def _process_raw(self, idx, dep):
        if idx == 0:
            dep = dep.copy()
            dep[dep < D435I_MIN_DEPTH] = FAR_CLIP
        return dep


# ---------------------------------------------------------------------------
# Obstacles de la scène (géométrie worldbody, documentée en en-tête)
# ---------------------------------------------------------------------------
def scene_obstacles(m):
    obs = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != 0:
            continue
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
            continue
        x, y = float(m.geom_pos[g][0]), float(m.geom_pos[g][1])
        sx, sy = float(m.geom_size[g][0]), float(m.geom_size[g][1])
        obs.append({"x": x, "y": y, "sx": sx, "sy": sy, "passed": False})
    return obs


def update_obstacles(obstacles, x, y):
    n = 0
    for o in obstacles:
        if not o["passed"] and x > o["x"] + o["sx"] and abs(y - o["y"]) < o["sy"] + 0.25:
            o["passed"] = True
        n += int(o["passed"])
    return n


# ---------------------------------------------------------------------------
# Protocole commun marche avant / stance (lane RPL)
# ---------------------------------------------------------------------------
def run_rpl(variant, scene_path, duration_s, vx, run_idx, log_dir):
    """Un run : spawn (0,0,0.78), cmd (vx,0,0), durée duration_s, sim 500 Hz / policy 50 Hz.
    Retourne un dict de métriques."""
    sim_dt, decim = 0.002, 10
    control_dt = sim_dt * decim
    with open(CFG_RPL) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    m = mujoco.MjModel.from_xml_path(scene_path)
    d = mujoco.MjData(m)
    m.opt.timestep = sim_dt

    gl = probe_gl(m)
    if gl is None:
        raise RuntimeError("pas de contexte GL headless (MUJOCO_GL=egl requis)")
    cls = {"baseline": RplLane, "testA": FrozenBackRplLane, "testB": HeadCamRplLane}[variant]
    lane = cls(POLICY_RPL, config, m, d)
    lane.spawn(d, float(config.get("spawn_z", 0.78)), (0.0, 0.0))
    if isinstance(lane, FrozenBackRplLane):
        lane.capture_frozen_back(d)  # image figée du canal arrière au spawn (t=0)
    mujoco.mj_forward(m, d)

    qposadr, dofadr, rpl_act = build_joint_mapping(m, 29)
    assert rpl_act is None, "scène 29 dof attendue (slices directes)"
    kps, kds = RPL_KP.copy(), RPL_KD.copy()
    obstacles = scene_obstacles(m)

    target = lane.default_angles.copy()
    cmd = np.array([vx, 0.0, 0.0], dtype=np.float32)
    n_ticks = int(round(duration_s / control_dt))
    csv_path = os.path.join(log_dir, f"{variant}_run{run_idx}.csv")
    csv_f = open(csv_path, "w", newline="")
    w = csv.writer(csv_f)
    w.writerow(["t", "x", "y", "z", "roll", "pitch", "yaw", "obstacles"])

    x0 = float(d.qpos[0])
    zmin = 1e9
    rpmax = 0.0
    yabsmax = 0.0
    fallen = False
    fall_t = None
    counter = 0
    t0 = time.time()
    print(f"[{variant.upper()}] run{run_idx} scène={os.path.basename(scene_path)} "
          f"vx={vx} dur={duration_s}s ({n_ticks} ticks policy)", flush=True)
    for tick in range(n_ticks):
        target = lane.step(d, cmd)  # 1 tick policy (50 Hz)
        for _ in range(decim):      # decim pas physiques (500 Hz)
            tau = (target - d.qpos[qposadr]) * kps - d.qvel[dofadr] * kds
            # 6 moteurs factices freebase en tête (fx..tz) puis les 29 joints
            d.ctrl[:] = np.concatenate([np.zeros(m.nu - tau.shape[0]), tau])
            mujoco.mj_step(m, d)
            counter += 1
        t = counter * sim_dt
        r, p, yw = quat_to_rpy(d.qpos[3:7])
        z = float(d.qpos[2])
        x, y = float(d.qpos[0]), float(d.qpos[1])
        zmin = min(zmin, z)
        rpmax = max(rpmax, abs(r), abs(p))
        yabsmax = max(yabsmax, abs(y))
        n_obs = update_obstacles(obstacles, x, y)
        w.writerow([f"{t:.3f}", f"{x:+.4f}", f"{y:+.4f}", f"{z:.3f}",
                    f"{r:+.3f}", f"{p:+.3f}", f"{yw:+.3f}", n_obs])
        if (tick + 1) % 50 == 0:
            print(f"[{variant.upper()}] run{run_idx} t={t:5.1f}s x={x:+.2f} y={y:+.3f} "
                  f"z={z:.3f} r={r:+.3f} p={p:+.3f} obs={n_obs}", flush=True)
        if z < FALL_Z or abs(r) > FALL_RP or abs(p) > FALL_RP:
            fallen = True
            fall_t = t
            print(f"[{variant.upper()}] run{run_idx} CHUTE t={t:.1f}s z={z:.3f} "
                  f"r={r:+.2f} p={p:+.2f}", flush=True)
            break
    csv_f.close()

    x_fin = float(d.qpos[0])
    res = {
        "variant": variant, "run": run_idx, "scene": os.path.basename(scene_path),
        "vx": vx, "duration_s": duration_s,
        "dx_m": round(x_fin - x0, 3), "x_fin": round(x_fin, 3),
        "zmin": round(zmin, 3), "rpmax": round(rpmax, 3),
        "y_absmax": round(yabsmax, 3),
        "obstacles_franchis": sum(int(o["passed"]) for o in obstacles),
        "fallen": bool(fallen), "fall_t": fall_t,
        "wall_s": round(time.time() - t0, 1), "log": csv_path,
    }
    print(f"[{variant.upper()}] run{run_idx} FIN dx={res['dx_m']:+.3f}m zmin={res['zmin']:.3f} "
          f"rpmax={res['rpmax']:.3f} obs={res['obstacles_franchis']} fallen={fallen} "
          f"({res['wall_s']}s wall)", flush=True)
    return res


# ---------------------------------------------------------------------------
# RECUL : lane homie et lane motion.pt, 10 s à vx=-0.3, sol plat dégagé
# ---------------------------------------------------------------------------
def run_recul(lane_name, run_idx, duration_s=10.0, vx=-0.3, log_dir="/tmp/rpl_singlecam"):
    sim_dt, decim = 0.002, 10
    control_dt = sim_dt * decim
    m = mujoco.MjModel.from_xml_path(SCENE_29)  # spawn (0,0) : sol plat dégagé
    d = mujoco.MjData(m)
    m.opt.timestep = sim_dt
    probe_gl(m)

    cmd = np.array([vx, 0.0, 0.0], dtype=np.float32)
    csv_path = os.path.join(log_dir, f"recul_{lane_name}_run{run_idx}.csv")
    csv_f = open(csv_path, "w", newline="")
    w = csv.writer(csv_f)
    w.writerow(["t", "x", "y", "z", "roll", "pitch", "yaw"])

    if lane_name == "homie":
        from homie_lane import HomieLane
        with open(CFG_HOMIE) as f:
            config = yaml.load(f, Loader=yaml.FullLoader)
        lane = HomieLane(POLICY_HOMIE, config, m, d)
        lane.spawn(d)  # spawn auto au contact des semelles, spawn_xy=(0,0) dégagé
        mujoco.mj_forward(m, d)
        qposadr, dofadr, rpl_act = build_joint_mapping(m, 29)
        kps = np.array(config["kps"], np.float32)
        kds = np.array(config["kds"], np.float32)
        target = lane.step(d, np.zeros(3, dtype=np.float32))  # amorce historique

        def policy_tick():
            return lane.step(d, cmd)
    elif lane_name == "motion":
        import torch
        motion_policy = torch.jit.load(POLICY_MOTION, map_location="cpu")
        d.qpos[0:7] = (0.0, 0.0, 0.78, 1.0, 0.0, 0.0, 0.0)
        d.qpos[7:] = MOTION_DEFAULT
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        qposadr, dofadr, rpl_act = np.arange(7, 36, dtype=int), np.arange(6, 35, dtype=int), None
        kps = np.concatenate([MOTION_LEG_KPS, MOTION_ARM_KPS])
        kds = np.concatenate([MOTION_LEG_KDS, MOTION_ARM_KDS])
        default = MOTION_DEFAULT
        action = np.zeros(MOTION_NUM_ACT, dtype=np.float32)
        obs = np.zeros(MOTION_NUM_OBS, dtype=np.float32)
        target = default.copy()
        counter = 0

        def policy_tick():
            nonlocal action, target, counter
            qj = (d.qpos[qposadr] - default)[:12]
            dqj = (d.qvel[dofadr] * 0.05)[:12]
            phase = (counter * sim_dt) % 0.8 / 0.8
            obs[:3] = d.qvel[3:6] * 0.25
            obs[3:6] = get_gravity_orientation(d.qpos[3:7])
            obs[6:9] = cmd * MOTION_CMD_SCALE * MOTION_MAX_CMD
            obs[9:21] = qj
            obs[21:33] = dqj
            obs[33:45] = action
            obs[45:47] = [math.sin(2 * math.pi * phase), math.cos(2 * math.pi * phase)]
            action = motion_policy(torch.from_numpy(obs).unsqueeze(0)).detach().numpy().squeeze()
            target = default.copy()
            target[:12] = action * MOTION_ACTION_SCALE + default[:12]
            return target
    else:
        raise ValueError(lane_name)

    x0 = float(d.qpos[0])
    zmin, rpmax, fallen, fall_t = 1e9, 0.0, False, None
    n_ticks = int(round(duration_s / control_dt))
    counter = 0
    t0 = time.time()
    print(f"[RECUL] {lane_name} run{run_idx} vx={vx} dur={duration_s}s", flush=True)
    for tick in range(n_ticks):
        target = policy_tick()  # 1 tick policy (50 Hz)
        for _ in range(decim):  # decim pas physiques (500 Hz)
            tau = (target - d.qpos[qposadr]) * kps - d.qvel[dofadr] * kds
            d.ctrl[:] = np.concatenate([np.zeros(m.nu - tau.shape[0]), tau])
            mujoco.mj_step(m, d)
            counter += 1
        t = counter * sim_dt
        r, p, yw = quat_to_rpy(d.qpos[3:7])
        z, x, y = float(d.qpos[2]), float(d.qpos[0]), float(d.qpos[1])
        zmin = min(zmin, z)
        rpmax = max(rpmax, abs(r), abs(p))
        w.writerow([f"{t:.3f}", f"{x:+.4f}", f"{y:+.4f}", f"{z:.3f}",
                    f"{r:+.3f}", f"{p:+.3f}", f"{yw:+.3f}"])
        if (tick + 1) % 50 == 0:
            print(f"[RECUL] {lane_name} run{run_idx} t={t:5.1f}s x={x:+.3f} z={z:.3f} "
                  f"r={r:+.3f} p={p:+.3f}", flush=True)
        if z < FALL_Z or abs(r) > FALL_RP or abs(p) > FALL_RP:
            fallen = True
            fall_t = t
            print(f"[RECUL] {lane_name} run{run_idx} CHUTE t={t:.1f}s z={z:.3f}", flush=True)
            break
    csv_f.close()
    x_fin = float(d.qpos[0])
    res = {"lane": lane_name, "run": run_idx, "vx": vx, "duration_s": duration_s,
           "dx_m": round(x_fin - x0, 3), "zmin": round(zmin, 3), "rpmax": round(rpmax, 3),
           "fallen": bool(fallen), "fall_t": fall_t,
           "wall_s": round(time.time() - t0, 1), "log": csv_path}
    print(f"[RECUL] {lane_name} run{run_idx} FIN dx={res['dx_m']:+.3f}m zmin={res['zmin']:.3f} "
          f"fallen={fallen}", flush=True)
    return res


def main():
    p = argparse.ArgumentParser(description="Test headless RPL mono-caméra (baseline / TestA / TestB / recul)")
    p.add_argument("--mode", default="all",
                   choices=["baseline", "testA", "testB", "stance", "recul", "all"])
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--walk-vx", type=float, default=0.6)
    p.add_argument("--walk-dur", type=float, default=30.0)
    p.add_argument("--log-dir", default="/tmp/rpl_singlecam")
    args = p.parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    results = []

    if args.mode in ("baseline", "all"):
        for i in range(args.runs):
            results.append(run_rpl("baseline", SCENE_29, args.walk_dur, args.walk_vx, i, args.log_dir))
    if args.mode in ("testA", "all"):
        for i in range(args.runs):
            results.append(run_rpl("testA", SCENE_29, args.walk_dur, args.walk_vx, i, args.log_dir))
    if args.mode in ("testB", "all"):
        for i in range(args.runs):
            results.append(run_rpl("testB", SCENE_29_HEAD, args.walk_dur, args.walk_vx, i, args.log_dir))
    if args.mode in ("stance", "all"):
        # complément Test A (sécurité) : stance 60 s, canal arrière figé, sol plat
        for i in range(1):
            results.append(run_rpl("testA", SCENE_29, 60.0, 0.0, i, args.log_dir))
    if args.mode in ("recul", "all"):
        for lane_name in ("homie", "motion"):
            for i in range(2):
                results.append(run_recul(lane_name, i, 10.0, -0.3, args.log_dir))

    summary = os.path.join(args.log_dir, f"summary_{args.mode}.json")
    with open(summary, "w") as f:
        json.dump(results, f, indent=2)
    print("=" * 78)
    print(f"RÉSUMÉ mode={args.mode} ({summary}) :")
    for r in results:
        if "lane" in r:
            print(f"  recul {r['lane']:<6s} run{r['run']} dx={r['dx_m']:+.3f} zmin={r['zmin']:.3f} "
                  f"fallen={r['fallen']}")
        else:
            print(f"  {r['variant']:<9s} run{r['run']} dx={r['dx_m']:+.3f} zmin={r['zmin']:.3f} "
                  f"rpmax={r['rpmax']:.3f} obs={r['obstacles_franchis']} fallen={r['fallen']} "
                  f"scene={r['scene']}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
