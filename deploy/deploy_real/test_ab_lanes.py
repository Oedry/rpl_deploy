#!/usr/bin/env python3
# CHANGEMENTS (M1.7-P5) : fichier 100 % nouveau (deploy/deploy_real/test_ab_lanes.py).
# A/B scripté homie vs motion : même figure (avance 10 s vx=0.4, rotation 5 s wz=0.5,
# côté 5 s vy=0.3, arrêt 5 s), 3 runs par lane, scène 43dof identique. Métriques :
# distance réelle vs commandée, dyaw, dy, chutes, z_min + frames 10 fps -> mp4 par run.
import csv
import os
import subprocess
import sys

os.environ["MUJOCO_GL"] = "egl"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("ORT_NUM_THREADS", "1")

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEPLOY_MUJOCO = os.path.abspath(os.path.join(_HERE, "..", "deploy_mujoco"))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (_HERE, _DEPLOY_MUJOCO, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from adapter_mujoco import MuJoCoBackend  # noqa: E402
from homie_lane import HOMIE_KD29, HOMIE_KP29  # noqa: E402
from policy_homie import HomiePolicy  # noqa: E402
from policy_motion import KDS29 as MOTION_KDS29, KPS29 as MOTION_KPS29, MotionPolicy  # noqa: E402
from runtime import Runtime, RuntimeConfig  # noqa: E402
from teleop import ScriptedTeleop  # noqa: E402

SCENE = os.path.join(_DEPLOY_MUJOCO, "scene", "rpl_terrain_43dof.xml")
HOMIE_POLICY = os.path.join(_DEPLOY_MUJOCO, "policies", "homie_deploy_g1_27dof.onnx")
MOTION_POLICY = os.path.join(_REPO_ROOT, "deploy", "pre_train", "g1", "motion.pt")
HOMIE_CFG = os.path.join(_DEPLOY_MUJOCO, "configs", "homie_lane_43dof.yaml")
LOGS = os.path.join(_HERE, "logs")
SIM_DT = 0.002

# figure identique pour les deux lanes : avance 10 s vx=0.4, rotation 5 s wz=0.5,
# côté 5 s vy=0.3 (motion : testé, voir MOTION_NOTES — vy non validé en sim), arrêt 5 s
FIGURE = [
    (10.0, (0.4, 0.0, 0.0)),
    (5.0, (0.0, 0.0, 0.5)),
    (5.0, (0.0, 0.3, 0.0)),
    (5.0, (0.0, 0.0, 0.0)),
]
DUR = sum(d for d, _ in FIGURE)
N_RUNS = 3


def run_one(lane: str, run_idx: int):
    tag = f"lane_{lane}_run{run_idx}"
    log = os.path.join(LOGS, f"AB_{tag}.csv")
    frames = os.path.join(LOGS, f"ab_{tag}_frames")
    if lane == "homie":
        policy = HomiePolicy(HOMIE_POLICY, yaml.load(open(HOMIE_CFG), Loader=yaml.FullLoader))
        kps, kds = HOMIE_KP29, HOMIE_KD29
    else:
        policy = MotionPolicy(MOTION_POLICY)
        kps, kds = MOTION_KPS29, MOTION_KDS29
    backend = MuJoCoBackend(SCENE, sim_dt=SIM_DT, spawner=policy.spawn_mujoco,
                            render_dir=frames, render_fps=10)
    rt = Runtime(backend, policy, ScriptedTeleop([(d, c, True) for d, c in FIGURE]),
                 kps, kds, RuntimeConfig(log_path=log))
    print(f"[AB-LANES] {tag} : {DUR}s", flush=True)
    stats = rt.run(DUR)
    rt.close()
    return stats, log, frames


def metrics(log: str) -> dict:
    rows = list(csv.DictReader(open(log)))
    t = np.array([float(r["t"]) for r in rows])
    x = np.array([float(r["x"]) for r in rows])
    y = np.array([float(r["y"]) for r in rows])
    yaw = np.unwrap(np.array([float(r["yaw"]) for r in rows]))
    z = np.array([float(r["z"]) for r in rows])
    f = np.array([int(r["fallen"]) for r in rows])
    out = {"fallen": bool(f.any()), "fall_t": float(t[f.astype(bool)][0]) if f.any() else None,
           "z_min": float(z.min())}
    # suivi par phase (repère monde ; figure en ligne droite depuis yaw≈0 sauf drift)
    b = np.cumsum([d for d, _ in FIGURE])
    for i, (t0, t1) in enumerate(zip([0.0] + list(b[:-1]), b)):
        i0, i1 = int(np.searchsorted(t, t0)), int(np.searchsorted(t, t1)) - 1
        out[f"phase{i}_dx"] = float(x[i1] - x[i0])
        out[f"phase{i}_dy"] = float(y[i1] - y[i0])
        out[f"phase{i}_dyaw"] = float(yaw[i1] - yaw[i0])
    return out


def make_video(frames: str, out_mp4: str, fps: int = 10) -> bool:
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return False
    r = subprocess.run([ff, "-y", "-framerate", str(fps), "-i",
                        os.path.join(frames, "frame_%05d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", out_mp4],
                       capture_output=True)
    return r.returncode == 0 and os.path.exists(out_mp4)


def main() -> int:
    os.makedirs(LOGS, exist_ok=True)
    results = {}
    for lane in ("homie", "motion"):
        results[lane] = []
        for i in range(N_RUNS):
            stats, log, frames = run_one(lane, i)
            m = metrics(log)
            m["stats_fallen"] = stats["fallen"]
            results[lane].append(m)
            ok_video = make_video(frames, os.path.join(LOGS, f"AB_lane_{lane}_run{i}.mp4"))
            print(f"[AB-LANES] {lane} run{i}: fallen={m['fallen']} z_min={m['z_min']:.3f} "
                  f"dx_p0={m['phase0_dx']:+.2f} dyaw_p1={m['phase1_dyaw']:+.2f} "
                  f"dy_p2={m['phase2_dy']:+.2f} video={ok_video}", flush=True)
    print("\n===== COMPARATIF homie vs motion (figure : vx=0.4 x10s, wz=0.5 x5s, vy=0.3 x5s, stop) =====",
          flush=True)
    print(f"{'lane':8s} {'run':4s} {'chute':6s} {'z_min':7s} {'dx(attendu~4m)':>15s} {'dyaw(attendu~2.5)':>17s} {'dy(attendu~1.5)':>15s}", flush=True)
    for lane, ms in results.items():
        for i, m in enumerate(ms):
            print(f"{lane:8s} {i:<4d} {str(m['fallen']):6s} {m['z_min']:7.3f} "
                  f"{m['phase0_dx']:>+15.2f} {m['phase1_dyaw']:>+17.2f} {m['phase2_dy']:>+15.2f}", flush=True)
    import json
    with open(os.path.join(LOGS, "summary_AB_lanes.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
