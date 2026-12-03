#!/usr/bin/env python3
# CHANGEMENTS (M5-fastsac) : fichier 100 % nouveau (deploy/deploy_real/test_ab_fastsac.py).
# A/B scripté homie (lane défaut, inchangée) vs fastsac (lane candidate) en sim MuJoCo,
# MÊME harnais que test_ab_lanes.py (MuJoCoBackend + Runtime + ScriptedTeleop, scène
# rpl_terrain_43dof.xml identique, spawn (0,0), sim 500 Hz / policy 50 Hz).
# Protocole principal : 3 runs x 30 s par lane, consigne vx=0.5 (clamps téléop du runtime
# inchangés : vx∈[0,0.5], vy∈±0.4, wz∈±0.8, pas de recul) ; métriques dx, dy, dyaw,
# z_min, chutes (+ fall_t) + frames 10 fps -> mp4 du meilleur run par lane.
# Tests ciblés (3 runs x 20 s par lane, sans rendu) : latéral vy=+0.4, rotation wz=+0.8,
# basse vitesse vx=0.1 puis vx=0.3 (critère « bourré »).
# Aucun fichier existant modifié : homie_lane.py / policy_homie.py / runtime.py lus tels quels.
import csv
import json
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
from policy_fastsac import FastsacPolicy  # noqa: E402
from policy_homie import HomiePolicy  # noqa: E402
from runtime import Runtime, RuntimeConfig  # noqa: E402
from teleop import ScriptedTeleop  # noqa: E402

SCENE = os.path.join(_DEPLOY_MUJOCO, "scene", "rpl_terrain_43dof.xml")
HOMIE_POLICY = os.path.join(_DEPLOY_MUJOCO, "policies", "homie_deploy_g1_27dof.onnx")
FASTSAC_POLICY = os.path.join(_DEPLOY_MUJOCO, "policies", "fastsac_g1_29dof.onnx")
HOMIE_CFG = os.path.join(_DEPLOY_MUJOCO, "configs", "homie_lane_43dof.yaml")
LOGS = os.path.join(_HERE, "logs")
SIM_DT = 0.002

# Protocole principal : 3 runs x 30 s, spawn (0,0), vx=0.5
MAIN_FIGURE = [(30.0, (0.5, 0.0, 0.0))]
MAIN_RUNS = 3
# Tests ciblés : (nom, durée, consigne) — 3 runs par lane
TARGETED = [
    ("lateral_vy04", 20.0, (0.0, 0.4, 0.0)),
    ("rotation_wz08", 20.0, (0.0, 0.0, 0.8)),
    ("slow_vx01", 20.0, (0.1, 0.0, 0.0)),
    ("slow_vx03", 20.0, (0.3, 0.0, 0.0)),
]
TARGETED_RUNS = 3


def make_lane(name: str):
    """Instancie la lane + retourne (policy, kps29, kds29)."""
    if name == "homie":
        policy = HomiePolicy(HOMIE_POLICY, yaml.load(open(HOMIE_CFG), Loader=yaml.FullLoader))
        return policy, HOMIE_KP29, HOMIE_KD29
    if name == "fastsac":
        policy = FastsacPolicy(FASTSAC_POLICY)
        return policy, policy.kps29, policy.kds29
    raise ValueError(name)


def run_one(lane: str, tag: str, figure, render: bool):
    log = os.path.join(LOGS, f"ABfs_{tag}.csv")
    frames = os.path.join(LOGS, f"abfs_{tag}_frames") if render else ""
    policy, kps, kds = make_lane(lane)
    backend = MuJoCoBackend(SCENE, sim_dt=SIM_DT, spawner=policy.spawn_mujoco,
                            render_dir=frames, render_fps=10)
    dur = sum(d for d, _ in figure)
    rt = Runtime(backend, policy, ScriptedTeleop([(d, c, True) for d, c in figure]),
                 kps, kds, RuntimeConfig(log_path=log))
    print(f"[AB-FS] {tag} : {dur}s", flush=True)
    stats = rt.run(dur)
    rt.close()
    return stats, log, frames


def metrics(log: str, figure) -> dict:
    rows = list(csv.DictReader(open(log)))
    t = np.array([float(r["t"]) for r in rows])
    x = np.array([float(r["x"]) for r in rows])
    y = np.array([float(r["y"]) for r in rows])
    yaw = np.unwrap(np.array([float(r["yaw"]) for r in rows]))
    z = np.array([float(r["z"]) for r in rows])
    f = np.array([int(r["fallen"]) for r in rows])
    out = {"fallen": bool(f.any()),
           "fall_t": float(t[f.astype(bool)][0]) if f.any() else None,
           "z_min": float(z.min()),
           "dx": float(x[-1] - x[0]), "dy": float(y[-1] - y[0]),
           "dyaw": float(yaw[-1] - yaw[0])}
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
    results = {"main": {}, "targeted": {}}
    for lane in ("homie", "fastsac"):
        results["main"][lane] = []
        for i in range(MAIN_RUNS):
            tag = f"{lane}_main_run{i}"
            stats, log, frames = run_one(lane, tag, MAIN_FIGURE, render=True)
            m = metrics(log, MAIN_FIGURE)
            m["stats_fallen"] = stats["fallen"]
            results["main"][lane].append(m)
            ok = make_video(frames, os.path.join(LOGS, f"ABfs_lane_{lane}_run{i}.mp4"))
            print(f"[AB-FS] {tag}: fallen={m['fallen']} z_min={m['z_min']:.3f} "
                  f"dx={m['dx']:+.2f} dy={m['dy']:+.2f} dyaw={m['dyaw']:+.2f} video={ok}", flush=True)
    for name, dur, cmd in TARGETED:
        fig = [(dur, cmd)]
        for lane in ("homie", "fastsac"):
            results["targeted"].setdefault(name, {})[lane] = []
            for i in range(TARGETED_RUNS):
                tag = f"{lane}_{name}_run{i}"
                stats, log, _ = run_one(lane, tag, fig, render=False)
                m = metrics(log, fig)
                m["stats_fallen"] = stats["fallen"]
                results["targeted"][name][lane].append(m)
                print(f"[AB-FS] {tag}: fallen={m['fallen']} z_min={m['z_min']:.3f} "
                      f"dx={m['dx']:+.2f} dy={m['dy']:+.2f} dyaw={m['dyaw']:+.2f}", flush=True)

    # ----- tableau comparatif
    print("\n===== A/B homie vs fastsac — protocole principal : 3 runs x 30 s, vx=0.5, spawn (0,0) =====",
          flush=True)
    print(f"{'lane':8s} {'run':4s} {'chute':6s} {'z_min':>7s} {'dx':>7s} {'dy':>7s} {'dyaw':>7s}", flush=True)
    for lane, ms in results["main"].items():
        for i, m in enumerate(ms):
            print(f"{lane:8s} {i:<4d} {str(m['fallen']):6s} {m['z_min']:7.3f} "
                  f"{m['dx']:+7.2f} {m['dy']:+7.2f} {m['dyaw']:+7.2f}", flush=True)
    print("\n===== tests ciblés (3 runs x 20 s par lane) =====", flush=True)
    for name, per_lane in results["targeted"].items():
        print(f"--- {name} ---", flush=True)
        for lane, ms in per_lane.items():
            for i, m in enumerate(ms):
                print(f"{lane:8s} {i:<4d} chute={str(m['fallen']):6s} z_min={m['z_min']:7.3f} "
                      f"dx={m['dx']:+7.2f} dy={m['dy']:+7.2f} dyaw={m['dyaw']:+7.2f}", flush=True)
    with open(os.path.join(LOGS, "summary_AB_fastsac.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)
    print("\n[AB-FS] résumé écrit dans logs/summary_AB_fastsac.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
