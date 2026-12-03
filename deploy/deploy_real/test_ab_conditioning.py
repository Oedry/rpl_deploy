#!/usr/bin/env python3
# CHANGEMENTS (M1.7-P5) : fichier 100 % nouveau (deploy/deploy_real/test_ab_conditioning.py).
# TEST A/B mesuré du conditionnement manette :
#   - même figure scriptée (avant 10 s vx=0.3, côté 5 s vy=0.3, rotation 5 s wz=0.5, arrêt 5 s)
#   - + bruit RÉEL mesuré rejoué (logs/P5_manette_reelle.csv, consignes brutes 30 s pilotage
#     Xbox, tuilées sur 25 s) -> A/B déterministe et reproductible ;
#   - run A "brut" (sans conditionnement) vs run B "conditionné" (ConditionedTeleop) ;
#   - métriques churn (inversions de signe /s, écart-type) sur la consigne ENTRANT dans le
#     runtime (colonne *_raw du CSV), déplacements, chute ; frames PNG 10 fps + mp4 (ffmpeg
#     embarqué imageio-ffmpeg) pour les deux runs.
# Garde : réduction chiffrée du churn en conditionné + pas de chute ajoutée.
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
from gamepad_conditioning import ConditionedTeleop  # noqa: E402
from homie_lane import HOMIE_KD29, HOMIE_KP29  # noqa: E402
from policy_homie import HomiePolicy  # noqa: E402
from runtime import Runtime, RuntimeConfig  # noqa: E402

SCENE = os.path.join(_DEPLOY_MUJOCO, "scene", "rpl_terrain_43dof.xml")
POLICY = os.path.join(_DEPLOY_MUJOCO, "policies", "homie_deploy_g1_27dof.onnx")
HOMIE_CFG = os.path.join(_DEPLOY_MUJOCO, "configs", "homie_lane_43dof.yaml")
LOGS = os.path.join(_HERE, "logs")
SIM_DT = 0.002

FIGURE = [  # (durée s, consigne) : avant 10 s, côté 5 s, rotation 5 s, arrêt 5 s
    (10.0, (0.3, 0.0, 0.0)),
    (5.0, (0.0, 0.3, 0.0)),
    (5.0, (0.0, 0.0, 0.5)),
    (5.0, (0.0, 0.0, 0.0)),
]
DUR = sum(d for d, _ in FIGURE)


def load_noise() -> np.ndarray:
    """Bruit réel mesuré (consignes brutes P5, 50 Hz), tuilé sur DUR secondes -> (N,3)."""
    rows = list(csv.DictReader(open(os.path.join(LOGS, "P5_manette_reelle.csv"))))
    sig = np.array([[float(r["vx_raw"]), float(r["vy_raw"]), float(r["wz_raw"])] for r in rows])
    n = int(DUR * 50) + 1
    reps = int(np.ceil(n / len(sig)))
    return np.tile(sig, (reps, 1))[:n]


class NoisyFigureTeleop:
    """Figure scriptée + bruit réel rejoué. read(now) -> (cmd, now)."""

    def __init__(self, noise: np.ndarray):
        self.noise = noise
        self.bounds = np.cumsum([d for d, _ in FIGURE])
        self.phases = [c for _, c in FIGURE]

    def read(self, now: float):
        i = min(int(now * 50), len(self.noise) - 1)
        phase = int(np.searchsorted(self.bounds, now, side="right"))
        phase = min(phase, len(self.phases) - 1)
        return tuple(np.asarray(self.phases[phase]) + self.noise[i]), now

    def close(self):
        pass


def run_one(tag: str, teleop, render_dir: str):
    log = os.path.join(LOGS, f"AB_{tag}.csv")
    policy = HomiePolicy(POLICY, yaml.load(open(HOMIE_CFG), Loader=yaml.FullLoader))
    backend = MuJoCoBackend(SCENE, sim_dt=SIM_DT, spawner=policy.spawn_mujoco,
                            render_dir=render_dir, render_fps=10)
    rt = Runtime(backend, policy, teleop, HOMIE_KP29, HOMIE_KD29, RuntimeConfig(log_path=log))
    print(f"[AB] run {tag} : {DUR}s, log={log}, frames={render_dir}", flush=True)
    stats = rt.run(DUR)
    rt.close()
    return stats, log


def metrics(log: str) -> dict:
    rows = list(csv.DictReader(open(log)))
    t = np.array([float(r["t"]) for r in rows])
    out = {"dur": t[-1], "fallen": any(int(r["fallen"]) for r in rows),
           "z_min": min(float(r["z"]) for r in rows)}
    for k in ("vx", "vy", "wz"):
        a = np.array([float(r[k + "_raw"]) for r in rows])  # consigne ENTRANT dans le runtime
        sgn = np.sign(a); sgn[sgn == 0] = 1
        out[k + "_std"] = float(a.std())
        out[k + "_inv_s"] = float((np.diff(sgn) != 0).sum() / t[-1])
    vx = np.array([float(r["vx_raw"]) for r in rows])
    out["t_vx_lt_01"] = float((vx < 0.1).sum() / 50)
    x = np.array([float(r["x"]) for r in rows]); y = np.array([float(r["y"]) for r in rows])
    yaw = np.unwrap(np.array([float(r["yaw"]) for r in rows]))
    out["dx"], out["dy"], out["dyaw"] = float(x[-1] - x[0]), float(y[-1] - y[0]), float(yaw[-1] - yaw[0])
    return out


def make_video(render_dir: str, out_mp4: str, fps: int = 10):
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return False
    r = subprocess.run([ffmpeg, "-y", "-framerate", str(fps), "-i",
                        os.path.join(render_dir, "frame_%05d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", out_mp4],
                       capture_output=True, text=True)
    return r.returncode == 0 and os.path.exists(out_mp4)


def main() -> int:
    os.makedirs(LOGS, exist_ok=True)
    noise = load_noise()
    print(f"[AB] figure {FIGURE} + bruit réel P5 rejoué ({len(noise)} éch.)", flush=True)

    stats_a, log_a = run_one("brut", NoisyFigureTeleop(noise), os.path.join(LOGS, "ab_brut_frames"))
    stats_b, log_b = run_one("cond", ConditionedTeleop(NoisyFigureTeleop(noise)),
                             os.path.join(LOGS, "ab_cond_frames"))

    ma, mb = metrics(log_a), metrics(log_b)
    print("\n===== A/B conditionnement manette =====", flush=True)
    hdr = f"{'métrique':22s} {'BRUT':>12s} {'CONDITIONNÉ':>12s}"
    print(hdr, flush=True)
    rows = []
    for k in ("vx_inv_s", "vy_inv_s", "wz_inv_s", "vx_std", "vy_std", "wz_std", "t_vx_lt_01"):
        rows.append((k, ma[k], mb[k]))
    rows.append(("fallen", ma["fallen"], mb["fallen"]))
    rows.append(("z_min", round(ma["z_min"], 3), round(mb["z_min"], 3)))
    rows.append(("dx (m)", round(ma["dx"], 2), round(mb["dx"], 2)))
    rows.append(("dy (m)", round(ma["dy"], 2), round(mb["dy"], 2)))
    rows.append(("dyaw (rad)", round(ma["dyaw"], 2), round(mb["dyaw"], 2)))
    for k, a, b in rows:
        print(f"{k:22s} {a!s:>12} {b!s:>12}", flush=True)

    churn_a = ma["vx_inv_s"] + ma["vy_inv_s"] + ma["wz_inv_s"]
    churn_b = mb["vx_inv_s"] + mb["vy_inv_s"] + mb["wz_inv_s"]
    redux = 100.0 * (churn_a - churn_b) / churn_a if churn_a > 0 else 0.0
    print(f"\nchurn total (inversions/s): brut={churn_a:.2f} -> conditionné={churn_b:.2f} "
          f"(réduction {redux:.0f}%)", flush=True)

    va = make_video(os.path.join(LOGS, "ab_brut_frames"), os.path.join(LOGS, "AB_brut.mp4"))
    vb = make_video(os.path.join(LOGS, "ab_cond_frames"), os.path.join(LOGS, "AB_cond.mp4"))
    print(f"vidéos: AB_brut.mp4={va}, AB_cond.mp4={vb} (frames PNG dans logs/ab_*_frames/)", flush=True)

    ok = (churn_b < churn_a) and (not mb["fallen"]) and (not ma["fallen"])
    print(f"critère de garde (churn réduit, 0 chute des deux côtés): {'PASS' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
