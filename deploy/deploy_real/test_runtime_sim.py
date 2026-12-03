#!/usr/bin/env python3
# CHANGEMENTS (M1.7) : fichier 100 % nouveau (deploy/deploy_real/test_runtime_sim.py).
# CAMPAGNE DE PREUVE headless (M1.7) : P1-P4 en MuJoCo via le runtime réel + adapter,
# scène/modèle/lane homie EXACTEMENT ceux des tests M1 validés (rpl_terrain_29dof.xml,
# homie_deploy_g1_27dof.onnx, gains HOMIE_KP29/KD29). MUJOCO_GL=egl, déterministe,
# logs CSV dans deploy/deploy_real/logs/. Échec d'un P -> code retour non nul.
#   P1 stance 60 s : 0 chute
#   P2 téléop scriptée : vx=0.3 (10 s), vy=±0.3 (5 s chq), wz=±0.5 (5 s chq), arrêt
#   P3 PREUVE SANS RECAL : consigne vx=-0.3 -> distance ≈ 0 (vx clampé à 0)
#   P4 PREUVE WATCHDOG : coupure manette scriptée -> consignes zéro, robot debout 5 s
import csv
import json
import os
import sys

os.environ["MUJOCO_GL"] = "egl"          # headless (posé avant tout import mujoco)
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
from homie_lane import HOMIE_KD29, HOMIE_KP29  # noqa: E402  (gains lane homie, configs repo)
from policy_homie import HomiePolicy  # noqa: E402
from runtime import Runtime, RuntimeConfig  # noqa: E402
from teleop import NullTeleop, ScriptedTeleop  # noqa: E402

SCENE = os.path.join(_DEPLOY_MUJOCO, "scene", "rpl_terrain_43dof.xml")   # scène M1 homie (test_lateral/side)
POLICY = os.path.join(_DEPLOY_MUJOCO, "policies", "homie_deploy_g1_27dof.onnx")
HOMIE_CFG = os.path.join(_DEPLOY_MUJOCO, "configs", "homie_lane_43dof.yaml")
LOGS = os.path.join(_HERE, "logs")
SIM_DT = 0.002  # 500 Hz (simulation_dt config homie)


def _cfg() -> dict:
    with open(HOMIE_CFG) as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def run_case(name: str, duration: float, teleop) -> tuple[dict, str]:
    """Une run complète : policy homie + adapter MuJoCo + runtime + téléop donné."""
    os.makedirs(LOGS, exist_ok=True)
    log = os.path.join(LOGS, f"{name}.csv")
    policy = HomiePolicy(POLICY, _cfg())
    backend = MuJoCoBackend(SCENE, sim_dt=SIM_DT, spawner=policy.spawn_mujoco)
    cfg = RuntimeConfig(log_path=log)
    rt = Runtime(backend, policy, teleop, HOMIE_KP29, HOMIE_KD29, cfg)
    print(f"[PREUVE] === {name} : durée {duration}s, log {log}", flush=True)
    stats = rt.run(duration)
    rt.close()
    return stats, log


def read_log(log: str) -> dict:
    rows = list(csv.DictReader(open(log)))
    out = {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k != "event"}
    return out


def at(log: dict, t: float, col: str) -> float:
    """Valeur de la colonne au dernier échantillon de temps <= t."""
    ts = log["t"]
    i = int(np.searchsorted(ts, t, side="right")) - 1
    return float(log[col][max(i, 0)])


def main() -> int:
    only = None
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1]
    results = []

    def body_delta(d, t0, t1):
        """Déplacement dans le repère CORPS au début de phase (comme les tests M1
        qui loggent vx_body/vy_body) + dyaw."""
        yaw_u = np.unwrap(d["yaw"])
        i0 = int(np.searchsorted(d["t"], t0))
        i1 = int(np.searchsorted(d["t"], t1)) - 1
        dx = float(d["x"][i1] - d["x"][i0])
        dy = float(d["y"][i1] - d["y"][i0])
        y0 = float(yaw_u[i0])
        return (float(np.cos(y0) * dx + np.sin(y0) * dy),   # dx corps
                float(-np.sin(y0) * dx + np.cos(y0) * dy),  # dy corps
                float(yaw_u[i1] - yaw_u[i0]))               # dyaw

    # ---------------- P1 : stance 60 s ----------------
    if only in (None, "P1"):
        stats, log = run_case("P1_stance_60s", 60.0, NullTeleop())
        d = read_log(log)
        z_mean = float(np.mean(d["z"]))
        ok = (not stats["fallen"]) and stats["z_min"] is not None and stats["z_min"] > 0.45
        results.append(("P1", "stance 60 s, 0 chute",
                        f"fallen={stats['fallen']} z_min={stats['z_min']:.3f} "
                        f"z_mean={z_mean:.3f} rp_max={stats['rp_max']:.3f}", "PASS" if ok else "FAIL"))
        print(f"[P1] verdict={'PASS' if ok else 'FAIL'} z_min={stats['z_min']:.3f} z_mean={z_mean:.3f}", flush=True)

    # ---------------- P2 : téléop scriptée ----------------
    if only in (None, "P2"):
        phases = [
            (10.0, (0.3, 0.0, 0.0), True),    # avance vx=0.3
            (5.0, (0.0, 0.3, 0.0), True),     # côté +y
            (5.0, (0.0, -0.3, 0.0), True),    # côté -y
            (5.0, (0.0, 0.0, 0.5), True),     # rotation +wz
            (5.0, (0.0, 0.0, -0.5), True),    # rotation -wz
            (3.0, (0.0, 0.0, 0.0), True),     # arrêt
        ]
        dur = sum(ph[0] for ph in phases)
        stats, log = run_case("P2_teleop", dur, ScriptedTeleop(phases))
        d = read_log(log)
        dx, _, _ = body_delta(d, 0.0, 10.0)
        _, dy_p, _ = body_delta(d, 10.0, 15.0)
        _, dy_m, _ = body_delta(d, 15.0, 20.0)
        _, _, dyaw_p = body_delta(d, 20.0, 25.0)
        _, _, dyaw_m = body_delta(d, 25.0, 30.0)
        # seuils : déplacement significatif dans le BON sens + 0 chute. La vitesse
        # réelle est une caractéristique de la policy homie, pas du pipeline runtime
        # (rotation wz=0.8 -> 1.78 rad/5 s mesuré à part, wz=0.5 -> ~0.1-0.6 rad/5 s).
        ok = (not stats["fallen"]) and stats["z_min"] > 0.30 and dx >= 1.0 \
            and dy_p >= 0.5 and dy_m <= -0.5 and dyaw_p >= 0.10 and dyaw_m <= -0.10
        results.append(("P2", "avance/côtés/rotations sans chute (repère corps)",
                        f"dx={dx:.2f}m dy+={dy_p:+.2f}m dy-={dy_m:+.2f}m dyaw+={dyaw_p:+.2f}rad "
                        f"dyaw-={dyaw_m:+.2f}rad z_min={stats['z_min']:.3f} fallen={stats['fallen']}",
                        "PASS" if ok else "FAIL"))
        print(f"[P2] verdict={'PASS' if ok else 'FAIL'} dx={dx:.2f} dy+={dy_p:+.2f} dy-={dy_m:+.2f} "
              f"dyaw+={dyaw_p:+.2f} dyaw-={dyaw_m:+.2f}", flush=True)

    # ---------------- P3 : PREUVE SANS RECAL (vx=-0.3 -> clamp 0) ----------------
    if only in (None, "P3"):
        stats, log = run_case("P3_no_recul", 7.0, ScriptedTeleop([(5.0, (-0.3, 0.0, 0.0), True),
                                                                  (2.0, (0.0, 0.0, 0.0), True)]))
        d = read_log(log)
        dx_total = float(d["x"][-1] - d["x"][0])
        # déplacement pendant la fenêtre de consigne vx=-0.3, après 1 s de settling stance
        dx_cmd = abs(at(d, 5.0, "x") - at(d, 1.0, "x"))
        vx_cmd_max = float(np.max(np.abs(d["vx_cmd"][d["t"] <= 5.0])))  # consigne clampée envoyée
        ok = (not stats["fallen"]) and dx_cmd < 0.05 and vx_cmd_max <= 1e-6
        results.append(("P3", "consigne vx=-0.3 -> distance ~ 0 (vx clampé à 0, sans recal)",
                        f"|dx_fenetre_cmd|={dx_cmd:.4f}m |dx_total|={abs(dx_total):.4f}m "
                        f"vx_cmd_max_envoye={vx_cmd_max:.4f} fallen={stats['fallen']}",
                        "PASS" if ok else "FAIL"))
        print(f"[P3] verdict={'PASS' if ok else 'FAIL'} |dx_cmd|={dx_cmd:.4f}m vx_cmd={vx_cmd_max:.4f}", flush=True)

    # ---------------- P4 : PREUVE WATCHDOG manette ----------------
    if only in (None, "P4"):
        # 3 s manette vivante (stance), puis silence scriptée : consignes zéro, robot debout 5 s
        stats, log = run_case("P4_watchdog", 9.0, ScriptedTeleop([(3.0, (0.0, 0.0, 0.0), True),
                                                                  (6.0, (0.2, 0.0, 0.0), False)]))
        d = read_log(log)
        lat = stats["pad_zero_latency_s"]
        after = d["t"] >= 3.2
        vx_cmd_after = float(np.max(np.abs(d["vx_cmd"][after]))) if np.any(after) else -1.0
        z_tail_min = float(np.min(d["z"][d["t"] >= 4.0]))
        ok = (not stats["fallen"]) and lat is not None and lat <= 0.1 + 2 * SIM_DT + 1e-9 \
            and vx_cmd_after <= 1e-6 and z_tail_min > 0.45
        results.append(("P4", "coupure manette -> consignes zéro puis stance 5 s",
                        f"latence_zero={lat:.3f}s (seuil 0.1 s + 1 tick) vx_cmd_apres={vx_cmd_after:.4f} "
                        f"z_min_tail={z_tail_min:.3f} fallen={stats['fallen']}",
                        "PASS" if ok else "FAIL"))
        print(f"[P4] verdict={'PASS' if ok else 'FAIL'} latence={lat:.3f}s z_tail={z_tail_min:.3f}", flush=True)

    # ---------------- rapport console + JSON ----------------
    print("\n===== RÉSULTATS CAMPAGNE P1-P4 =====", flush=True)
    all_ok = True
    for name, desc, metrics, verdict in results:
        all_ok = all_ok and verdict == "PASS"
        print(f"{name} | {desc} | {metrics} | {verdict}", flush=True)
    summary = {"results": [{"proof": n, "desc": d_, "metrics": m, "verdict": v}
                           for n, d_, m, v in results],
               "all_pass": all_ok}
    with open(os.path.join(LOGS, "summary_P1_P4.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"all_pass={all_ok} — logs dans {LOGS}", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
