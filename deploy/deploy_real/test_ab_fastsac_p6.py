#!/usr/bin/env python3
# CHANGEMENTS (M5-P6) : fichier 100 % nouveau (deploy/deploy_real/test_ab_fastsac_p6.py).
# Complète l'A/B M-H avec le protocole P6 exact (durées différentes des runs M-H 20 s) :
#   - latéral  vy=+0.4 sur 10 s : dy réel, dérive x, chutes ;
#   - rotation wz=+0.8 sur 10 s : dyaw réel, chutes ;
#   - basse vitesse vx=0.1 puis vx=0.3 sur 30 s : distance réelle (critère « bourré ») ;
#   3 runs par lane (homie + fastsac), mêmes protocoles, scène rpl_terrain_43dof.xml,
#   spawn (0,0), clamps runtime inchangés. Le protocole principal 3x30 s vx=0.5 est
#   déjà couvert par summary_AB_fastsac.json (M-H) et n'est PAS rejoué ici.
# Aucun fichier existant modifié.
import csv
import json
import os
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

from test_ab_fastsac import LOGS, SCENE, SIM_DT, make_lane, metrics, run_one  # noqa: E402

TESTS = [
    ("lateral_vy04_10s", 10.0, (0.0, 0.4, 0.0)),
    ("rotation_wz08_10s", 10.0, (0.0, 0.0, 0.8)),
    ("slow_vx01_30s", 30.0, (0.1, 0.0, 0.0)),
    ("slow_vx03_30s", 30.0, (0.3, 0.0, 0.0)),
]
N_RUNS = 3


def main() -> int:
    os.makedirs(LOGS, exist_ok=True)
    results = {}
    for name, dur, cmd in TESTS:
        fig = [(dur, cmd)]
        results[name] = {}
        for lane in ("homie", "fastsac"):
            results[name][lane] = []
            for i in range(N_RUNS):
                tag = f"p6_{lane}_{name}_run{i}"
                stats, log, _ = run_one(lane, tag, fig, render=False)
                m = metrics(log, fig)
                m["stats_fallen"] = stats["fallen"]
                results[name][lane].append(m)
                print(f"[AB-P6] {tag}: fallen={m['fallen']} z_min={m['z_min']:.3f} "
                      f"dx={m['dx']:+.2f} dy={m['dy']:+.2f} dyaw={m['dyaw']:+.2f}", flush=True)
    print("\n===== A/B P6 (3 runs par lane) =====", flush=True)
    for name, per_lane in results.items():
        print(f"--- {name} ---", flush=True)
        for lane, ms in per_lane.items():
            for i, m in enumerate(ms):
                print(f"{lane:8s} {i} chute={str(m['fallen']):6s} z_min={m['z_min']:7.3f} "
                      f"dx={m['dx']:+7.2f} dy={m['dy']:+7.2f} dyaw={m['dyaw']:+7.2f}", flush=True)
    with open(os.path.join(LOGS, "summary_AB_fastsac_p6.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)
    print("[AB-P6] résumé -> logs/summary_AB_fastsac_p6.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
