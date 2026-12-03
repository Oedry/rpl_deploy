#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# CHANGEMENTS (hackathon, 100 % ADDITIF) : test_rpl_headcam_pitch_headless.py —
# suite de M1.5 (Test B échoué), expériences H1 (B'-15° / B'-30°) et H2 (B-plat) :
#   - B'-15°  : scène scene/rpl_terrain_29dof_headcam_p15.xml (cam_front_depth tête
#     pitch -15°, euler="0 -0.2618 -1.57", même convention que la caméra torse avant
#     du contrat), fovy 58, émulation min depth 0.3 m, canal arrière figé — 3 runs.
#   - B'-30°  : idem pitch -30° (scene/rpl_terrain_29dof_headcam_p30.xml) — 3 runs.
#   - BASELINE PLAT : lane RPL standard (2 caméras torse) sur scène plate dégagée
#     scene/rpl_flat_29dof.xml — 3 runs.
#   - B-PLAT  : config Test B exacte (cam tête pitch 0, fovy 58, min depth 0.3,
#     canal arrière figé) sur scene/rpl_flat_29dof_headcam.xml, MÊME spawn (0,0) — 3 runs.
#
# Protocole identique au harnais M1.5 (test_rpl_singlecam_headless.py, NON modifié) :
# spawn (0,0), vx=0.6, 30 s, sim 500 Hz / policy 50 Hz, chute si z<0.30 ou
# |roll/pitch|>0.8. Ce fichier IMPORTE run_rpl et les lanes du harnais M1.5 et ne
# fait que chaîner les runs sur les nouvelles scènes ; aucun fichier existant modifié.
#
# Lancement (depuis deploy/deploy_mujoco) :
#   MUJOCO_GL=egl PYTHONPATH=../.. ~/rpl_deploy/venv/bin/python \
#     dev/test_rpl_headcam_pitch_headless.py --mode all --runs 3
#   modes : terrain (baseline+b15+b30) | flat (baseline_flat+bplat) | all
# ---------------------------------------------------------------------------
import argparse
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

os.environ.setdefault("MUJOCO_GL", "egl")  # règle 3 (posée aussi par le harnais M1.5)

import test_rpl_singlecam_headless as m15  # noqa: E402  (harnais M1.5, non modifié)

_DEPLOY = m15._DEPLOY
SCENE_TERRAIN = m15.SCENE_29                       # baseline M1.5 (2 cam torse)
SCENE_P15 = os.path.join(_DEPLOY, "scene", "rpl_terrain_29dof_headcam_p15.xml")
SCENE_P30 = os.path.join(_DEPLOY, "scene", "rpl_terrain_29dof_headcam_p30.xml")
SCENE_FLAT = os.path.join(_DEPLOY, "scene", "rpl_flat_29dof.xml")
SCENE_FLAT_HEAD = os.path.join(_DEPLOY, "scene", "rpl_flat_29dof_headcam.xml")

# variante mesurée -> (classe-lane du harnais M1.5, scène)
PLAN = {
    "baseline_terrain": ("baseline", SCENE_TERRAIN),
    "b15":              ("testB", SCENE_P15),        # HeadCamRplLane + scène pitch -15°
    "b30":              ("testB", SCENE_P30),        # HeadCamRplLane + scène pitch -30°
    "baseline_flat":    ("baseline", SCENE_FLAT),
    "bplat":            ("testB", SCENE_FLAT_HEAD),  # HeadCamRplLane + scène plate tête pitch 0
}
MODES = {
    "terrain": ["baseline_terrain", "b15", "b30"],
    "flat": ["baseline_flat", "bplat"],
    "all": ["baseline_terrain", "b15", "b30", "baseline_flat", "bplat"],
}


def main():
    p = argparse.ArgumentParser(description="H1/H2 : pitch caméra tête et sol plat (suite M1.5)")
    p.add_argument("--mode", default="all", choices=list(MODES))
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--walk-vx", type=float, default=0.6)
    p.add_argument("--walk-dur", type=float, default=30.0)
    p.add_argument("--log-dir", default="/tmp/rpl_headcam_pitch")
    args = p.parse_args()

    results = []
    for name in MODES[args.mode]:
        lane_variant, scene = PLAN[name]
        log_dir = os.path.join(args.log_dir, name)
        os.makedirs(log_dir, exist_ok=True)
        for i in range(args.runs):
            r = m15.run_rpl(lane_variant, scene, args.walk_dur, args.walk_vx, i, log_dir)
            r["variant"] = name  # relabel : la classe M1.5 reste dans le log CSV
            results.append(r)

    summary = os.path.join(args.log_dir, f"summary_{args.mode}.json")
    os.makedirs(args.log_dir, exist_ok=True)
    with open(summary, "w") as f:
        json.dump(results, f, indent=2)
    print("=" * 78)
    print(f"RÉSUMÉ mode={args.mode} ({summary}) :")
    for r in results:
        print(f"  {r['variant']:<17s} run{r['run']} dx={r['dx_m']:+.3f} y_absmax={r['y_absmax']:.3f} "
              f"zmin={r['zmin']:.3f} rpmax={r['rpmax']:.3f} obs={r['obstacles_franchis']} "
              f"fallen={r['fallen']} scene={r['scene']}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
