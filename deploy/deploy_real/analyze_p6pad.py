#!/usr/bin/env python3
# CHANGEMENTS (M5-P6) : fichier 100 % nouveau (deploy/deploy_real/analyze_p6pad.py).
# Analyse des sessions manette P6pad_* (90 s, --view --condition on) : par phase de la
# grille simulée (durées figées), % du temps debout immobile (|v|<0.05 m/s), vx_cmd min
# (preuve du clamp vx>=0, pas de recul), chutes, z_min. Ne fait que LIRE les CSV produits.
import csv
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(_HERE, "logs")

# grille simulée P6 (doit correspondre au --script passé à run_real.py)
GRILLE = [
    ("vx=0.15", 5.0), ("vx=0.5", 5.0), ("vy=+0.4", 10.0), ("wz=+0.8", 10.0),
    ("vx=0.05 (shuffle)", 10.0), ("recul tenté vx=-0.5", 5.0), ("vx=0.3", 15.0),
    ("stop", 10.0), ("vx=0.5", 10.0), ("stop", 10.0),
]


def analyze(path: str) -> dict:
    rows = list(csv.DictReader(open(path)))
    t = np.array([float(r["t"]) for r in rows])
    x = np.array([float(r["x"]) for r in rows])
    y = np.array([float(r["y"]) for r in rows])
    yaw = np.unwrap(np.array([float(r["yaw"]) for r in rows]))
    z = np.array([float(r["z"]) for r in rows])
    vx_cmd = np.array([float(r["vx_cmd"]) for r in rows])
    vx_raw = np.array([float(r["vx_raw"]) for r in rows])
    fallen = np.array([int(r["fallen"]) for r in rows])
    # vitesse horizontale mesurée entre ticks policy (dt=0.02 s)
    v = np.hypot(np.diff(x), np.diff(y)) / np.diff(t)
    out = {
        "dur_s": float(t[-1] - t[0]),
        "fallen": bool(fallen.any()),
        "z_min": float(z.min()),
        "vx_cmd_min": float(vx_cmd.min()),
        "vx_raw_min": float(vx_raw.min()),
        "pct_immobile": float((v < 0.05).mean() * 100.0),
        "dx_total": float(x[-1] - x[0]),
        "dy_total": float(y[-1] - y[0]),
        "dyaw_total": float(yaw[-1] - yaw[0]),
        "phases": [],
    }
    bounds = np.cumsum([d for _, d in GRILLE])
    prev = 0.0
    for (label, _), b in zip(GRILLE, bounds):
        i0, i1 = int(np.searchsorted(t, prev)), int(np.searchsorted(t, b)) - 1
        out["phases"].append({
            "label": label,
            "dx": float(x[i1] - x[i0]), "dy": float(y[i1] - y[i0]),
            "dyaw": float(yaw[i1] - yaw[i0]), "z_min": float(z[i0:i1 + 1].min()),
            "vx_cmd_min": float(vx_cmd[i0:i1 + 1].min()),
        })
        prev = b
    return out


def main() -> int:
    import json
    res = {}
    for lane in ("fastsac", "homie"):
        for mode in ("sim", "real"):
            p = os.path.join(LOGS, f"P6pad_{lane}_{mode}.csv")
            if os.path.exists(p):
                res[f"{lane}_{mode}"] = analyze(p)
    for k, v in res.items():
        print(f"== {k}: dur={v['dur_s']:.1f}s fallen={v['fallen']} z_min={v['z_min']:.3f} "
              f"vx_cmd_min={v['vx_cmd_min']:+.3f} vx_raw_min={v['vx_raw_min']:+.3f} "
              f"pct_immobile={v['pct_immobile']:.0f}% dx={v['dx_total']:+.2f} dy={v['dy_total']:+.2f} "
              f"dyaw={v['dyaw_total']:+.2f}", flush=True)
        for ph in v["phases"]:
            print(f"   {ph['label']:22s} dx={ph['dx']:+6.2f} dy={ph['dy']:+6.2f} "
                  f"dyaw={ph['dyaw']:+6.2f} z_min={ph['z_min']:.3f} vx_cmd_min={ph['vx_cmd_min']:+.2f}",
                  flush=True)
    with open(os.path.join(LOGS, "summary_P6pad.json"), "w") as f:
        json.dump(res, f, indent=2, default=str)
    print("-> logs/summary_P6pad.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
