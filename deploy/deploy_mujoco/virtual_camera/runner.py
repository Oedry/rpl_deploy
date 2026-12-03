#!/usr/bin/env python3
"""CLI caméra virtuelle — mode hors ligne (fichiers).

Exemple (dans g1_simulation, GL disponible) :
  python3 -m virtual_camera.runner \
    --scene scene/scenario_carton_mur.xml \
    --poses virtual_camera/poses_example.yaml \
    --out /workspace/exports/keyframes

Mode ROS (mêmes topics/frames que la sim complète) : à lancer depuis run_sim.py
avec SIM_ROS2_SENSORS=1 — la caméra virtuelle réutilise G1ROS2Sensors, donc le
mode ROS est fourni par la sim elle-même ; ce CLI est le mode hors ligne.
"""

import argparse
import os

import yaml

from .keyframes import write_session_meta
from .session import VirtualCameraSession, new_session_dir


def load_poses(path: str) -> list:
    with open(path) as f:
        data = yaml.safe_load(f)
    poses = data["poses"] if isinstance(data, dict) else data
    out = []
    for p in poses:
        out.append({"x": float(p["x"]), "y": float(p["y"]), "yaw": float(p.get("yaw", 0.0))})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Caméra virtuelle G1 (hors ligne)")
    ap.add_argument("--scene", required=True, help="XML de scène/scénario")
    ap.add_argument("--poses", required=True, help="YAML : liste {x, y, yaw}")
    ap.add_argument("--out", default=None, help="racine keyframes (défaut : exports)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--burst", type=int, default=3)
    ap.add_argument("--settle", type=float, default=1.0, help="délai avant capture (s sim)")
    ap.add_argument("--margin", type=float, default=0.02, help="marge collision (m)")
    ap.add_argument("--noise-k", type=float, default=None, help="k du bruit sigma=k*z^2 (défaut : off)")
    args = ap.parse_args()

    poses = load_poses(args.poses)
    noise = {"k_noise_per_m": args.noise_k} if args.noise_k is not None else None
    out_dir = args.out or new_session_dir()
    os.makedirs(out_dir, exist_ok=True)

    session = VirtualCameraSession(
        args.scene, seed=args.seed, burst=args.burst, settle_s=args.settle,
        collision_margin_m=args.margin, noise=noise,
    )
    session.write_session_meta(out_dir, poses)

    accepted, refused = 0, 0
    for p in poses:
        res = session.capture_pose(p["x"], p["y"], p["yaw"], out_dir=out_dir)
        if res.get("ok"):
            accepted += 1
            print(f"[VC] OK  ({p['x']:.2f},{p['y']:.2f},{p['yaw']:+.2f}) "
                  f"-> {res.get('keyframe_dir')} netteté={res['best_sharpness']:.1f}")
        else:
            refused += 1
            print(f"[VC] REFUS ({p['x']:.2f},{p['y']:.2f},{p['yaw']:+.2f}) "
                  f"[{res['check'].get('stage', '?')}] {res['check'].get('reason', res.get('reason', ''))}")
    print(f"[VC] session : {accepted} capturées, {refused} refusées -> {out_dir}")


if __name__ == "__main__":
    main()
