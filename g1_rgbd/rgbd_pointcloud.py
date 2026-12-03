"""Nuage de points 3D temps réel depuis la caméra de tête du G1-D (RealSense D435i).

Reçoit RGB + profondeur via ZeroMQ (voir camera_tete_g1d.py), projette chaque pixel
valide en point 3D avec les intrinsèques de la D435i en 848 x 480, et construit un
open3d.geometry.PointCloud coloré.

Ce programme est un programme de perception séparé : il ne contrôle pas le robot.
Ne jamais ouvrir de fenêtre (cv2.imshow / open3d) dans un programme qui envoie des
ordres au robot.

Dépendances : pip install -r requirements.txt  (pyzmq, opencv-python, numpy, open3d)

Exemples :
    python rgbd_pointcloud.py                          # enregistre le nuage dans data/cloud.ply
    python rgbd_pointcloud.py --visualiser             # ouvre en plus la fenêtre 3D Open3D
    python rgbd_pointcloud.py --save data/ma_capture.ply --max-frames 50
    python rgbd_pointcloud.py --robot 192.168.123.164
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import zmq

import camera_tete_g1d as cam

DOSSIER_DATA = Path(__file__).resolve().parent / "data"


def frame_vers_nuage(bgr: np.ndarray, depth_mm: np.ndarray) -> o3d.geometry.PointCloud:
    """Projette une frame RGB-D en nuage de points 3D coloré (repère caméra : x droite, y bas, z devant).

    Args:
        bgr: L'image couleur BGR (H, W, 3).
        depth_mm: La profondeur uint16 en millimètres (H, W), alignée sur la couleur ; 0 = pas de mesure.

    Returns:
        Le nuage de points, avec un point et une couleur par pixel de profondeur valide.
    """
    h, w = depth_mm.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    z = depth_mm.astype(np.float64) / 1000.0  # mm -> m
    x = (u - cam.CX) * z / cam.FX
    y = (v - cam.CY) * z / cam.FY
    valide = depth_mm > 0  # 0 = pas de mesure
    points = np.stack([x, y, z], axis=-1)[valide]
    couleurs = bgr[valide][:, ::-1].astype(np.float64) / 255.0  # BGR -> RGB, [0, 1]
    nuage = o3d.geometry.PointCloud()
    nuage.points = o3d.utility.Vector3dVector(points)
    nuage.colors = o3d.utility.Vector3dVector(couleurs)
    return nuage


def main() -> None:
    """Reçoit les frames, construit le nuage, l'enregistre en .ply et affiche les stats de cadence."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--robot", default=cam.ROBOT, help="adresse de l'ordinateur du robot")
    p.add_argument("--save", default=str(DOSSIER_DATA / "cloud.ply"), help="chemin du .ply de sortie")
    p.add_argument("--visualiser", action="store_true", help="ouvre la fenêtre 3D Open3D")
    p.add_argument("--max-frames", type=int, default=0, help="arrête après N frames reçues (0 = infini)")
    a = p.parse_args()

    DOSSIER_DATA.mkdir(exist_ok=True)

    ctx = zmq.Context()
    couleur = cam.abonner(ctx, a.robot, cam.PORT_COULEUR)
    profondeur = cam.abonner(ctx, a.robot, cam.PORT_PROFONDEUR)
    n, t0 = 0, time.monotonic()
    try:
        while True:
            bgr, depth_mm = cam.lire(couleur, profondeur)
            if bgr is None:
                print(f"Aucune image depuis {cam.DELAI_MS / 1000:.0f} s : câble, IP du PC, robot ?", flush=True)
                continue
            h, w = bgr.shape[:2]
            if (w, h) != (848, 480):
                print(f"attention : résolution {w}x{h} inattendue (attendu 848x480)", flush=True)
            if depth_mm is None:
                continue
            nuage = frame_vers_nuage(bgr, depth_mm)
            o3d.io.write_point_cloud(a.save, nuage)
            n += 1
            dt = time.monotonic() - t0
            if dt >= 2.0:
                print(
                    f"{n / dt:.1f} frames/s, {w}x{h}, "
                    f"{len(nuage.points)} points valides, nuage -> {a.save}",
                    flush=True,
                )
                n, t0 = 0, time.monotonic()
            if a.visualiser:
                o3d.visualization.draw_geometries([nuage], window_name="nuage RGB-D G1-D")
            if a.max_frames and n >= a.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        couleur.close(linger=0)
        profondeur.close(linger=0)
        ctx.term()


if __name__ == "__main__":
    main()
