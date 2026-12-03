"""Keyframes sur disque (tâche D, première version : fichiers).

Format par keyframe, dans reconstruction/exports/keyframes/<session>/kf_XXXX/ :
  rgb.jpg       — RGB JPEG (qualité 92)
  depth.png     — profondeur 16 bits SANS perte (PNG, uint16, mm, 0 = invalide)
  meta.json     — id, stamp simulé, camera_info, pose caméra réelle (odom),
                  netteté (variance du Laplacien), visibilité objet, frame_id
Ces fichiers sont visibles des deux conteneurs (exports montés sur
/workspace/exports dans g1_reconstruction). Données générées : NON commitées
(.gitignore reconstruction/exports/).
"""

import json
import os

import cv2
import numpy as np


def sharpness_laplacian(rgb: np.ndarray) -> float:
    """Netteté = variance du Laplacien sur gris (cv2). 0 si image vide."""
    if rgb is None or rgb.size == 0:
        return 0.0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def write_keyframe(
    session_dir: str,
    index: int,
    stamp_sim: float,
    rgb: np.ndarray,
    depth_mm: np.ndarray,
    camera_info: dict,
    camera_pose_odom: dict,
    sharpness: float,
    visibility: dict | None = None,
) -> str:
    kf_dir = os.path.join(session_dir, f"kf_{index:04d}")
    os.makedirs(kf_dir, exist_ok=True)

    cv2.imwrite(os.path.join(kf_dir, "rgb.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(os.path.join(kf_dir, "depth.png"), depth_mm.astype(np.uint16))

    meta = {
        "id": index,
        "stamp_sim": float(stamp_sim),
        "frame_id": "odom",
        "camera_pose": camera_pose_odom,
        "camera_info": camera_info,
        "sharpness_laplacian_var": float(sharpness),
        "visibility": visibility or {},
        "depth_encoding": "16UC1 (mm, 0 = invalide)",
    }
    with open(os.path.join(kf_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return kf_dir


def write_session_meta(session_dir: str, scene: str, controller: str, poses: list) -> None:
    with open(os.path.join(session_dir, "session.json"), "w") as f:
        json.dump({"scene": scene, "controller": controller, "planned_poses": poses}, f, indent=2)
