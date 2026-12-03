"""Tâche D — keyframes sur disque + contrainte k (séparation information/vérité)."""

import json
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, ".")
from conftest import DEPLOY_DIR  # noqa: E402
from virtual_camera.keyframes import sharpness_laplacian, write_keyframe  # noqa: E402

# Modules de PLANIFICATION : ne doivent JAMAIS lire le XML/meshes de l'objet.
PLANNER_MODULES = [
    "capabilities.py", "occupancy.py", "reachability.py", "collision.py",
    "perturbation.py", "noise.py", "virtual_robot.py", "session.py",
    "runner.py", "keyframes.py",
]
FORBIDDEN_STRINGS = ("Carton", "scenario_", "assets/visuel", "assets/collision")


def test_keyframe_ecriture_relecture(tmp_path):
    rgb = (np.random.default_rng(0).random((48, 64, 3)) * 255).astype(np.uint8)
    depth = (np.full((48, 64), 1533, dtype=np.uint16))
    depth[0, 0] = 0  # pixel invalide
    pose = {"frame_id": "odom", "position_m": [1.0, 2.0, 1.55],
            "yaw_rad": 0.3, "pitch_rad": -0.7, "roll_rad": 0.0}
    info = {"width": 640, "height": 480, "fx": 432.97, "fy": 432.97,
            "cx": 320.0, "cy": 240.0, "frame_id": "d435_color_optical_frame"}

    kf = write_keyframe(str(tmp_path), 3, 12.5, rgb, depth, info, pose, sharpness=17.9)

    assert os.path.basename(kf) == "kf_0003"
    img = cv2.imread(os.path.join(kf, "rgb.jpg"))
    assert img is not None and img.shape == (48, 64, 3)
    d16 = cv2.imread(os.path.join(kf, "depth.png"), cv2.IMREAD_UNCHANGED)
    assert d16.dtype == np.uint16
    assert np.array_equal(d16, depth), "profondeur PNG 16 bits doit être sans perte"
    meta = json.load(open(os.path.join(kf, "meta.json")))
    assert meta["id"] == 3
    assert meta["stamp_sim"] == 12.5
    assert meta["frame_id"] == "odom"
    assert meta["camera_pose"]["position_m"] == [1.0, 2.0, 1.55]
    assert meta["camera_info"]["fx"] == 432.97
    assert meta["sharpness_laplacian_var"] == 17.9


def test_nettete_laplacien_ordre():
    """Image floue -> netteté plus faible qu'une image texturée."""
    h, w = 96, 128
    yy, xx = np.mgrid[0:h, 0:w]
    sharp_img = ((xx * 7) ^ (yy * 13)).astype(np.uint8) % 255
    flat = np.full((h, w), 128, dtype=np.uint8)
    sharp_img = cv2.GaussianBlur(sharp_img, (3, 3), 0)
    assert sharpness_laplacian(cv2.cvtColor(sharp_img, cv2.COLOR_GRAY2RGB)) > \
        sharpness_laplacian(cv2.cvtColor(flat, cv2.COLOR_GRAY2RGB))


def test_contrainte_k_planificateur_ne_lit_pas_l_objet():
    """Aucun module hors evaluation/ ne référence le XML/meshes de l'objet."""
    vc_dir = os.path.join(DEPLOY_DIR, "virtual_camera")
    for mod in PLANNER_MODULES:
        src = open(os.path.join(vc_dir, mod)).read()
        for forbidden in FORBIDDEN_STRINGS:
            assert forbidden not in src, (
                f"{mod} référence '{forbidden}' (vérité terrain réservée à evaluation/)"
            )
        assert "evaluation" not in src, f"{mod} importe le module evaluation/"


def test_contrainte_k_evaluation_peut_lire_l_objet(tmp_path):
    from virtual_camera.evaluation import object_pose_from_xml

    scene = os.path.join(DEPLOY_DIR, "scene", "scenario_carton_mur.xml")
    pose = object_pose_from_xml(scene, "Carton0")
    assert pose["pos"] == [1.7, 0.0, 0.1575]
    with pytest.raises(KeyError):
        object_pose_from_xml(scene, "ObjetInexistant")
