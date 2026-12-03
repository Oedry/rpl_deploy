"""Tâche A.4 : le YAML de calibration doit rester fidèle à MuJoCo.

Compare les valeurs `simulation` de reconstruction/config/calibration.yaml aux
grandeurs calculées depuis le modèle MuJoCo et depuis ros2_sensors.py :
  - pose de head_camera dans torso_link (translation + fovy) ;
  - intrinsèques (formule de ros2_sensors._setup_camera_rendering) ;
  - znear/zfar par scène (m.vis.map * m.stat.extent).
Si ce test échoue, le XML ou ros2_sensors.py a changé : mettre calibration.yaml
à jour (il sert de référence pour le robot réel).
"""

import math
import os

import mujoco
import numpy as np
import yaml

from conftest import DEPLOY_DIR, REPO_ROOT

CALIB_PATH = os.path.join(REPO_ROOT, "reconstruction", "config", "calibration.yaml")
ROBOT_XML = os.path.join(DEPLOY_DIR, "scene", "g1_43dof_freebase_local.xml")
SCENES = {
    "rpl_terrain_43dof": os.path.join(DEPLOY_DIR, "scene", "rpl_terrain_43dof.xml"),
    "rico_scene_g1_43dof_static": os.path.join(
        DEPLOY_DIR, "scene", "rico_scene_g1_43dof_static.xml"
    ),
}


def load_calib():
    with open(CALIB_PATH) as f:
        return yaml.safe_load(f)


def test_camera_pose_matches_mujoco():
    calib = load_calib()["simulation"]["camera"]
    m = mujoco.MjModel.from_xml_path(ROBOT_XML)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "head_camera")
    assert cam_id >= 0
    torso_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    assert m.cam_bodyid[cam_id] == torso_id, "head_camera doit rester sur torso_link"

    pos = d.cam_xpos[cam_id] - d.xpos[torso_id]
    assert np.allclose(pos, calib["pos_in_parent_m"], atol=1e-6), pos
    assert float(m.cam_fovy[cam_id]) == calib["fovy_deg"]


def test_intrinsics_match_ros2_sensors_formula():
    """Même formule que ros2_sensors._setup_camera_rendering (fx = fy = (H/2)/tan(fovy/2))."""
    calib = load_calib()["simulation"]["camera"]
    fovy = calib["fovy_deg"]
    h, w = calib["height"], calib["width"]
    fy = (h / 2.0) / math.tan(math.radians(fovy) / 2.0)
    assert math.isclose(calib["fy"], fy, rel_tol=1e-3)
    assert math.isclose(calib["fx"], fy, rel_tol=1e-3)
    assert calib["cx"] == w / 2.0 and calib["cy"] == h / 2.0
    # Champ horizontal déduit (rapporté comme écart 3, non modifiable ici) :
    hfov = 2 * math.degrees(math.atan((w / 2.0) / fy))
    assert 72.0 < hfov < 74.0  # ~72.9 deg vs 87 deg (D435i profondeur réelle)


def test_depth_near_far_per_scene():
    calib = load_calib()["simulation"]["camera"]
    for name, xml in SCENES.items():
        m = mujoco.MjModel.from_xml_path(xml)
        ext = float(m.stat.extent)
        znear = float(m.vis.map.znear) * ext
        zfar = float(m.vis.map.zfar) * ext
        assert math.isclose(calib["depth_near_m"][name], znear, rel_tol=1e-3), name
        assert math.isclose(calib["depth_far_m"][name], zfar, rel_tol=1e-3), name


def test_lidar_params_match_ros2_sensors_defaults():
    calib = load_calib()["simulation"]["lidar"]
    assert calib["horizontal_samples"] == 180
    assert calib["vertical_samples"] == 48
    assert calib["vertical_fov_deg"] == [-7.0, 52.0]
    assert calib["max_range_m"] == 40.0
    assert calib["frame"] == "mid360_link"
