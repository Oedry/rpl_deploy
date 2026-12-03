"""Session complète hors ligne avec capteur factice (pas de GL requis) :
pipeline validation -> perturbation -> rafale -> keyframe, et refus motivés."""

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, ".")
from conftest import DEPLOY_DIR  # noqa: E402
from virtual_camera.session import VirtualCameraSession  # noqa: E402

SCENE = os.path.join(DEPLOY_DIR, "scene", "scenario_carton_mur.xml")
H, W = 48, 64


class FakeSensor:
    """Capteur factice : intrinsèques + rendu déterministe, points LiDAR simples."""

    cam_width, cam_height = W, H
    cam_fx = cam_fy = 433.0
    cam_cx, cam_cy = W / 2.0, H / 2.0

    def render_rgbd(self):
        rng = np.random.default_rng(7)
        rgb = (rng.random((H, W, 3)) * 255).astype(np.uint8)
        depth_mm = np.full((H, W), 1500, dtype=np.uint16)
        return rgb, depth_mm

    def lidar_points(self):
        # mur simulé à 2 m devant le spawn (repère capteur ≈ monde)
        ys = np.linspace(-2, 2, 400)
        pts = np.zeros((400, 3))
        pts[:, 0] = 2.0
        pts[:, 1] = ys
        pts[:, 2] = 0.5
        return pts.astype(np.float32)


@pytest.fixture()
def session(tmp_path):
    s = VirtualCameraSession(
        SCENE, seed=0, burst=3, settle_s=0.5,
        render_fn=FakeSensor().render_rgbd, sensor=FakeSensor(),
        noise={"k_noise_per_m": 0.005},
    )
    return s


def test_capture_acceptee_ecrit_keyframe(session, tmp_path):
    out = str(tmp_path / "kf")
    res = session.capture_pose(0.5, 0.0, 0.0, out_dir=out)
    assert res["ok"], res
    assert "keyframe_dir" in res
    meta = json.load(open(os.path.join(res["keyframe_dir"], "meta.json")))
    # la pose publiée est la pose RÉELLE (perturbée), pas la pose planifiée :
    planned = res["planned"]
    actual = res["actual_pose"]
    assert (actual["x"], actual["y"], actual["yaw"]) != (planned["x"], planned["y"], planned["yaw"])
    assert abs(actual["x"] - planned["x"]) <= 0.10 + 1e-9
    assert meta["camera_pose"]["frame_id"] == "odom"


def test_refus_pose_dans_le_mur(session):
    res = session.capture_pose(2.0, 0.0, 0.0)
    assert not res["ok"]
    assert res["check"]["stage"] in ("collision", "reachability")


def test_refus_pose_derriere_le_mur(session):
    res = session.capture_pose(3.0, 0.0, 0.0)
    assert not res["ok"]
    assert res["check"]["stage"] == "reachability"
    assert "trajectoire bloquée" in res["check"]["reason"] or "arrivée" in res["check"]["reason"]


def test_burst_et_nettete(session):
    res = session.capture_pose(0.5, 0.0, 0.0)
    assert len(res["sharpness"]) == 3
    assert res["best_sharpness"] == max(res["sharpness"])


def test_stamp_sim_integre_le_delai_stabilisation(session):
    res = session.capture_pose(0.5, 0.0, 0.0)
    assert res["stamp_sim"] == pytest.approx(float(session.robot.d.time) + 0.5)


def test_ralenti_occupancy_uniquement_lidar(session):
    """La carte d'occupation vient du LiDAR factice (mur à 2 m), pas du XML :
    la cellule devant le mur est libre, derrière/à l'arrivée du mur non."""
    assert session.grid.is_free(1.0, 0.0)
    assert not session.grid.is_free(2.0, 0.0)
