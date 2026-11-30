"""V5.3 : profondeur raycast — contournement du depth EGL figé.

Sur le poste opérateur (driver amdgpu), le z-buffer relu après
mjr_render reste à la première pose rendue : toutes les frames d'un bag
publient alors une profondeur obsolète (défaut V5.2/V5.3 : reconstruction
contexte-only, socle incomplet). Ces tests valident le chemin de secours
mj_multiRay et l'auto-détection du mode.
"""
import os
import tempfile
from pathlib import Path  # noqa: E402

os.environ["ROS_DOMAIN_ID"] = "88"
os.environ.setdefault("MUJOCO_GL", "egl")  # mujoco lit MUJOCO_GL à l'import

import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("mujoco")

import rclpy  # noqa: E402
from rclpy.signals import SignalHandlerOptions  # noqa: E402

import mujoco  # noqa: E402

from g1_recon.pipeline_backend import PipelineBackend  # noqa: E402


class _FakeDepthRenderer:
    """Renderer de substitution : depth figé ou vivant."""

    def __init__(self, frozen):
        self.frozen = frozen
        self.frame = np.full((4, 4), 1.5, dtype=np.float32)

    def update_scene(self, *args, **kwargs):
        if not self.frozen:
            self.frame = self.frame + 0.1  # une pose → une image différente

    def render(self):
        return self.frame.copy()

    def close(self):
        pass


def _make_backend(env=None, scene=None):
    """Backend réel ; env appliqué AVANT la construction (la sélection du
    mode et la sonde auto ont lieu dans _load_scene)."""
    rclpy.try_shutdown()
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    saved = {}
    for key, value in (env or {}).items():
        saved[key] = os.environ.get(key)
        os.environ[key] = value
    if scene is not None:
        saved["G1_SCENE_SELECTION"] = os.environ.get("G1_SCENE_SELECTION")
        os.environ["G1_SCENE_SELECTION"] = str(
            Path(tempfile.mkdtemp()) / "scene_selection.json")
        from g1_recon import scene_registry
        scene_registry.save_scene_selection(scene)
    try:
        node = PipelineBackend()
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return node


def _close_backend(node):
    node.color_renderer.close()
    node.depth_renderer.close()
    try:
        node.destroy_node()
    except Exception:
        pass
    rclpy.try_shutdown()


@pytest.fixture()
def backend():
    node = _make_backend(scene="f9_realiste_socle")
    yield node
    _close_backend(node)


def _raycast(backend):
    return backend._render_depth_raycast().copy()


def test_ray_fan_filter_matches_render_option(backend):
    """Le raycast ne voit que les geoms du rendu (groupe 0) ; le robot
    est en groupe 2 dans le modèle chargé par le backend."""
    assert backend._ray_geomgroup[0] == 1
    assert backend._ray_geomgroup[1:].sum() == 0
    for geom_id in range(backend.model.ngeom):
        if int(backend.model.geom_bodyid[geom_id]) != 0:
            assert int(backend.model.geom_group[geom_id]) == 2
    floor_id = mujoco.mj_name2id(
        backend.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    assert int(backend.model.geom_group[floor_id]) == 0


def test_raycast_reacts_to_robot_motion(backend):
    """Le défaut V5.2 : depth identique alors que le robot parcourt la
    zone. Le raycast doit suivre le déplacement de la caméra."""
    backend._publish_frame()  # pose A : mj_forward à jour
    depth_a = _raycast(backend)
    x, y, z, yaw = backend.base_pose
    backend.base_pose = (x + 0.4, y, z, yaw)
    backend._publish_frame()  # pose B
    depth_b = _raycast(backend)
    assert float(np.abs(depth_a - depth_b).max()) > 0.01


def test_raycast_reacts_to_object_motion(backend):
    """Un objet déplacé (sans toucher le robot) doit changer la depth.
    L'objet de scène (socle v4_pedestal en f9) est placé sur l'axe
    optique pour être sûrement visible du raycast ET du rendu GL."""
    backend._publish_frame()
    scene_obj = None
    for name in ("v4_pedestal", "pipeline_test_box", "v4_cible"):
        gid = mujoco.mj_name2id(
            backend.model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid >= 0 and int(backend.model.geom_group[gid]) == 0 \
                and int(backend.model.geom_type[gid]) != \
                mujoco.mjtGeom.mjGEOM_PLANE:
            scene_obj = gid
            break
    assert scene_obj is not None, "aucun objet de scène visible"
    saved_pos = backend.model.geom_pos[scene_obj].copy()
    cam_pos = backend.data.cam_xpos[backend.camera_id]
    cam_rot = backend.data.cam_xmat[backend.camera_id].reshape(3, 3)
    forward = cam_rot @ np.array([0.0, 0.0, -1.0])  # axe de visée MuJoCo
    try:
        backend.model.geom_pos[scene_obj] = cam_pos + 1.0 * forward
        mujoco.mj_forward(backend.model, backend.data)
        depth_b = _raycast(backend)
        backend.model.geom_pos[scene_obj] = cam_pos + 1.3 * forward
        mujoco.mj_forward(backend.model, backend.data)
        depth_c = _raycast(backend)
    finally:
        backend.model.geom_pos[scene_obj] = saved_pos
        mujoco.mj_forward(backend.model, backend.data)
    assert float(np.abs(depth_b - depth_c).max()) > 0.05


def test_auto_mode_detects_frozen_depth(backend, monkeypatch):
    """En mode auto : depth GL figé → bascule explicite en raycast ;
    depth vivant → GL. Le défaut sans env est raycast (gel EGL tardif
    indétectable par une sonde de démarrage)."""
    monkeypatch.setenv("G1_DEPTH_RAYCAST", "auto")
    backend.depth_renderer = _FakeDepthRenderer(frozen=True)
    assert backend._select_depth_mode() == "raycast"
    backend.depth_renderer = _FakeDepthRenderer(frozen=False)
    assert backend._select_depth_mode() == "gl"
    # défaut sans variable d'env : raycast (jamais de depth figé silencieux)
    monkeypatch.delenv("G1_DEPTH_RAYCAST", raising=False)
    assert backend._select_depth_mode() == "raycast"


def test_env_forces_mode(backend, monkeypatch):
    backend.depth_renderer = _FakeDepthRenderer(frozen=False)
    monkeypatch.setenv("G1_DEPTH_RAYCAST", "1")
    assert backend._select_depth_mode() == "raycast"
    monkeypatch.setenv("G1_DEPTH_RAYCAST", "0")
    assert backend._select_depth_mode() == "gl"


def test_raycast_equals_gl_first_render():
    """À pose figée, le raycast reproduit la profondeur GL métrique.

    Le backend est créé avec le mode GL forcé AVANT toute construction :
    le premier rendu GL du processus est le seul fiable sur ce driver.
    La vérité du test est la reprojection du sol (z_map = 0), pas le
    premier rendu lui-même.
    """
    node = _make_backend({"G1_DEPTH_RAYCAST": "0"},
                         scene="f9_realiste_socle")
    try:
        node._publish_frame()
        depth_gl = node.depth_renderer.render().copy()
        depth_rc = _raycast(node)
        mask = (depth_gl > node.near_plane) & \
            (depth_gl < node.far_plane) & (depth_rc > 0)
        assert int(mask.sum()) > 1000
        diff = np.abs(depth_rc[mask] - depth_gl[mask])
        assert float(np.median(diff)) < 1e-3
        assert float(np.percentile(diff, 99)) < 5e-3

        # vérité géométrique : le sol de la scène est à z = 0
        height, width = node.height, node.width
        u, v = np.meshgrid(
            np.arange(width, dtype=float), np.arange(height, dtype=float))
        d = depth_gl
        ok = (d > node.near_plane) & (d < node.far_plane)
        x = (u - node.cx) / node.fx * d
        y = (v - node.cy) / node.fy * d
        p_opt = np.stack([x, y, d], axis=-1)[ok]
        cam_pos = node.data.cam_xpos[node.camera_id]
        rot_mjc = node.data.cam_xmat[node.camera_id].reshape(3, 3)
        rot_ros = rot_mjc @ np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
        p_map = p_opt @ rot_ros.T + cam_pos
        # la scène par défaut : sol + cible ; la grande majorité des
        # pixels valides voient le sol → z_map médian ≈ 0
        assert abs(float(np.median(p_map[:, 2]))) < 1e-3
    finally:
        _close_backend(node)
