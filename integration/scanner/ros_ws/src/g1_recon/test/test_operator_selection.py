"""Operator selection: pure geometry helpers. Criteria fixed in advance."""
import numpy as np
import pytest

from g1_recon.operator_selection import (
    SelectionError,
    estimate_ground_plane,
    median_depth,
    pixel_to_map,
    reject_bare_floor_click,
    robust_click_depth,
    selection_cylinder_keep,
)

FX = FY = 616.0
CX = CY = 320.0
WIDTH, HEIGHT = 640, 480


def camera_tf_looking_at(position, target, up=(0.0, 0.0, 1.0)):
    """4x4 TF (parent map, child optical camera): maps camera points to map.

    Columns are the camera axes (X right, Y down, Z forward) in map.
    """
    position = np.asarray(position, dtype=np.float64)
    forward = np.asarray(target, dtype=np.float64) - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.asarray(up, dtype=np.float64))
    right /= np.linalg.norm(right)
    down = -np.cross(right, forward)
    matrix = np.eye(4)
    matrix[:3, 0] = right
    matrix[:3, 1] = down
    matrix[:3, 2] = forward
    matrix[:3, 3] = position
    return matrix


def project(point_map, map_to_camera):
    camera = (np.linalg.inv(map_to_camera) @ np.append(point_map, 1.0))[:3]
    u = FX * camera[0] / camera[2] + CX
    v = FY * camera[1] / camera[2] + CY
    return u, v, camera[2]


def lambda_pixel_depth(map_to_camera, plane_point):
    """Z-depth image of the plane through a map point, normal = view axis."""
    camera = (np.linalg.inv(map_to_camera) @ np.append(plane_point, 1.0))[:3]
    plane_z_cam = float(camera[2])
    depth = np.full((HEIGHT, WIDTH), np.nan, dtype=np.float32)
    for v in range(0, HEIGHT, 2):
        for u in range(0, WIDTH, 2):
            depth[v, u] = plane_z_cam
    return depth


# Camera 0.9 m in front of the object, 1.0 m high, looking at its center.
BOX_CENTER_MAP = np.array([1.06317, 0.0, 0.04])
CAMERA_TF = camera_tf_looking_at(
    BOX_CENTER_MAP + np.array([-0.9, 0.0, 0.96]),
    BOX_CENTER_MAP,
)


def test_static_click_error_xy_below_3cm():
    depth = lambda_pixel_depth(CAMERA_TF, BOX_CENTER_MAP)
    u, v, _ = project(BOX_CENTER_MAP, CAMERA_TF)
    depth_value = median_depth(depth, u, v)
    assert depth_value is not None
    point = pixel_to_map(u, v, depth_value, (FX, FY, CX, CY), CAMERA_TF)
    error = np.linalg.norm(point[:2] - BOX_CENTER_MAP[:2])
    assert error <= 0.03, (error, point)


def test_delayed_frame_click_while_base_moving():
    # The base walked 9 cm (0.3 m/s for 0.3 s): the CURRENT camera pose no
    # longer matches the pose recorded with the displayed image. Using the
    # displayed image's own depth and TF must land within 3 cm; using the
    # current (moved) TF must miss.
    depth = lambda_pixel_depth(CAMERA_TF, BOX_CENTER_MAP)
    u, v, _ = project(BOX_CENTER_MAP, CAMERA_TF)
    depth_value = median_depth(depth, u, v)
    moved_tf = camera_tf_looking_at(
        BOX_CENTER_MAP + np.array([-0.9 + 0.09, 0.0, 0.96]),
        BOX_CENTER_MAP,
    )
    wrong = pixel_to_map(u, v, depth_value, (FX, FY, CX, CY), moved_tf)
    assert np.linalg.norm(wrong[:2] - BOX_CENTER_MAP[:2]) > 0.03
    right = pixel_to_map(u, v, depth_value, (FX, FY, CX, CY), CAMERA_TF)
    error = np.linalg.norm(right[:2] - BOX_CENTER_MAP[:2])
    assert error <= 0.03, (error, right)


def test_median_depth_rejects_invalid_window():
    depth = np.full((48, 64), np.nan, dtype=np.float32)
    depth[20:28, 28:36] = 1.3
    depth[22, 30] = 0.0
    depth[24, 32] = np.inf
    value = median_depth(depth, 32, 24, window=7)
    assert value == pytest.approx(1.3)
    # Fully invalid window: no value, the caller must reject the click.
    assert median_depth(depth, 2, 2, window=7) is None


def test_click_without_depth_is_a_clean_error():
    depth = np.full((HEIGHT, WIDTH), np.nan, dtype=np.float32)
    assert median_depth(depth, 320, 240) is None
    with pytest.raises(SelectionError):
        pixel_to_map(320, 240, None, (FX, FY, CX, CY), CAMERA_TF)


def test_ground_plane_ransac_horizontal():
    rng = np.random.RandomState(3)
    ground = rng.uniform(-1.0, 1.0, (2000, 3))
    ground[:, 2] = 0.02 * rng.uniform(-1.0, 1.0, 2000)
    plane = estimate_ground_plane(ground)
    assert plane is not None
    normal, d = plane
    assert normal[2] > 0.9
    assert d == pytest.approx(0.0, abs=0.02)


def test_selection_cylinder_keep():
    points = np.array([
        [0.0, 0.0, 0.5],    # inside, below the 0.6 m top
        [0.3, 0.0, 0.2],    # outside the radius
        [0.0, 0.0, 1.9],    # above ground (1.0) + 0.6 m
    ])
    keep = selection_cylinder_keep(
        points, (0.0, 0.0), 0.2, ground_z=1.0,
        min_height_above_ground_m=0.6)
    assert keep.tolist() == [True, False, False]


# ---- EXPORT-FIX P1: ambiguous / bare-floor clicks ------------------------

def test_robust_click_depth_returns_median_on_flat_patch():
    depth = np.full((48, 64), 0.70, dtype=np.float32)
    value = robust_click_depth(depth, 32, 24)
    assert value == pytest.approx(0.70, abs=1e-6)


def test_robust_click_depth_rejects_silhouette_mix():
    depth = np.full((48, 64), 1.50, dtype=np.float32)
    depth[20:28, 28:36] = 0.70  # objet devant un fond a 1.5 m
    with pytest.raises(SelectionError, match="ambigu"):
        robust_click_depth(depth, 27, 19)  # fenetre a cheval objet/fond


def test_robust_click_depth_still_rejects_no_surface():
    depth = np.zeros((48, 64), dtype=np.float32)
    assert robust_click_depth(depth, 32, 24) is None


def test_bare_floor_click_is_refused():
    # cas mesure 2026-11-27: clic projete sur le sol (z = 2e-07 m)
    with pytest.raises(SelectionError, match="sol nu"):
        reject_bare_floor_click([0.7918, -0.0342, 2.1e-07])


def test_object_click_is_accepted():
    reject_bare_floor_click([0.0, 0.0, 0.04])  # dessus de l'objet: ok
    reject_bare_floor_click([0.0, 0.0, 0.5])   # caisse: ok
