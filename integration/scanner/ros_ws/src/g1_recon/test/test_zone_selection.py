"""Mission 9, step 2: zone rectangle projection tests (pure, synthetic)."""

import numpy as np
import pytest

from g1_recon.zone_selection import (
    ZoneSelectionError,
    estimate_zone_ground_plane,
    ground_points_from_depth,
    point_of_interest_map,
    project_rectangle_to_map,
    ray_plane_intersection,
)

WIDTH, HEIGHT = 640, 480
FOVY_DEG = 60.0


def _camera_setup(height_m=1.0, pitch_deg=45.0):
    """map_to_camera for an optical camera looking +X, pitched down."""
    c, s = np.cos(np.radians(pitch_deg)), np.sin(np.radians(pitch_deg))
    x_axis = np.array([0.0, -1.0, 0.0])          # image right
    y_axis = np.array([-c, 0.0, -s])             # image down
    z_axis = np.array([c, 0.0, -s])              # optical forward
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack([x_axis, y_axis, z_axis])
    matrix[:3, 3] = [0.0, 0.0, height_m]
    f = (HEIGHT / 2.0) / np.tan(np.radians(FOVY_DEG) / 2.0)
    intrinsics = (f, f, WIDTH / 2.0, HEIGHT / 2.0)
    return matrix, intrinsics


def _synthetic_depth(intrinsics, map_to_camera, noise_sigma_m=0.0, seed=0):
    """Analytic depth of the ground plane z=0 for every pixel."""
    rng = np.random.default_rng(seed)
    vs, us = np.mgrid[0:HEIGHT, 0:WIDTH]
    fx, fy, cx, cy = intrinsics
    dirs = np.stack([(us - cx) / fx, (vs - cy) / fy, np.ones_like(us, float)],
                    axis=-1)
    dirs_map = dirs @ map_to_camera[:3, :3].T
    origin = map_to_camera[:3, 3]
    t = -origin[2] / dirs_map[..., 2]
    depth = np.where(dirs_map[..., 2] < -1e-6, t, np.nan)
    if noise_sigma_m > 0.0:
        depth = depth + rng.normal(0.0, noise_sigma_m, size=depth.shape)
    return depth


def _ground_corner_map(px, py, intrinsics, map_to_camera):
    """Analytic ground hit for a pixel (plane z=0), independent of the module."""
    fx, fy, cx, cy = intrinsics
    direction = np.array([(px - cx) / fx, (py - cy) / fy, 1.0])
    direction_map = map_to_camera[:3, :3] @ direction
    t = -map_to_camera[2, 3] / direction_map[2]
    return map_to_camera[:3, 3] + t * direction_map


def test_zone_projection_corners_within_3cm():
    map_to_camera, intrinsics = _camera_setup()
    depth = _synthetic_depth(intrinsics, map_to_camera, noise_sigma_m=0.005,
                             seed=3)
    plane = estimate_zone_ground_plane(depth, intrinsics, map_to_camera)
    rect = (140.0, 110.0, 500.0, 370.0)
    result = project_rectangle_to_map(rect, depth, intrinsics, map_to_camera,
                                      plane=plane)
    gt_corners = np.array([
        _ground_corner_map(px, py, intrinsics, map_to_camera)
        for px, py in [(140.0, 110.0), (500.0, 110.0),
                       (500.0, 370.0), (140.0, 370.0)]
    ])
    error = np.linalg.norm(result["polygon"] - gt_corners, axis=1)
    assert error.max() <= 0.03, f"corner error {error} m exceeds 3 cm"
    assert result["polygon"].shape == (4, 3)


def test_zone_projection_rejects_too_small_zone():
    map_to_camera, intrinsics = _camera_setup()
    depth = _synthetic_depth(intrinsics, map_to_camera)
    with pytest.raises(ZoneSelectionError):
        project_rectangle_to_map((310.0, 235.0, 330.0, 245.0), depth,
                                 intrinsics, map_to_camera)


def test_zone_projection_rejects_too_large_zone():
    map_to_camera, intrinsics = _camera_setup(height_m=3.0, pitch_deg=70.0)
    depth = _synthetic_depth(intrinsics, map_to_camera)
    try:
        project_rectangle_to_map((0.0, 0.0, float(WIDTH - 1), float(HEIGHT - 1)),
                                 depth, intrinsics, map_to_camera)
    except ZoneSelectionError:
        pass  # a miss is also a rejection; size check covered below
    # Directly force the size bound with a huge rectangle on the true plane.
    with pytest.raises(ZoneSelectionError):
        project_rectangle_to_map(
            (0.0, 0.0, float(WIDTH - 1), float(HEIGHT - 1)), depth,
            intrinsics, map_to_camera,
            plane=(np.array([0.0, 0.0, 1.0]), 0.0))


def test_point_of_interest_on_ground():
    map_to_camera, intrinsics = _camera_setup()
    depth = _synthetic_depth(intrinsics, map_to_camera)
    plane = (np.array([0.0, 0.0, 1.0]), 0.0)
    point, source = point_of_interest_map(320.0, 240.0, depth, intrinsics,
                                          map_to_camera, plane=plane)
    gt = _ground_corner_map(320.0, 240.0, intrinsics, map_to_camera)
    assert source == "ground_plane"
    assert np.linalg.norm(point - gt) <= 0.001


def test_ray_plane_rejects_upward_ray():
    plane = (np.array([0.0, 0.0, 1.0]), 0.0)
    assert ray_plane_intersection(np.array([0.0, 0.0, 1.0]),
                                  np.array([0.0, 0.0, 1.0]), plane) is None


def test_ground_points_match_plane():
    map_to_camera, intrinsics = _camera_setup()
    depth = _synthetic_depth(intrinsics, map_to_camera)
    points = ground_points_from_depth(depth, intrinsics, map_to_camera,
                                      stride=8)
    assert len(points) >= 50
    assert np.abs(points[:, 2]).max() <= 1e-9


def _operator_camera():
    """Camera as mounted: height 1.26687 m, pitch 0.830776724 rad, vfov 43."""
    import math

    fovy = math.radians(43.0)
    f = (HEIGHT / 2.0) / math.tan(fovy / 2.0)
    c, s = np.cos(0.830776724), np.sin(0.830776724)
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack(
        [[0.0, -1.0, 0.0], [-c, 0.0, -s], [c, 0.0, -s]])
    matrix[:3, 3] = [0.0, 0.0, 1.26687]
    return matrix, (f, f, WIDTH / 2.0, HEIGHT / 2.0)


def test_operator_screen_square_ground_trapezoid():
    """UI-FIX reproduction of the reported 1.42 x 0.73 m refusal.

    At the operator camera pitch (0.83 rad) the ground is foreshortened:
    a screen rectangle gives a ground TRAPEZOID whose near side can be far
    below the drawn width. The rectangle (220, 80)-(420, 440) reproduces
    the reported case: axis-aligned extents ~1.40 x 0.76 m, near side
    ~0.42 m. The refusal is legitimate (side < 1.0 m) but the message must
    say which side and what to do.
    """
    map_to_camera, intrinsics = _operator_camera()
    depth = np.full((HEIGHT, WIDTH), 10.0)
    plane = (np.array([0.0, 0.0, 1.0]), 0.0)
    rect = (220.0, 80.0, 420.0, 440.0)
    corners = []
    for px, py in [(rect[0], rect[1]), (rect[2], rect[1]),
                   (rect[2], rect[3]), (rect[0], rect[3])]:
        direction = np.array([(px - intrinsics[2]) / intrinsics[0],
                              (py - intrinsics[3]) / intrinsics[1], 1.0])
        direction_map = map_to_camera[:3, :3] @ direction
        t = -map_to_camera[2, 3] / direction_map[2]
        corners.append(map_to_camera[:3, 3] + t * direction_map)
    corners = np.asarray(corners)
    extents = corners.max(axis=0)[:2] - corners.min(axis=0)[:2]
    assert abs(extents[0] - 1.40) <= 0.05, f"width {extents[0]:.2f} m"
    assert abs(extents[1] - 0.76) <= 0.05, f"depth {extents[1]:.2f} m"
    with pytest.raises(ZoneSelectionError) as excinfo:
        project_rectangle_to_map(rect, depth, intrinsics, map_to_camera,
                                 plane=plane)
    message = str(excinfo.value)
    assert "minimum" in message and "draw a larger rectangle" in message
    # The measured side is the min-area oriented rectangle side of the
    # trapezoid (~0.76 m here, between the 0.42 m near edge and the
    # 1.41 m far edge), not the axis-aligned extent alone.
    assert "side 0." in message


def test_oriented_rect_sides_yawed_square():
    """A 1x1 m square yawed 30 degrees: AABB under-measures, oriented not."""
    from g1_recon.zone_selection import oriented_rect_sides

    angle = np.radians(30.0)
    rotation = np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]])
    local = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    polygon = local @ rotation.T
    sides = oriented_rect_sides(polygon)
    assert sides[0] == pytest.approx(1.0, abs=0.01)
    assert sides[1] == pytest.approx(1.0, abs=0.01)


def test_zone_message_names_action():
    """The error must tell the operator what to do (UI-FIX 2c)."""
    map_to_camera, intrinsics = _operator_camera()
    depth = np.full((HEIGHT, WIDTH), 10.0)
    plane = (np.array([0.0, 0.0, 1.0]), 0.0)
    with pytest.raises(ZoneSelectionError) as excinfo:
        project_rectangle_to_map((240, 300, 340, 400), depth, intrinsics,
                                 map_to_camera, plane=plane)
    assert "larger rectangle" in str(excinfo.value)
