"""V4.3 : tests de la cartographie capteurs (perception.py, pur hors ROS).

Scénarios : reprojection RGB-D exacte et diagnostiquée, ancrage caméra dans
map, bandes XY/hauteur, cellules inconnues préservées, extraction d'obstacles,
mise à jour au déplacement du robot, borne mémoire et gate de sécurité.
"""
import math
import struct

import numpy as np
import pytest

from g1_recon.perception import (
    CODE_FREE, CODE_OCCUPIED, CODE_UNKNOWN, GRID_RES_M, LaserScanSource,
    OccupancyGrid, PerceptionEngine, click_point_from_depth,
    clicked_zone_polygon, decode_depth_image, depth_value_statistics,
    heading_endpoint_xy, reproject_depth, reproject_lidar_points,
)
from g1_recon.operator_selection import SelectionError

FX = FY = 616.0
CX = CY = 320.0
W, H = 640, 480
CAM_H = 1.5  # hauteur caméra au-dessus du sol


def _nadir_tf(x=0.0, y=0.0, yaw=0.0, height=CAM_H):
    """map->caméra optique, caméra nadir (Z vers le bas) à (x, y, height).

    Identique à la convention du simulateur (rotation pi autour X puis
    yaw autour de Z map).
    """
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    rot_z = np.array([[cos_y, -sin_y, 0.0], [sin_y, cos_y, 0.0],
                      [0.0, 0.0, 1.0]])
    rot_x_pi = np.diag([1.0, -1.0, -1.0])
    m = np.eye(4)
    m[:3, :3] = rot_z @ rot_x_pi
    m[:3, 3] = [x, y, height]
    return m


def _depth_plane(d=CAM_H):
    return np.full((H, W), d, dtype=np.float32)


def test_clicked_zone_polygon_is_centered_and_uses_configured_side():
    polygon = clicked_zone_polygon((3.2, -1.7), 1.5)
    assert polygon == [
        [2.45, -2.45], [3.95, -2.45],
        [3.95, -0.95], [2.45, -0.95],
    ]


@pytest.mark.parametrize("depth_m", [0.149, 8.001])
def test_camera_click_rejects_depth_outside_configured_range(depth_m):
    depth = np.full((15, 15), depth_m, dtype=np.float32)
    with pytest.raises(SelectionError, match="outside valid range"):
        click_point_from_depth(
            depth, 7, 7, (2.0, 2.0, 7.0, 7.0), np.eye(4),
            window=7, z_min_m=0.15, z_max_m=8.0)


def test_camera_click_depth_is_axial_metres_and_reprojects_with_intrinsics():
    depth = np.full((15, 15), 1.25, dtype=np.float32)
    point, depth_m = click_point_from_depth(
        depth, 8, 7, (2.0, 4.0, 7.0, 7.0), np.eye(4),
        window=7, z_min_m=0.15, z_max_m=8.0)
    assert depth_m == pytest.approx(1.25)
    assert point == pytest.approx([0.625, 0.0, 1.25])


def test_camera_click_rejects_missing_valid_depth():
    depth = np.zeros((15, 15), dtype=np.float32)
    with pytest.raises(SelectionError, match="no valid depth"):
        click_point_from_depth(
            depth, 7, 7, (2.0, 2.0, 7.0, 7.0), np.eye(4),
            window=7, z_min_m=0.15, z_max_m=8.0)


def _depth_with_box(distance_m=1.5, half_frac=0.1, box_top=0.9):
    """Sol plat + une boîte carrée face caméra (haut de boîte box_top)."""
    depth = _depth_plane()
    v0, v1 = int(H / 2 - H * half_frac), int(H / 2 + H * half_frac)
    u0, u1 = int(W / 2 - W * half_frac), int(W / 2 + W * half_frac)
    depth[v0:v1, u0:u1] = distance_m - box_top  # face supérieure (nadir)
    return depth


# ---------------------------------------------------------------------------
# Reprojection


def test_reproject_flat_floor_matches_camera_height():
    tf = _nadir_tf()
    pts, _ = reproject_depth(_depth_plane(), (FX, FY, CX, CY), tf, stride=8)
    # caméra nadir à 1,5 m : tous les points atterrissent au sol z=0
    assert pts.shape[1] == 3 and len(pts) > 100
    assert np.allclose(pts[:, 2], 0.0, atol=1e-6)


def test_reproject_box_top_at_expected_height():
    tf = _nadir_tf()
    depth = _depth_with_box(distance_m=1.5, box_top=0.9)
    pts, _ = reproject_depth(depth, (FX, FY, CX, CY), tf, stride=4)
    z_high = pts[pts[:, 2] > 0.5]
    assert len(z_high) > 20
    assert np.allclose(z_high[:, 2], 0.9, atol=0.02)


def test_reproject_rejects_nan_and_out_of_range():
    depth = _depth_plane()
    depth[100:110, 100:110] = np.nan
    depth[200:210, 200:210] = 0.01   # < z_min
    depth[300:310, 300:310] = 50.0   # > z_max
    tf = _nadir_tf()
    diagnostics = {}
    pts, _ = reproject_depth(
        depth, (FX, FY, CX, CY), tf, stride=2, diagnostics=diagnostics)
    assert np.isfinite(pts).all()
    assert (pts[:, 2] <= 8.0).all()
    assert diagnostics["depth_filter_z_min_m"] == 0.15
    assert diagnostics["depth_filter_z_max_m"] == 8.0
    assert diagnostics["depth_raw_stats"]["nan_count"] == 100
    assert diagnostics["depth_raw_stats"]["positive_finite_count"] \
        == depth.size - 100
    assert diagnostics["depth_pixels_positive_below_min"] == 100
    assert diagnostics["depth_pixels_in_range"] == depth.size - 300
    assert diagnostics["depth_pixels_above_max"] == 100


@pytest.mark.parametrize(
    ("byte_order", "bigendian"),
    [("<", False), (">", True)],
)
def test_decode_depth_32fc1_honors_endianness_and_row_step(byte_order, bigendian):
    row0 = struct.pack(f"{byte_order}ff", 1.25, 2.5) + b"\x00" * 4
    row1 = struct.pack(f"{byte_order}ff", 3.75, 4.0) + b"\x00" * 4
    decoded = decode_depth_image(
        row0 + row1, height=2, width=2, step=12,
        encoding="32FC1", is_bigendian=bigendian)
    assert decoded.dtype == np.dtype(np.float32)
    assert decoded.tolist() == [[1.25, 2.5], [3.75, 4.0]]


def test_depth_decoder_rejects_wrong_encoding_and_malformed_rows():
    with pytest.raises(ValueError, match="unsupported depth image encoding"):
        decode_depth_image(b"\x00" * 8, 1, 2, 8, "16UC1", False)
    with pytest.raises(ValueError, match="smaller than row size"):
        decode_depth_image(b"\x00" * 4, 1, 2, 4, "32FC1", False)
    with pytest.raises(ValueError, match="expected 8"):
        decode_depth_image(b"\x00" * 4, 1, 2, 8, "32FC1", False)


def test_raw_depth_statistics_include_nonfinite_and_positive_ranges():
    depth = np.asarray(
        [[0.0, np.nan, np.inf, -np.inf, -1.0, 0.2, 1.0, 4.0, 8.0]],
        dtype=np.float32)
    stats = depth_value_statistics(depth)
    assert stats["pixel_count"] == 9
    assert stats["zero_count"] == 1
    assert stats["nan_count"] == 1
    assert stats["inf_count"] == 2
    assert stats["positive_finite_count"] == 4
    assert stats["negative_finite_count"] == 1
    assert stats["finite"]["min"] == -1.0
    assert stats["finite"]["max"] == 8.0
    assert stats["finite"]["percentiles"]["p50"] == 0.6
    assert stats["positive_finite"]["percentiles"]["p50"] == 2.5


def test_depth_filter_uses_optical_axis_z_not_euclidean_ray_length():
    depth = np.asarray([[np.nan, 2.0]], dtype=np.float32)
    points, _ = reproject_depth(
        depth, (1.0, 1.0, 0.0, 0.0), np.eye(4),
        stride=1, z_min=0.15, z_max=2.5)
    assert points.tolist() == [[2.0, 0.0, 2.0]]
    assert np.linalg.norm(points[0]) > 2.5


def test_reprojection_diagnostics_count_valid_depth_and_map_points():
    depth = np.asarray([[0.0, np.nan, 0.2, 9.0]], dtype=np.float32)
    diagnostics = {}
    pts, _ = reproject_depth(
        depth, (1.0, 1.0, 2.0, 0.0), np.eye(4), stride=1,
        diagnostics=diagnostics)
    assert len(pts) == 1
    assert diagnostics["depth_shape_hw"] == [1, 4]
    assert diagnostics["depth_pixels_finite_positive"] == 2
    assert diagnostics["depth_pixels_in_range"] == 1
    assert diagnostics["depth_sampled_valid_pixels"] == 1
    assert diagnostics["points_camera"] == 1
    assert diagnostics["points_after_tf"] == 1
    assert diagnostics["points_map_xyz_min"] == [0.0, 0.0, 0.2]


# ---------------------------------------------------------------------------
# Grille d'occupation


def test_grid_diagnostics_separate_xy_and_height_rejections():
    grid = OccupancyGrid(
        extent_m=2.0, res_m=0.5, origin_xy=(-1.0, -1.0),
        z_floor_m=0.1, z_obstacle_max_m=1.2)
    stats = grid.integrate(np.asarray([
        [0.0, 0.0, 0.05],
        [0.5, 0.0, 0.6],
        [10.0, 0.0, 0.6],
        [0.0, 0.0, 1.3],
    ]), (0.0, 0.0), stamp_s=100.0)
    assert stats["points_finite"] == 4
    assert stats["points_xy_in_bounds"] == 3
    assert stats["points_xy_out_of_bounds"] == 1
    assert stats["points_below_floor"] == 1
    assert stats["points_obstacle_band"] == 2
    assert stats["points_above_obstacle_max"] == 1
    assert stats["points_below_floor_in_bounds"] == 1
    assert stats["points_obstacle_band_in_bounds"] == 1
    assert stats["points_above_obstacle_max_in_bounds"] == 1
    assert stats["free"] == 1
    assert stats["occupied"] == 1
    assert not grid.inside(-1.01, 0.0)


def test_camera_start_grid_uses_measured_world_tf_and_classifies_cells():
    camera_x, camera_y = 32.6153, 1.0941
    grid = OccupancyGrid(origin_mode="camera_start")
    engine = PerceptionEngine(grid=grid)
    tf = _nadir_tf(x=camera_x, y=camera_y)

    for stamp in (100.0, 101.0, 102.0):
        result = engine.ingest_rgbd(
            _depth_plane(), (FX, FY, CX, CY), tf,
            (camera_x, camera_y, 0.0), stamp_s=stamp, force=True)

    assert result["ingested"]
    assert grid.origin == pytest.approx((24.6, -6.95))
    assert grid.origin_anchor_xy == pytest.approx((camera_x, camera_y))
    assert grid.inside(camera_x, camera_y)
    assert result["points_xy_in_bounds"] > 0
    assert result["points_below_floor_in_bounds"] > 0
    assert (grid.classify() == CODE_FREE).sum() > 0
    assert engine.last_diagnostics["camera_tf_xyz_map"] == [
        camera_x, camera_y, CAM_H]
    assert engine.last_diagnostics["points_after_tf"] == result["points"]
    assert engine.status(102.0)["diagnostics"]["cells_after_frame"]["known"] > 0


def test_empty_depth_is_reported_without_marking_cells_free():
    engine = PerceptionEngine()
    result = engine.ingest_rgbd(
        np.zeros((4, 4), dtype=np.float32), (1.0, 1.0, 2.0, 2.0),
        np.eye(4), (0.0, 0.0, 0.0), stamp_s=100.0, force=True)
    status = engine.status(100.0)
    assert result["ingested"]
    assert status["diagnostics"]["depth_pixels_finite_positive"] == 0
    assert status["diagnostics"]["points_after_tf"] == 0
    assert status["diagnostics"]["cells_after_frame"]["known"] == 0
    assert status["map"]["cells_known"] == 0


def test_perception_engine_applies_configured_depth_bounds():
    engine = PerceptionEngine(depth_min_m=2.0, depth_max_m=3.0)
    result = engine.ingest_rgbd(
        np.full((4, 4), 1.5, dtype=np.float32),
        (1.0, 1.0, 2.0, 2.0), np.eye(4), (0.0, 0.0, 0.0),
        stamp_s=100.0, force=True)
    diagnostics = engine.status(100.0)["diagnostics"]
    assert result["ingested"]
    assert diagnostics["depth_filter_z_min_m"] == 2.0
    assert diagnostics["depth_filter_z_max_m"] == 3.0
    assert diagnostics["depth_pixels_in_range"] == 0
    assert diagnostics["points_camera"] == 0


def test_floor_marks_free_and_box_marks_occupied():
    grid = OccupancyGrid()
    tf = _nadir_tf(x=0.0, y=0.0)
    pts, _ = reproject_depth(_depth_with_box(distance_m=1.5),
                             (FX, FY, CX, CY), tf, stride=4)
    grid.integrate(pts, (0.0, 0.0), stamp_s=100.0)
    codes = grid.classify()
    # caméra nadir : le dessus de la boîte se projette DIRECTEMENT sous la
    # caméra (empreinte ~0,12 m autour de l'origine) ; le sol autour est
    # observé (disque de rayon ~0,78 m) et marqué libre.
    assert (codes == CODE_OCCUPIED).sum() >= 4
    occ_cells = np.argwhere(codes == CODE_OCCUPIED)
    centers = np.array([grid.cell_center(r, c) for r, c in occ_cells])
    dists = np.hypot(centers[:, 0], centers[:, 1])
    assert (dists < 0.25).all()
    assert (codes == CODE_FREE).sum() > 50


def test_unknown_cells_stay_unknown():
    grid = OccupancyGrid()
    tf = _nadir_tf()
    pts, _ = reproject_depth(_depth_with_box(half_frac=0.08),
                             (FX, FY, CX, CY), tf, stride=4)
    grid.integrate(pts, (0.0, 0.0), 100.0)
    codes = grid.classify()
    # une grande partie de la grille n'a JAMAIS été observée
    assert (codes == CODE_UNKNOWN).sum() > codes.size * 0.6
    # et rien ne remplit ces cellules
    assert (grid.hit == 0).sum() == grid.hit.size - (grid.hit > 0).sum()


def test_world_xy_maps_to_bev_rows_and_columns_with_y_up():
    grid = OccupancyGrid(extent_m=4.0, res_m=0.5,
                         origin_xy=(-2.0, -2.0))
    row, col = grid.cell_of(0.25, -0.75)
    assert (row, col) == (2, 4)
    assert grid.cell_center(row, col) == pytest.approx((0.25, -0.75))


def test_bev_height_bands_separate_floor_obstacle_and_overhead():
    grid = OccupancyGrid(
        extent_m=4.0, res_m=0.25, origin_xy=(-2.0, -2.0),
        z_floor_m=0.1, z_obstacle_max_m=1.2)
    points = np.asarray(
        [[0.0, 0.0, 0.05]] * 3
        + [[0.5, 0.25, 0.6]] * 3
        + [[-0.5, 0.5, 1.3]] * 3
    )
    grid.integrate(points, (0.0, 0.0), stamp_s=100.0)
    floor_cell = grid.cell_of(0.0, 0.0)
    obstacle_cell = grid.cell_of(0.5, 0.25)
    overhead_cell = grid.cell_of(-0.5, 0.5)
    codes = grid.classify()
    assert codes[floor_cell] == CODE_FREE
    assert codes[obstacle_cell] == CODE_OCCUPIED
    assert codes[overhead_cell] == CODE_UNKNOWN
    assert np.isnan(grid.last_seen[overhead_cell])
    snapshot = grid.snapshot(100.0)
    assert snapshot["frame_id"] == "map"
    assert snapshot["res_m"] == 0.25
    assert snapshot["origin_xy"] == [-2.0, -2.0]
    assert snapshot["z_floor_m"] == 0.1
    assert snapshot["z_obstacle_max_m"] == 1.2
    assert snapshot["observed_bounds_xy"] == [0.0, 0.0, 0.75, 0.5]


def test_bev_revision_changes_when_rgb_changes_without_occupancy_change():
    grid = OccupancyGrid(extent_m=2.0, res_m=0.1,
                         origin_xy=(-1.0, -1.0))
    point = np.asarray([[0.0, 0.0, 0.5]])
    red = np.asarray([[255, 0, 0]], dtype=np.uint8)
    blue = np.asarray([[0, 0, 255]], dtype=np.uint8)
    for stamp in (1.0, 2.0, 3.0):
        grid.integrate(point, (0.0, 0.0), stamp, colors=red)
    before = grid.snapshot(3.0)
    codes_before = grid.classify().copy()
    grid.integrate(point, (0.0, 0.0), 4.0, colors=blue)
    after = grid.snapshot(4.0)
    assert np.array_equal(grid.classify(), codes_before)
    assert after["revision"] > before["revision"]
    assert after["bev_b64"] != before["bev_b64"]


@pytest.mark.parametrize(
    ("pose", "expected"),
    [
        ((1.0, 2.0, 0.0), (2.0, 2.0)),
        ((1.0, 2.0, math.pi / 2.0), (1.0, 3.0)),
        ((1.0, 2.0, -math.pi / 2.0), (1.0, 1.0)),
    ],
)
def test_robot_heading_endpoint_follows_map_yaw(pose, expected):
    assert heading_endpoint_xy(pose) == pytest.approx(expected)


def test_missing_robot_pose_has_no_heading_endpoint():
    assert heading_endpoint_xy(None) is None


def test_reset_preserves_bev_geometry_and_marks_a_new_generation():
    grid = OccupancyGrid(
        extent_m=4.0, res_m=0.25, origin_xy=(-2.0, -2.0),
        z_floor_m=0.08, z_obstacle_max_m=1.1)
    engine = PerceptionEngine(grid=grid)
    engine.reset()
    assert engine.grid.generation == 1
    assert engine.grid.revision == 0
    assert engine.grid.origin == (-2.0, -2.0)
    assert engine.grid.res == 0.25
    assert engine.grid.z_floor_m == 0.08
    assert engine.grid.z_obstacle_max_m == 1.1


def test_obstacles_extracted_in_planner_format():
    grid = OccupancyGrid()
    tf = _nadir_tf()
    pts, _ = reproject_depth(_depth_with_box(distance_m=1.5, half_frac=0.1),
                             (FX, FY, CX, CY), tf, stride=4)
    grid.integrate(pts, (0.0, 0.0), 100.0)
    obstacles = grid.obstacles()
    assert len(obstacles) == 1
    x, y, r = obstacles[0]
    assert math.hypot(x, y) < 0.25             # position (sous la caméra)
    assert 0.05 <= r <= 0.3                    # rayon physique borné


def test_robot_movement_extends_the_map():
    grid = OccupancyGrid()
    eng = PerceptionEngine(grid=grid)
    # vue 1 : caméra à l'origine
    tf1 = _nadir_tf()
    eng.ingest_rgbd(_depth_with_box(1.5), (FX, FY, CX, CY), tf1,
                    (0.0, 0.0, 0.0), stamp_s=100.0)
    known1 = (grid.classify() > CODE_UNKNOWN).sum()
    # vue 2 : robot a avancé de 1 m -> nouvelle zone observée
    tf2 = _nadir_tf(x=1.0)
    eng.ingest_rgbd(_depth_with_box(1.5), (FX, FY, CX, CY), tf2,
                    (1.0, 0.0, 0.0), stamp_s=101.0)
    known2 = (grid.classify() > CODE_UNKNOWN).sum()
    assert known2 > known1
    assert eng.frames_ingested == 2


def test_immobile_frames_are_throttled():
    eng = PerceptionEngine()
    tf = _nadir_tf()
    for i in range(10):
        eng.ingest_rgbd(_depth_plane(), (FX, FY, CX, CY), tf,
                        (0.0, 0.0, 0.0), stamp_s=100.0 + 0.1 * i)
    assert eng.frames_ingested == 1
    assert eng.frames_rejected_move >= 8
    # après 2 s, ré-ingestion malgré l'immobilité (fraîcheur)
    eng.ingest_rgbd(_depth_plane(), (FX, FY, CX, CY), tf,
                    (0.0, 0.0, 0.0), stamp_s=103.0)
    assert eng.frames_ingested == 2


def test_memory_is_bounded():
    grid = OccupancyGrid()
    tf = _nadir_tf()
    for i in range(50):
        pts, _ = reproject_depth(_depth_with_box(1.0 + 0.02 * i),
                                 (FX, FY, CX, CY), tf, stride=4)
        grid.integrate(pts, (0.0, 0.0), 100.0 + i)
    total_cells = grid.n * grid.n
    assert grid.hit.size == total_cells          # taille fixe
    assert grid.hit.nbytes + grid.miss.nbytes < 3e6
    codes = grid.classify()
    assert set(np.unique(codes)).issubset({CODE_UNKNOWN, CODE_FREE,
                                           CODE_OCCUPIED})


def test_safety_gate_refuses_waypoint_in_unknown():
    grid = OccupancyGrid()
    tf = _nadir_tf()
    # 8 vues sur un cercle de rayon 1 m : disque connu d'environ 1,78 m
    for i in range(8):
        ang = i * math.pi / 4.0
        x, y = 1.0 * math.cos(ang), 1.0 * math.sin(ang)
        pts, _ = reproject_depth(_depth_with_box(1.5, half_frac=0.08),
                                 (FX, FY, CX, CY), _nadir_tf(x=x, y=y),
                                 stride=4)
        grid.integrate(pts, (x, y), 100.0 + i)
    far_unknown = (-6.0, -6.0)          # jamais observé -> inconnu
    known_free = (0.0, -0.95)           # au sol observé, loin de la boîte
    report = grid.unknown_near([known_free, far_unknown], clearance_m=0.77)
    assert [round(far_unknown[0], 3), round(far_unknown[1], 3)] in report
    assert [0.0, -0.95] not in report


def test_unknown_fraction_honest():
    grid = OccupancyGrid()
    tf = _nadir_tf()
    pts, _ = reproject_depth(_depth_plane(), (FX, FY, CX, CY), tf, stride=4)
    grid.integrate(pts, (0.0, 0.0), 100.0)
    # zone dans le disque observé (rayon ~0,78 m) : connue ; zone à 5 m :
    # jamais observée
    frac_near = grid.unknown_fraction([[-0.25, 0.25], [0.25, 0.25],
                                       [0.25, 0.5], [-0.25, 0.5]])
    frac_far = grid.unknown_fraction([[-0.3, 5.0], [0.3, 5.0],
                                      [0.3, 6.0], [-0.3, 6.0]])
    assert frac_near == 0.0
    assert frac_far == 1.0


# ---------------------------------------------------------------------------
# LiDAR (interface prête, données synthétiques uniquement)


def test_lidar_adapter_synthetic_points():
    grid = OccupancyGrid()
    src = LaserScanSource()
    assert not src.available()
    # amas compact (caisse) centré à (2,0, 0,5), côté ~0,3 m — un anneau
    # fermé donnerait UN obstacle englobant (centre au centroïde, rayon
    # = distance max), comportement documenté mais non testé ici
    grid_pts = np.stack(np.meshgrid(np.linspace(1.85, 2.15, 12),
                                    np.linspace(0.35, 0.65, 12),
                                    indexing="ij"), axis=-1).reshape(-1, 2)
    pts = np.concatenate([grid_pts,
                          np.full((len(grid_pts), 1), 0.4)], axis=1)
    src.feed_points_map(pts)
    filtered = src.last_points
    assert filtered.shape == (144, 3)
    for i in range(5):  # plusieurs tours de scan, comme un LiDAR réel
        grid.integrate(filtered, (0.0, 0.0), 100.0 + i)
    obstacles = grid.obstacles()
    assert len(obstacles) == 1
    x, y, r = obstacles[0]
    assert abs(math.hypot(x - 2.0, y - 0.5)) < 0.25
    assert 0.1 <= r <= 0.45


def test_lidar_rejects_non_finite():
    pts = np.array([[1, 2, np.nan], [0, 0, 0.5], [np.inf, 1, 0.5],
                    [3, 3, 0.5]])
    out = reproject_lidar_points(pts)
    assert out.shape == (2, 3)


def test_engine_source_selection_and_honesty():
    eng = PerceptionEngine()
    assert eng.source_name(100.0) == "indisponible"
    assert not eng.ready(100.0)
    assert eng.safety_report([[0.0, 0.0]], 0.77)["reason"] \
        == "aucune observation capteur"
    tf = _nadir_tf()
    eng.ingest_rgbd(_depth_with_box(1.5), (FX, FY, CX, CY), tf,
                    (0.0, 0.0, 0.0), stamp_s=100.0)
    assert eng.source_name(100.5) == "rgbd"
    assert eng.ready(100.5)
    assert eng.source_name(100.5) != "lidar"  # jamais GT, jamais menti
