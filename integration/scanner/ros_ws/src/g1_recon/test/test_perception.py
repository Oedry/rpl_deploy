"""V4.3 : tests de la cartographie capteurs (perception.py, pur hors ROS).

Scénarios : reprojection RGB-D exacte, marquage libre par rayon, cellules
inconnues préservées, extraction d'obstacles au format planificateur,
mise à jour au déplacement du robot, filtrage NaN/Inf, borne mémoire,
gate de sécurité inconnu, adaptateur LiDAR synthétique.
"""
import math

import numpy as np
import pytest

from g1_recon.perception import (
    CODE_FREE, CODE_OCCUPIED, CODE_UNKNOWN, GRID_RES_M, LaserScanSource,
    OccupancyGrid, PerceptionEngine, reproject_depth, reproject_lidar_points,
)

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
    pts, _ = reproject_depth(depth, (FX, FY, CX, CY), tf, stride=2)
    assert np.isfinite(pts).all()
    assert (pts[:, 2] <= 8.0).all()


# ---------------------------------------------------------------------------
# Grille d'occupation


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
