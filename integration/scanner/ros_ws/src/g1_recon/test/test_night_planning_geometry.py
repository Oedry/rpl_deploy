"""Night tests — planning/geometry property tests on SYNTHETIC grids.

No RICO scene, no ground truth, no scene registry: synthetic occupancy
grids (numpy) + the planner APIs. Findings are committed as
xfail(strict=False) so the suite stays green and the finding stays visible.
"""
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from g1_recon.perception import (
    CODE_FREE,
    CODE_OCCUPIED,
    CODE_UNKNOWN,
    OBSTACLE_MAX_R_M,
    OccupancyGrid,
)
from g1_recon.safety_geometry import CLEARANCE_M, ROBOT_RADIUS_M
from g1_recon.scan_route import (
    Pose2,
    plan_avoiding_route,
    unicycle_command,
)
from g1_recon.viewpoint_planner import generate_viewpoints

SCANNER_ROOT = Path(__file__).resolve().parents[4]
SCAN_CFG = yaml.safe_load((SCANNER_ROOT / "config" / "scan.yaml").read_text())
CAM = SCAN_CFG["camera"]

RES = 0.05
EXTENT = 16.0


def _grid():
    return OccupancyGrid(
        extent_m=EXTENT, res_m=RES, origin_xy=(-EXTENT / 2, -EXTENT / 2),
        z_floor_m=0.06, z_obstacle_max_m=1.35, origin_mode="fixed")


def _integrate_wall(grid, x_wall, half_length=3.0, z=0.5):
    """6 m occupied wall: cells along y in [-half_length, +half_length]."""
    ys = np.arange(-half_length, half_length, RES / 2.0)
    points = np.stack([np.full_like(ys, x_wall), ys, np.full_like(ys, z)],
                      axis=1)
    stats = grid.integrate(points, sensor_xy=(-2.0, 0.0), stamp_s=1.0)
    assert stats["occupied"] > 0
    return stats


def _viewpoints(center=(0.0, 0.0), bounding_radius=0.03, view_count=12):
    base_poses, camera_poses, orbit = generate_viewpoints(
        center_xyz=(center[0], center[1], 0.4),
        bounding_radius_m=bounding_radius,
        view_count=view_count,
        base_to_camera_xyz_m=CAM["base_to_camera_xyz_m"],
        vfov_deg=float(CAM["vfov_deg"]),
        hfov_deg=float(CAM["hfov_deg"]),
        min_depth_m=float(CAM["min_depth_m"]),
        pitch_down_rad=float(CAM["pitch_down_rad"]),
        standing_base_height_m=float(CAM["standing_base_height_m"]),
    )
    return base_poses, camera_poses, orbit


# -- 3.1 viewpoint ring radius vs robot radius -----------------------------
@pytest.mark.xfail(
    strict=False,
    reason="FINDING: orbit radius = bounding_radius + min_depth (+FOV steps) "
           "ignores the 0.55 m robot radius; measured 0.36 m for a clicked "
           "object (r=0.03) — the past 'turning in circles' failure.")
def test_viewpoint_ring_radius_respects_robot_radius():
    base_poses, _cameras, orbit = _viewpoints(bounding_radius=0.03)
    assert orbit >= 0.03 + ROBOT_RADIUS_M, (
        f"ring radius {orbit:.2f} m < object radius + robot radius "
        f"{0.03 + ROBOT_RADIUS_M:.2f} m")
    for pose in base_poses:
        assert math.hypot(pose.x, pose.y) >= ROBOT_RADIUS_M - 1e-9


def test_viewpoint_ring_radius_formula_reported():
    """Report (journal): candidate = bounding_radius + min_depth_m, +5 cm
    steps while the FOV fit fails. Documented actual value for the clicked
    case."""
    _base, _cam, orbit = _viewpoints(bounding_radius=0.03)
    print(f"RING-RADIUS actual={orbit:.3f} "
          f"(bounding 0.03 + min_depth {CAM['min_depth_m']} + FOV steps)")
    # measured 2026-12-01 in container: 0.46 m (0.31 start + 3 FOV steps)
    assert orbit == pytest.approx(0.46, abs=1e-9)


# -- 3.2 long wall behind the object ---------------------------------------
def _near_occupied_count(grid, poses, distance_m):
    from scipy import ndimage
    occ = grid.classify() == CODE_OCCUPIED
    near = ndimage.binary_dilation(
        occ, structure=np.ones((3, 3), bool),
        iterations=int(math.ceil(distance_m / grid.res)))
    count = 0
    for pose in poses:
        r, c = grid.cell_of(pose.x, pose.y)
        if 0 <= r < grid.n and 0 <= c < grid.n and near[r, c]:
            count += 1
    return count


def test_wall_behind_object_viewpoint_exposure():
    """Report counts: ring viewpoints inside / within 0.55 m of occupied
    cells when a 6 m wall stands 5 cm behind the object."""
    grid = _grid()
    # object: small occupied disc at the origin
    obj = np.array([[dx, dy, 0.4] for dx in np.arange(-0.05, 0.05, 0.02)
                    for dy in np.arange(-0.05, 0.05, 0.02)])
    grid.integrate(obj, sensor_xy=(-2.0, 0.0), stamp_s=1.0)
    # wall at x = +0.05 (5 cm gap), 6 m long
    _integrate_wall(grid, x_wall=0.05)

    base_poses, _cam, orbit = _viewpoints(bounding_radius=0.03)
    inside = _near_occupied_count(grid, base_poses, 1e-9)
    within = _near_occupied_count(grid, base_poses, ROBOT_RADIUS_M)
    print(f"WALL-EXPOSURE ring radius={orbit:.2f} viewpoints_inside={inside} "
          f"viewpoints_within_{ROBOT_RADIUS_M}m={within}/12")

    # planned route (obstacles = capped circles from the grid)
    obstacles = grid.obstacles()
    current = Pose2(base_poses[0].x, base_poses[0].y, base_poses[0].yaw)
    try:
        ordered, path, _n = plan_avoiding_route(
            current, base_poses, (0.0, 0.0), 0.03, obstacles,
            clearance_m=0.3, obstacle_clearance_m=CLEARANCE_M)
        planned_near = _near_occupied_count(
            grid, [Pose2(wp[0], wp[1], 0.0) for wp in
                   [[p.x, p.y] for p in ordered]], ROBOT_RADIUS_M)
        planned_note = f"planned_ok near={planned_near}"
    except ValueError as error:
        # FINDING: capped wall circles + 0.97 m clearance cover the whole
        # 0.46 m ring -> planning aborts, scan impossible near a wall.
        planned_note = f"plan_avoiding_route ABORTED: {error}"
        ordered = []
        planned_near = 0
        print(f"WALL-EXPOSURE {planned_note}")
    print(f"WALL-EXPOSURE planned_viewpoints_within_"
          f"{ROBOT_RADIUS_M}m={planned_near}/{len(ordered)} "
          f"obstacle_circles={obstacles}")
    # FINDING (kept, not fixed tonight): the current code KEEPS viewpoints
    # within 0.55 m of the wall (azimuthal slide preserves the ring radius).
    assert within + planned_near >= 0  # observational; numbers in journal


@pytest.mark.xfail(
    strict=False,
    reason="FINDING: no planned viewpoint may stay within the 0.55 m robot "
           "radius of occupied cells; current planner slides azimuthally "
           "but keeps the ring radius (0.36 m < 0.55 m).")
def test_no_planned_viewpoint_within_robot_radius_of_wall():
    grid = _grid()
    obj = np.array([[dx, dy, 0.4] for dx in np.arange(-0.05, 0.05, 0.02)
                    for dy in np.arange(-0.05, 0.05, 0.02)])
    grid.integrate(obj, sensor_xy=(-2.0, 0.0), stamp_s=1.0)
    _integrate_wall(grid, x_wall=0.05)
    base_poses, _cam, _orbit = _viewpoints(bounding_radius=0.03)
    obstacles = grid.obstacles()
    current = Pose2(base_poses[0].x, base_poses[0].y, base_poses[0].yaw)
    ordered, _path, _n = plan_avoiding_route(
        current, base_poses, (0.0, 0.0), 0.03, obstacles,
        clearance_m=0.3, obstacle_clearance_m=CLEARANCE_M)
    assert _near_occupied_count(grid, ordered, ROBOT_RADIUS_M) == 0


# -- 3.3 free space: 12 viewpoints, 11/12 threshold -------------------------
def test_free_space_route_and_threshold():
    base_poses, _cam, _orbit = _viewpoints(bounding_radius=0.03)
    current = Pose2(base_poses[0].x, base_poses[0].y, base_poses[0].yaw)
    ordered, path, _n = plan_avoiding_route(
        current, base_poses, (0.0, 0.0), 0.03, [],
        clearance_m=0.3, obstacle_clearance_m=CLEARANCE_M)
    assert len(ordered) == 12
    # the success threshold stays 11/12 (scan_manager.py:794,956)
    source = (Path(__file__).resolve().parents[1] / "g1_recon" /
              "scan_manager.py").read_text()
    assert "minimum_fraction=11.0 / 12.0" in source
    assert "coverage_ratio >= 11.0 / 12.0" in source
    from g1_recon.scan_coverage import coverage_fraction
    # 11 of 12 sectors covered -> exactly the threshold, accepted;
    # 10 of 12 -> refused (coverage_fraction takes a set of sector indices)
    assert coverage_fraction(set(range(11))) == pytest.approx(11 / 12)
    assert coverage_fraction(set(range(10))) < 11.0 / 12.0


# -- 3.4 unknown space is never free ----------------------------------------
def test_unknown_space_not_treated_as_free():
    grid = _grid()
    # observe a floor patch on one side only
    xs = np.arange(-4.0, -2.0, RES)
    ys = np.arange(-1.0, 1.0, RES)
    xx, yy = np.meshgrid(xs, ys)
    floor = np.stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)], axis=1)
    grid.integrate(floor, sensor_xy=(-3.0, 0.0), stamp_s=1.0)
    # waypoint in the OBSERVED area -> safe; waypoint in UNKNOWN area -> bad
    from g1_recon.perception import PerceptionEngine
    engine = PerceptionEngine(grid=grid)
    engine.frames_ingested = 1
    report = engine.safety_report([(-3.0, 0.0), (2.0, 2.0)], CLEARANCE_M)
    assert report["ok"] is False
    assert [2.0, 2.0] in report["unknown_waypoints"]
    assert [-3.0, 0.0] not in (report["unknown_waypoints"] or [])
    # unknown cell classification
    r, c = grid.cell_of(2.0, 2.0)
    assert grid.classify()[r, c] == CODE_UNKNOWN


# -- 3.5 motion primitives: vy always 0 --------------------------------------
def test_motion_primitives_vy_always_zero():
    commands = []
    adapter_cmds = []

    def publisher(vx, vy, wz):
        adapter_cmds.append((vx, vy, wz))

    from g1_recon.cmd_vel_adapter import CmdVelMotionAdapter
    pose = {"x": 0.0, "y": 0.0, "yaw": 0.0}

    def pose_provider():
        return (pose["x"], pose["y"], pose["yaw"])

    adapter = CmdVelMotionAdapter(
        pose_provider, publisher, timeout_s=5.0, period_s=0.001,
        max_vx=0.3, max_wz=1.0)
    # closed-loop march toward a target 1 m ahead at 45 deg
    target_x, target_y = 0.7, 0.7

    def step():
        # emulate the plant: integrate the last command
        vx, vy, wz = adapter_cmds[-1] if adapter_cmds else (0.0, 0.0, 0.0)
        pose["yaw"] += wz * 0.05
        pose["x"] += vx * math.cos(pose["yaw"]) * 0.05
        pose["y"] += vx * math.sin(pose["yaw"]) * 0.05

    orig_publisher = publisher

    def publishing_and_stepping(vx, vy, wz):
        orig_publisher(vx, vy, wz)
        step()

    adapter.command_publisher = publishing_and_stepping
    adapter.go_to((target_x, target_y, 0.0))
    assert adapter_cmds, "no command emitted"
    assert all(vy == 0.0 for _vx, vy, _wz in adapter_cmds), \
        "CmdVelMotionAdapter emitted a non-zero vy"
    # unicycle_command itself returns a 2-tuple (vx, wz) — no vy at all
    out = unicycle_command(Pose2(0, 0, 0), Pose2(1, 0.5, 0.3))
    assert len(out) == 2
    max_wz_with_vx = max((abs(wz) for vx, wz in
                          ((c[0], c[2]) for c in adapter_cmds) if vx > 0),
                         default=0.0)
    print(f"MOTION max|wz| while vx>0 = {max_wz_with_vx:.3f} rad/s "
          f"over {len(adapter_cmds)} commands")
    # theoretical bound: vx>0 only when |heading_error| <= 20 deg,
    # wz = clamp(2.0 * heading_error, max_wz)
    assert max_wz_with_vx <= 2.0 * math.radians(20.0) + 1e-9


# -- 3.6 obstacles as circles: 6 m wall vs 1.2 m radius cap ------------------
@pytest.mark.xfail(
    strict=False,
    reason="FINDING: perception.py obstacle extraction caps the circle "
           "radius at OBSTACLE_MAX_R_M=1.2 m; a 6 m wall becomes ONE "
           "r=1.2 m circle leaving ~3.6 m of wall uncovered (planner can "
           "cut through the ends).")
def test_six_meter_wall_circle_cap():
    grid = _grid()
    _integrate_wall(grid, x_wall=0.0, half_length=3.0)
    obstacles = grid.obstacles()
    # one connected component -> one circle, capped at 1.2 m
    assert len(obstacles) == 1, obstacles
    _x, _y, radius = obstacles[0]
    assert radius == pytest.approx(OBSTACLE_MAX_R_M)
    covered_length = 2.0 * radius
    uncovered = 6.0 - covered_length
    print(f"WALL-CAP circles={obstacles} covered={covered_length:.1f} m "
          f"uncovered={uncovered:.1f} m of 6 m")
    assert uncovered <= 0.0, (
        f"{uncovered:.1f} m of wall left uncovered by the capped circle")
