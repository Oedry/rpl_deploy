"""V3 scenes (pedestal/obstacles/clutter) and orbit obstacle avoidance.

The 0.42 m safety margin is intangible: the zone convention (robot base
>= ROBOT_RADIUS_M + SAFETY_MARGIN_M from every free-standing obstacle
center) is asserted on the adjusted viewpoints and transit paths.
"""

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from g1_recon.scan_route import Pose2, wrap_angle
from g1_recon.v3_nav import (
    CLEARANCE_M,
    avoid_point,
    min_transit_radius,
    nav_obstacles,
)
from g1_recon.v3_scenes import SCENES, build_v3_scene
from g1_recon.scan_route import Pose2, plan_avoiding_route
from g1_recon.viewpoint_planner import generate_viewpoints


@pytest.mark.parametrize("name", sorted(SCENES))
def test_v3_scene_builds_and_loads_in_mujoco(name, tmp_path):
    import mujoco
    xml_path, gt_path = build_v3_scene(name, out_dir=tmp_path / name)
    assert xml_path.is_file() and gt_path.is_file()
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    # every GT object must exist as a named geom with matching role
    import yaml
    gt = yaml.safe_load(gt_path.read_text())
    assert gt["target"]["bounding_radius_m"] > 0
    roles = {n: o["role"] for n, o in gt["objects"].items()}
    assert "target" in roles.values()
    for obj_name, obj in gt["objects"].items():
        geom = f"v3_{obj_name}" if not obj_name.startswith("v3_") else obj_name
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom) >= 0, \
            f"{geom} missing in {name}"
    # target must rest ON its support (bottom at support top)
    if "pedestal" in objects_keys(gt):
        sup = gt["objects"]["pedestal"]
        tgt = gt["objects"]["cible"]
        sup_top = sup["position_xyz_m"][2] + sup["dimensions_xyz_m"][2] / 2
        tgt_bottom = tgt["position_xyz_m"][2] - tgt["dimensions_xyz_m"][2] / 2
        assert abs(sup_top - tgt_bottom) < 1e-6


def objects_keys(gt):
    return set(gt["objects"])


def test_nav_obstacles_excludes_target_stack():
    obstacles = [(0.0, 0.0, 0.30),   # target stack (under the click)
                 (0.9, 0.2, 0.14),   # free obstacle
                 (-0.8, -0.6, 0.10)]
    nav = nav_obstacles((0.0, 0.0), 0.35, obstacles=obstacles)
    assert (0.0, 0.0, 0.30) not in nav
    assert (0.9, 0.2, 0.14) in nav
    assert (-0.8, -0.6, 0.10) in nav


def test_avoid_point_pushes_out_to_zone_clearance():
    obstacles = [(0.0, 1.0, 0.10)]
    # point at 0.5 m from the obstacle center: inside the clearance circle
    x, y, moved = avoid_point((0.0, 0.5), obstacles)
    assert moved
    assert math.hypot(x - 0.0, y - 1.0) >= CLEARANCE_M


def test_avoid_point_resolves_two_obstacles():
    # corner case: pushed out of one circle into another
    obstacles = [(0.0, 1.0, 0.10), (0.9, 0.9, 0.10)]
    x, y, moved = avoid_point((0.35, 0.55), obstacles)
    assert moved
    for ox, oy, _ in obstacles:
        assert math.hypot(x - ox, y - oy) >= CLEARANCE_M - 1e-6


def test_min_transit_radius_ignores_far_obstacles():
    center = (0.0, 0.0)
    assert min_transit_radius(center, [(3.0, 0.0, 0.2)], 0.6) == 0.6
    # obstacle at d=1.0 with orbit 0.6: keep the shared clearance plus 5 cm.
    assert min_transit_radius(center, [(1.0, 0.0, 0.2)], 0.6) >= \
        1.0 + CLEARANCE_M


def test_viewpoints_pushed_out_of_obstacle_clearance():
    camera_cfg = _camera_cfg()
    center = (0.0, 0.0, 0.43)
    base_poses, _, orbit = generate_viewpoints(
        center_xyz=center,
        bounding_radius_m=0.18,
        view_count=8,
        base_to_camera_xyz_m=camera_cfg["base_to_camera_xyz_m"],
        vfov_deg=float(camera_cfg["vfov_deg"]),
        hfov_deg=float(camera_cfg["hfov_deg"]),
        min_depth_m=float(camera_cfg["min_depth_m"]),
        pitch_down_rad=float(camera_cfg["pitch_down_rad"]),
        standing_base_height_m=float(camera_cfg["standing_base_height_m"]),
    )
    # obstacle standing ON the natural orbit ring
    obstacles = [(orbit * math.cos(0.3), orbit * math.sin(0.3), 0.12)]
    nav = nav_obstacles(center, 0.18, obstacles=obstacles)
    for pose in base_poses:
        px, py, _ = avoid_point((pose.x, pose.y), nav)
        for ox, oy, _r in nav:
            assert math.hypot(px - ox, py - oy) >= CLEARANCE_M - 1e-6


def _camera_cfg():
    import yaml
    cfg = yaml.safe_load(Path("/workspace/config/scan.yaml").read_text())
    return cfg["camera"]



def test_n1_socle_route_avoids_keepout_and_clearance():
    """Regression (Phase D): on n1_socle the cube obstacle sits at 0.79 m
    from the target while the camera-fit orbit is ~0.5 m. A radial
    avoid_point push threw a viewpoint THROUGH the object center
    (0.03 m), aborting every scan with "a viewpoint is inside the object
    keep-out radius". The avoiding route must instead slide forbidden
    viewpoints azimuthally along the ring and bypass the clearance
    sector from outside, without ever crossing the object keep-out."""
    camera_cfg = _camera_cfg()
    center = (0.0, 0.0, 0.43)
    bounding = 0.15
    # n1_socle GT: cube obstacle at (0.75, 0.25), r = 0.14 (half-width).
    nav = [(0.75, 0.25, 0.14)]
    base_poses, _, orbit = generate_viewpoints(
        center_xyz=center,
        bounding_radius_m=bounding,
        view_count=8,
        base_to_camera_xyz_m=camera_cfg["base_to_camera_xyz_m"],
        vfov_deg=float(camera_cfg["vfov_deg"]),
        hfov_deg=float(camera_cfg["hfov_deg"]),
        min_depth_m=float(camera_cfg["min_depth_m"]),
        pitch_down_rad=float(camera_cfg["pitch_down_rad"]),
        standing_base_height_m=float(camera_cfg["standing_base_height_m"]),
    )
    current = Pose2(orbit + 0.9, 0.0, math.pi)  # robot after the approach
    ordered, path, _ = plan_avoiding_route(
        current, base_poses, (center[0], center[1]), bounding,
        nav, clearance_m=0.3, obstacle_clearance_m=CLEARANCE_M,
        max_step_m=0.2,
    )
    keepout = bounding + 0.3
    # every viewpoint stays outside the object keep-out and the obstacle
    # clearance (zone convention, 0.42 m margin intangible)
    for pose in ordered:
        assert math.hypot(pose.x - center[0], pose.y - center[1]) >= keepout - 1e-6
        assert math.hypot(pose.x - 0.75, pose.y - 0.25) >= CLEARANCE_M - 1e-6
    # every path point too (viewpoint poses included verbatim)
    for point in path:
        assert math.hypot(point.x - center[0], point.y - center[1]) >= keepout - 1e-6
        assert math.hypot(point.x - 0.75, point.y - 0.25) >= CLEARANCE_M - 1e-6
    # consecutive path points stay connected (no teleport across a sector)
    for a, b in zip(path, path[1:]):
        assert math.hypot(b.x - a.x, b.y - a.y) <= 0.45
    # all 8 views remain reachable on the ring
    assert len(ordered) == 8


def test_sector_route_lifts_occluded_viewpoint_along_ray():
    """Regression (Phase D, d12): the sector-recovery target used to stay
    at the orbit radius and avoid_point's radial shove only made it
    unreachable (4 transit timeouts, coverage stuck at 8/12 on n1_socle).
    The target must be pushed OUT along the viewing ray past the obstacle
    clearance, still facing the object."""
    from g1_recon.scan_manager import ScanManager

    class _Stub:
        scan_cfg = {"camera": {"base_to_camera_xyz_m":
                               [0.05366, 0.01753, 0.47387]}}

    center = (0.0, 0.0)
    orbit = 0.53
    # cube at 0.79 m on the sector bearing (worst case: dead ahead)
    angle = math.atan2(0.25, 0.75)
    nav = [(0.75, 0.25, 0.14)]
    current = Pose2(-orbit, 0.0, math.pi / 2.0)
    path, target = ScanManager._sector_route(
        _Stub(), current, center, angle, orbit, 0.45, obstacles=nav)
    # the target is beyond the cube keep-out, on the viewing ray
    target_radius = math.hypot(target.x, target.y)
    assert target_radius >= 0.79 + CLEARANCE_M - 1e-6
    assert abs(math.atan2(target.y, target.x) - angle) < 1e-6
    # it still faces the object
    facing = math.atan2(center[1] - target.y, center[0] - target.x)
    assert abs(wrap_angle(facing - target.yaw)) < 0.35
    # every path point clears the cube (0.42 m margin, intangible)
    for point in path:
        assert math.hypot(point.x - 0.75, point.y - 0.25) >= CLEARANCE_M - 1e-6
    # consecutive points stay connected
    for a, b in zip(path, path[1:]):
        assert math.hypot(b.x - a.x, b.y - a.y) <= 0.45


def test_support_cut_separates_pedestal_from_target():
    """Regression (Phase D, d14): the selection cylinder (0.25 m) contains
    the pedestal, so box_model.ply was the whole stack and the scale check
    compared it to recon.yaml's box. The support cut must keep the target
    (cylinder above the support) and drop the pedestal triangles."""
    from g1_recon.mesh_ops import (
        support_boxes_from_scene,
        support_triangle_mask,
    )

    scene_gt = yaml.safe_load(
        (Path("/workspace/data/v3_scenes/n1_socle/ground_truth.yaml")
         if Path("/workspace").exists() else
         Path(__file__).resolve().parents[4]
         / "data/v3_scenes/n1_socle/ground_truth.yaml").read_text()
    )
    boxes = support_boxes_from_scene(scene_gt)
    assert len(boxes) == 1
    box = boxes[0]
    assert box["center"] == [0.0, 0.0, 0.175]
    assert box["half_extents"] == [pytest.approx(0.175),
                                   pytest.approx(0.175),
                                   pytest.approx(0.175)]

    # synthetic triangles: pedestal quad (z ~ 0.2) and cylinder side
    # quads (z in [0.35, 0.51], r = 0.06 around the same axis)
    def quad(p0, p1, p2, p3):
        return [(p0, p1, p2), (p0, p2, p3)]

    tris = []
    tris += quad((-0.1, -0.1, 0.2), (0.1, -0.1, 0.2),
                 (0.1, 0.1, 0.2), (-0.1, 0.1, 0.2))        # pedestal slice
    tris += quad((-0.06, 0.0, 0.40), (0.06, 0.0, 0.40),
                 (0.06, 0.0, 0.45), (-0.06, 0.0, 0.45))    # target slice
    tris = np.array(tris, dtype=np.float64)
    verts = np.unique(tris.reshape(-1, 3), axis=0)
    lookup = {tuple(v): i for i, v in enumerate(verts)}
    triangles = np.array(
        [[lookup[tuple(p)] for p in tri] for tri in tris], dtype=np.int32)

    mask = support_triangle_mask(verts, triangles, boxes)
    assert mask[:2].all()      # pedestal slice fully inside the AABB
    assert not mask[2:].any()  # target slice never matched
