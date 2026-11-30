"""Mission 7 step 1: unit tests of the pose refinement conventions.

Synthetic scene: a 0.2 x 0.12 x 0.08 m box, depth rendered by Open3D ray
casting from pinhole cameras on an orbit. Clouds are built in camera
coordinates exactly like the reconstruction pipeline (keyframe_clouds), then
poses are perturbed to emulate drift.

a) one perturbed pair (5 cm, 3 deg): register_pair must recover the true
   relative pose within 3 mm and 0.3 deg;
b) with PERFECT poses the full refinement must not degrade the analytic
   surface accommodation (p95 after <= 1.2 x p95 before, with a 1 mm
   numerical floor because the perfect-pose p95 degenerates at zero);
d) guardrail: a corrected pose further than 0.10 m / 10 deg from the drifted
   pose reverts to the drifted pose and is flagged.
"""
import math

import numpy as np
import open3d as o3d
import pytest

from g1_recon.pose_refine import (
    MAX_CORRECTION_ANGLE_RAD,
    MAX_CORRECTION_TRANSLATION_M,
    drifted_keyframe_poses,
    keyframe_clouds,
    register_pair,
    refine_keyframe_poses,
)

BOX_SIZE = (0.2, 0.12, 0.08)
BOX_CENTER = (0.0, 0.0, 0.04)
WIDTH, HEIGHT, FX, FY, CX, CY = 640, 480, 400.0, 400.0, 320.0, 240.0
ORBIT_RADIUS = 0.7
CAMERA_HEIGHT = 0.35


def _camera_pose(azimuth_deg):
    """Camera pose in map, looking at the box center, +z into the scene."""
    azimuth = math.radians(azimuth_deg)
    position = np.array([
        ORBIT_RADIUS * math.cos(azimuth),
        ORBIT_RADIUS * math.sin(azimuth),
        CAMERA_HEIGHT,
    ])
    center = np.array(BOX_CENTER)
    forward = center - position
    forward = forward / np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, world_up)
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    down = down / np.linalg.norm(down)
    pose = np.eye(4)
    pose[:3, 0] = right
    pose[:3, 1] = down
    pose[:3, 2] = forward
    pose[:3, 3] = position
    return pose


def _box_scene():
    mesh = o3d.geometry.TriangleMesh.create_box(*BOX_SIZE)
    mesh.translate(np.asarray(BOX_CENTER) - mesh.get_center())
    mesh.compute_vertex_normals()
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return scene, mesh


def _render_depth(scene, pose):
    us, vs = np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT))
    rays_cam = np.stack([
        (us - CX) / FX,
        (vs - CY) / FY,
        np.ones_like(us, dtype=float),
    ], axis=-1)
    ray_norms = np.linalg.norm(rays_cam, axis=-1, keepdims=True)
    rays_cam /= ray_norms
    directions = rays_cam @ pose[:3, :3].T
    origins = np.broadcast_to(pose[:3, 3], directions.shape)
    rays = o3d.core.Tensor(
        np.concatenate([origins, directions], axis=-1),
        dtype=o3d.core.Dtype.Float32,
    )
    result = scene.cast_rays(rays)
    depth = result["t_hit"].numpy()
    # t_hit is the distance ALONG the ray; the pipeline (and
    # create_from_rgbd_image) expects planar z-depth as a real depth camera
    # produces: z = t_hit * (z_component of the unit ray) = t_hit / ray_norm.
    depth = depth / ray_norms[..., 0]
    depth[~np.isfinite(depth)] = 0.0
    return depth.astype(np.float32)


def _render_views(scene, azimuths):
    poses = [_camera_pose(a) for a in azimuths]
    entries = []
    for pose in poses:
        depth = _render_depth(scene, pose)
        color = np.full((HEIGHT, WIDTH, 3), 200, dtype=np.uint8)
        entries.append((color, depth))
    return entries, poses


_CROP = ((0.0, 0.0), 0.6)


def _clouds(entries, poses):
    clouds = []
    for (rgb, depth), pose in zip(entries, poses):
        pair = keyframe_clouds(
            [(rgb, depth)], [pose], FX, FY, CX, CY, _CROP[0], _CROP[1],
            None, 0.0,
        )
        clouds.append(pair[0])
    return clouds


def _texture_clouds(clouds, poses):
    """Colour each cloud by its MAP position (mimics camera texture).

    Coloured ICP needs a non-constant colour gradient; a texture-less scene
    degenerates (sliding on planar faces), which real RGB data avoids.
    """
    textured = []
    for cloud, pose in zip(clouds, poses):
        points_map = (np.asarray(cloud.points) @ pose[:3, :3].T
                      + pose[:3, 3])
        # Open3D expects colors in [0, 1]; values outside make the colour
        # gradient of ColoredICP explode (divergence and native crashes).
        colors = np.clip(
            (points_map + np.array([0.5, 0.5, 0.5])) * (1.0 / 1.5),
            0.0, 1.0,
        )
        cloud = o3d.geometry.PointCloud(cloud)
        cloud.colors = o3d.utility.Vector3dVector(colors)
        textured.append(cloud)
    return textured


def _perturb(pose, dtranslation_m=(0.0, 0.0), dyaw_deg=0.0):
    """Apply a map-frame perturbation to a camera pose (copied)."""
    out = np.array(pose, dtype=np.float64)
    out[:3, 3][:2] += np.asarray(dtranslation_m)
    angle = math.radians(dyaw_deg)
    cos, sin = math.cos(angle), math.sin(angle)
    rotation = np.eye(4)
    rotation[0, 0] = cos
    rotation[1, 1] = cos
    rotation[0, 1] = -sin
    rotation[1, 0] = sin
    return rotation @ out


def _pose_gap(pose_a, pose_b):
    translation = float(np.linalg.norm(
        pose_a[:3, 3] - pose_b[:3, 3]
    ))
    delta = pose_a[:3, :3] @ pose_b[:3, :3].T
    angle = math.acos(max(-1.0, min(1.0, (np.trace(delta) - 1.0) / 2.0)))
    return translation, angle


def _p95_surface_mm(cloud_map):
    points = np.asarray(cloud_map.points)
    half = np.array(BOX_SIZE) / 2.0
    low = np.asarray(BOX_CENTER) - half
    high = np.asarray(BOX_CENTER) + half
    clamped = np.clip(points, low, high)
    distances = np.linalg.norm(points - clamped, axis=1)
    return float(np.percentile(distances, 95) * 1000.0)


def test_a_register_pair_recovers_perturbation():
    scene, _mesh = _box_scene()
    entries, poses = _render_views(scene, (0.0, 40.0))
    clouds = _texture_clouds(_clouds(entries, poses), poses)
    drifted_pose0 = _perturb(
        poses[0], (0.05, 0.02), 3.0
    )
    initial = np.linalg.inv(drifted_pose0) @ poses[1]
    transformation, _information, fitness = register_pair(
        clouds[1], clouds[0], initial
    )
    true_relative = np.linalg.inv(poses[0]) @ poses[1]
    assert fitness > 0.5
    translation_gap, rotation_gap = _pose_gap(transformation, true_relative)
    assert translation_gap < 0.003, f"translation error {translation_gap*1000:.2f} mm"
    assert rotation_gap < math.radians(0.3), f"rotation error {math.degrees(rotation_gap):.3f} deg"


def test_b_refinement_does_not_degrade_perfect_poses():
    scene, _mesh = _box_scene()
    azimuths = [i * 45.0 for i in range(8)]
    entries, poses = _render_views(scene, azimuths)
    clouds = _texture_clouds(_clouds(entries, poses), poses)
    merged_before = o3d.geometry.PointCloud()
    for cloud, pose in zip(clouds, poses):
        # copies: PointCloud.transform mutates, and refine_keyframe_poses
        # must receive the clouds in CAMERA coordinates, not map.
        merged_before += o3d.geometry.PointCloud(cloud).transform(pose)
    p95_before = _p95_surface_mm(merged_before)
    corrected, diagnostics = refine_keyframe_poses(clouds, list(poses))
    entries_order = list(zip(clouds, corrected))
    merged_after = o3d.geometry.PointCloud()
    for cloud, pose in entries_order:
        merged_after += o3d.geometry.PointCloud(cloud).transform(pose)
    p95_after = _p95_surface_mm(merged_after)
    assert p95_after <= 1.2 * max(p95_before, 1.0), (
        f"p95 before {p95_before:.3f} mm, after {p95_after:.3f} mm, "
        f"diagnostics {diagnostics}"
    )


def test_d_guardrail_rejects_large_corrections():
    scene, _mesh = _box_scene()
    azimuths = [i * 45.0 for i in range(8)]
    entries, poses = _render_views(scene, azimuths)
    clouds = _texture_clouds(_clouds(entries, poses), poses)
    big_drift = list(poses)
    big_drift[2] = _perturb(poses[2], (0.12, 0.12), 12.0)
    # Perturbation beyond the guardrail: even if ICP could correct it, the
    # corrected pose (>0.10 m / 10 deg from drifted) must be rejected.
    corrected, diagnostics = refine_keyframe_poses(
        clouds, drifted_keyframe_poses(big_drift, 7)
    )
    flagged = {entry["index"] for entry in diagnostics["rejected_views"]}
    assert flagged, diagnostics
    for index in flagged:
        # corrected poses are camera-to-map, same convention as the drifted
        # input: the guardrail distance is directly pose-to-pose.
        translation_gap, rotation_gap = _pose_gap(
            corrected[index], big_drift[index]
        )
        assert translation_gap <= MAX_CORRECTION_TRANSLATION_M + 1e-9
        assert rotation_gap <= MAX_CORRECTION_ANGLE_RAD + 1e-9


def test_e_refinement_recovers_drift():
    """Non-regression (G1): with realistic drift the refinement must
    actually CORRECT the poses (not be a guardrail no-op). With the
    odometry PoseGraph edges inverted (bug measured 2026-11-26: exact
    transforms diverge 4.13 m in a 2-node graph), the guardrail rejects
    every view and the corrected poses stay drifted: this test fails.
    Measured after fix: 0 rejected views, max pose gap vs truth 4.16 mm /
    0.193 deg (seed 29), 5.61 mm / 0.206 deg (seed 11), 4.29 mm / 0.206 deg
    (seed 7)."""
    scene, _mesh = _box_scene()
    azimuths = [i * 45.0 for i in range(8)]
    entries, poses = _render_views(scene, azimuths)
    clouds = _texture_clouds(_clouds(entries, poses), poses)
    drifted = drifted_keyframe_poses(list(poses), 29)
    corrected, diagnostics = refine_keyframe_poses(clouds, drifted)
    rejected = len(diagnostics["rejected_views"])
    assert rejected <= 2, f"guardrail rejected {rejected}/8 views: {diagnostics}"
    worst_t = 0.0
    worst_r = 0.0
    for index, (refined, true_pose) in enumerate(zip(corrected, poses)):
        gap_t, gap_r = _pose_gap(refined, true_pose)
        worst_t = max(worst_t, gap_t)
        worst_r = max(worst_r, gap_r)
        assert gap_t < 0.010, (
            f"view {index}: corrected pose {gap_t * 1000:.1f} mm from truth, "
            f"diagnostics {diagnostics}"
        )
        assert gap_r < math.radians(0.5), (
            f"view {index}: corrected pose {math.degrees(gap_r):.2f} deg from "
            f"truth, diagnostics {diagnostics}"
        )
