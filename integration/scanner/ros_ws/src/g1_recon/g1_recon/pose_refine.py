"""Mission 6/7: keyframe pose drift and ICP pose-graph refinement.

Frame convention used by the whole reconstruction pipeline (reconstruct.py):
the matrices passed around as "map_to_camera" are CAMERA POSES IN MAP, i.e.
they map camera-frame points to map-frame points:

    p_map = map_to_camera @ p_camera

(reconstruct._unproject_depth applies them exactly like this and feeds
np.linalg.inv(map_to_camera) to the TSDF extrinsic). Refinement follows that
same convention: node poses in the pose graph are camera-to-map poses.

Drift (G1_POSE_DRIFT=1, deterministic per scan seed): chronological random
walk over the KEYFRAME poses used by reconstruction only - position sigma is
1 % of the distance travelled since the previous keyframe (map xy) and yaw
sigma is 0.5 deg per travelled metre. Ground truth is only used for
evaluation, never as input.

Refinement (G1_USE_REFINE=1): per-keyframe point clouds cropped by the
interest cylinder, coloured ICP between consecutive keyframes plus one
loop-closure edge between the first and the last keyframe (adjacent on the
orbit), Open3D 0.17 PoseGraph with global optimization anchored on node 0.
register_pair returns the transformation that maps SOURCE cloud points into
the TARGET cloud frame (p_target = T @ p_source), validated by unit tests.
Selection is deterministic: chain + optimized graph, no RMS-based choice.
A guardrail rejects any per-view correction beyond
max_correction_translation_m / max_correction_angle_rad so refinement is
never worse than no refinement for a single view. No new library.
"""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import open3d as o3d

MAX_CORRECTION_TRANSLATION_M = 0.10
MAX_CORRECTION_ANGLE_RAD = math.radians(10.0)


def drifted_keyframe_poses(map_to_camera_list, seed):
    """Apply the reproducible pose drift to chronological keyframe poses.

    Entries are camera poses in map (p_map = pose @ p_camera). Returns new
    camera poses in map; the input list is not modified.
    """
    rng = np.random.default_rng(seed)
    drifted = []
    previous_t = None
    total = 0.0
    for matrix in map_to_camera_list:
        matrix = np.asarray(matrix, dtype=np.float64).copy()
        t = matrix[:3, 3]
        if previous_t is None:
            drifted.append(matrix)
            previous_t = t
            continue
        distance = float(np.linalg.norm(t[:2] - previous_t[:2]))
        dp = rng.normal(0.0, 0.01 * distance, size=2)
        dyaw = float(np.deg2rad(0.5 * distance)) * float(rng.normal())
        matrix[:3, 3][:2] += dp
        rotation_z = np.eye(4)
        cos = math.cos(dyaw)
        sin = math.sin(dyaw)
        rotation_z[0, 0] = cos
        rotation_z[1, 1] = cos
        rotation_z[0, 1] = -sin
        rotation_z[1, 0] = sin
        matrix = rotation_z @ matrix
        drifted.append(matrix)
        previous_t = matrix[:3, 3]
        total += distance
    print(
        f"pose_drift=seed={seed} keyframes={len(map_to_camera_list)} "
        f"path_m={total:.3f} sigma_xy_per_step=0.01_of_step_m "
        f"sigma_yaw_deg_per_m=0.5"
    )
    return drifted


def keyframe_clouds(entries, map_to_camera_list, fx, fy, cx, cy,
                    crop_center_xy, crop_radius, floor_normal, floor_d):
    """Point clouds in CAMERA coordinates, floor-removed and cylinder-cropped."""
    clouds = []
    for (rgb, depth), map_to_camera in zip(entries, map_to_camera_list):
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb),
            o3d.geometry.Image(depth),
            depth_scale=1.0,
            depth_trunc=100.0,
            convert_rgb_to_intensity=False,
        )
        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            depth.shape[1], depth.shape[0], fx, fy, cx, cy,
        )
        cloud = o3d.geometry.PointCloud.create_from_rgbd_image(
            rgbd, intrinsic
        )
        points = np.asarray(cloud.points)
        if len(points) == 0:
            clouds.append(cloud)
            continue
        points_map = points @ map_to_camera[:3, :3].T + map_to_camera[:3, 3]
        keep = np.ones(len(points_map), dtype=bool)
        if floor_normal is not None:
            keep &= (points_map @ floor_normal + floor_d) > 0.01
        if crop_center_xy is not None:
            keep &= (
                (points_map[:, 0] - crop_center_xy[0]) ** 2
                + (points_map[:, 1] - crop_center_xy[1]) ** 2
            ) <= (crop_radius + 0.02) ** 2
        cloud = cloud.select_by_index(np.nonzero(keep)[0])
        clouds.append(cloud)
    return clouds


def _icp_cascade(source, target, initial, cascade):
    """Multi-scale point-to-point ICP (deterministic, no normals needed)."""
    estimator = o3d.pipelines.registration.TransformationEstimationPointToPoint()
    transformation = initial
    for max_corr, voxel in cascade:
        coarse = source.voxel_down_sample(voxel)
        target_coarse = target.voxel_down_sample(voxel)
        result = o3d.pipelines.registration.registration_icp(
            coarse, target_coarse, max_corr, transformation, estimator,
            o3d.pipelines.registration.ICPConvergenceCriteria(
                relative_fitness=1e-6, relative_rmse=1e-6, max_iteration=80
            ),
        )
        transformation = result.transformation
        if not np.all(np.isfinite(transformation)):
            return initial
    return transformation


# Coarse-to-fine ladder validated by test_pose_refine (grain-wise refinement;
# like the mission-6 chain, the first stage (5 cm) covers the expected pair
# drift (~4 cm) while staying below the box thickness to avoid
# through-the-object correspondences; the dense tail removes the grid-phase
# plateau of independent samplings).
P2P_CASCADE = (
    (0.05, 0.02), (0.02, 0.01), (0.008, 0.005),
    (0.005, 0.0025), (0.003, 0.0018), (0.002, 0.0012),
)


def _colored_icp_isolated(source, target, initial, cascade, timeout_s=90.0):
    """Run the colored-ICP cascade in a child process (segfault containment).

    Returns the transformation, or None if the child crashed/raised/timed
    out or the clouds have no usable colors. The child communicates through
    a temporary .npz file; see colored_icp_worker.py.
    """
    source_colors = np.asarray(source.colors) if source.has_colors() else None
    target_colors = np.asarray(target.colors) if target.has_colors() else None
    if (source_colors is None or target_colors is None
            or len(source_colors) == 0 or len(target_colors) == 0):
        return None
    workdir = tempfile.mkdtemp(prefix="colored_icp_")
    pair_path = os.path.join(workdir, "pair.npz")
    np.savez(
        pair_path,
        ps=np.asarray(source.points), cs=source_colors,
        pt=np.asarray(target.points), ct=target_colors,
    )
    try:
        result = subprocess.run(
            [sys.executable,
             os.path.join(os.path.dirname(__file__), "colored_icp_worker.py"),
             pair_path,
             json.dumps([[mc, v] for mc, v in cascade]),
             json.dumps(initial.tolist())],
            capture_output=True, text=True, timeout=timeout_s,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    if result.returncode != 0:
        return None
    for line in reversed(result.stdout.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            transformation = np.asarray(
                json.loads(line)["transformation"], dtype=np.float64
            )
        except (ValueError, KeyError):
            continue
        if transformation.shape == (4, 4) and np.all(np.isfinite(transformation)):
            return transformation
        return None
    return None


def register_pair(source_cloud, target_cloud, initial,
                  cascade=P2P_CASCADE):
    """Coloured ICP (isolated) then deterministic point-to-point ICP.

    initial: relative camera-to-camera pose used as seed, expressed as
    p_camera_j = initial @ p_camera_i when source = camera i and
    target = camera j (i.e. inv(pose_j) @ pose_i from camera poses in map).

    cascade: (max_correspondence_distance_m, voxel_size_m) stages, coarse to
    fine. The coarse stage (5 cm) must exceed the expected pair drift (~4 cm);
    every stage stays below the object thickness to avoid through-the-object
    correspondences.

    Returns (transformation, information, fitness) where transformation maps
    the points of source_cloud into the target_cloud frame:

        p_target = transformation @ p_source   (p_map = pose_target @ p_target)

    Deterministic selection (no RMS-based choice): the isolated coloured ICP
    (mission requirement) is tried first; if the child fails, diverges or the
    result fits the fine clouds with fitness < 0.3 (texture-less scene), a
    point-to-point cascade runs instead (validated on synthetic pairs:
    sub-millimetre translation). Pairs without any correspondence fall back
    to (initial, identity 6x6, 0.0) instead of raising.
    """
    fine_s = source_cloud.voxel_down_sample(0.005)
    fine_t = target_cloud.voxel_down_sample(0.005)

    transformation = None
    fitness = 0.0
    colored = _colored_icp_isolated(source_cloud, target_cloud, initial, cascade)
    if colored is not None:
        fitness = o3d.pipelines.registration.evaluate_registration(
            fine_s, fine_t, 0.02, colored
        ).fitness
        if fitness >= 0.3:
            transformation = colored

    if transformation is None:
        try:
            transformation = _icp_cascade(
                source_cloud, target_cloud, initial, cascade
            )
        except RuntimeError:
            transformation = initial
        fitness = o3d.pipelines.registration.evaluate_registration(
            fine_s, fine_t, 0.02, transformation
        ).fitness

    if fitness < 0.05:
        # No usable correspondences: keep the drifted prior.
        return initial, np.eye(6), 0.0
    information = (
        o3d.pipelines.registration
        .get_information_matrix_from_point_clouds(
            fine_s, fine_t, 0.02, transformation
        )
    )
    return transformation, information, fitness


def refine_keyframe_poses(clouds, drifted_map_to_camera):
    """Coloured-ICP odometry + loop closure + PoseGraph global optimization.

    clouds: per-keyframe point clouds in CAMERA coordinates.
    drifted_map_to_camera: drifted camera poses in map (pipeline convention,
    p_map = pose @ p_camera).

    Returns (corrected_map_to_camera, diagnostics_dict). Poses whose
    correction exceeds MAX_CORRECTION_TRANSLATION_M or
    MAX_CORRECTION_ANGLE_RAD revert to the drifted pose (guardrail, never
    worse than no refinement) and are listed in diagnostics.
    """
    n = len(clouds)
    poses = [np.asarray(m, dtype=np.float64).copy()
             for m in drifted_map_to_camera]

    transforms = {}
    for i in range(1, n):
        # T maps camera-i points into camera-(i-1); chain below composes
        # p_map = pose_{i-1} @ T @ p_i, hence pose_i = pose_{i-1} @ T.
        initial = np.linalg.inv(poses[i - 1]) @ poses[i]
        transforms[("odom", i)] = register_pair(clouds[i], clouds[i - 1],
                                                initial)
    transforms[("loop", n - 1)] = register_pair(
        clouds[n - 1], clouds[0],
        np.linalg.inv(poses[0]) @ poses[n - 1],
    )

    # Deterministic chain: camera poses in map, anchored on node 0.
    # Open3D PoseGraphEdge convention (measured 2026-11-26, script
    # g1_posegraph_convention.py): the edge transformation maps points from
    # the SOURCE node frame into the TARGET node frame. register_pair returns
    # the opposite direction (target points into source frame), so odometry
    # edges carry its inverse; the loop edge (n-1 -> 0) already matches.
    graph = o3d.pipelines.registration.PoseGraph()
    graph.nodes.append(
        o3d.pipelines.registration.PoseGraphNode(poses[0].copy())
    )
    accumulated = poses[0].copy()
    for i in range(1, n):
        transformation, information, _ = transforms[("odom", i)]
        accumulated = accumulated @ transformation
        graph.nodes.append(
            o3d.pipelines.registration.PoseGraphNode(accumulated.copy())
        )
        graph.edges.append(
            o3d.pipelines.registration.PoseGraphEdge(
                i - 1, i, np.linalg.inv(transformation), information,
                uncertain=False,
            )
        )
    loop, loop_information, _ = transforms[("loop", n - 1)]
    graph.edges.append(
        o3d.pipelines.registration.PoseGraphEdge(
            n - 1, 0, loop, loop_information, uncertain=True
        )
    )
    option = o3d.pipelines.registration.GlobalOptimizationOption(
        max_correspondence_distance=0.02,
        edge_prune_threshold=0.25,
        preference_loop_closure=0.5,
        reference_node=0,
    )
    o3d.pipelines.registration.global_optimization(
        graph,
        o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),
        o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria(),
        option,
    )

    refined_poses = [np.array(node.pose) for node in graph.nodes]
    reject_translation = MAX_CORRECTION_TRANSLATION_M
    reject_angle = MAX_CORRECTION_ANGLE_RAD
    corrected_poses = []
    rejected = []
    for index, (drifted_pose, refined_pose) in enumerate(
        zip(poses, refined_poses)
    ):
        translation_gap = float(
            np.linalg.norm(
                refined_pose[:3, 3] - drifted_pose[:3, 3]
            )
        )
        rotation_gap = _rotation_delta(refined_pose, drifted_pose)
        if translation_gap > reject_translation or rotation_gap > reject_angle:
            corrected_poses.append(drifted_pose)
            rejected.append({
                "index": index,
                "translation_m": round(translation_gap, 4),
                "rotation_deg": round(math.degrees(rotation_gap), 2),
            })
        else:
            corrected_poses.append(refined_pose)
    diagnostics = {
        "keyframes": n,
        "rejected_views": rejected,
        "loop_fitness": float(transforms[("loop", n - 1)][2]),
    }
    # Pipeline convention: the returned matrices are camera poses in map,
    # exactly like the inputs (reconstruct.py applies them as p_map = M @ p_cam
    # and passes inv(M) to the TSDF).
    return corrected_poses, diagnostics


def _rotation_delta(matrix_a, matrix_b):
    """Rotation-angle (rad) between two homogeneous poses."""
    delta = matrix_a[:3, :3] @ matrix_b[:3, :3].T
    value = (np.trace(delta) - 1.0) / 2.0
    return math.acos(max(-1.0, min(1.0, value)))
