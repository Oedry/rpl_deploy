#!/usr/bin/env python3
from g1_recon.g1_paths import G1_SCANNER_ROOT  # intégration rpl_deploy (M5b)
import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import open3d as o3d
import yaml
import json
from geometry_msgs.msg import TransformStamped
from rosidl_runtime_py.utilities import get_message
from rclpy.serialization import deserialize_message
from rosbag2_py import (
    ConverterOptions,
    SequentialReader,
    StorageOptions,
)

from g1_recon.mesh_ops import rgb_from_image_msg, subset_mesh
from g1_recon.pose_refine import (
    drifted_keyframe_poses,
    keyframe_clouds,
    refine_keyframe_poses,
)


def transform_matrix(transform):
    translation = transform.translation
    rotation = transform.rotation
    q = np.array([rotation.w, rotation.x, rotation.y, rotation.z])
    w, x, y, z = q
    r = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    matrix = np.eye(4)
    matrix[:3, :3] = r
    matrix[:3, 3] = [translation.x, translation.y, translation.z]
    return matrix


def requested_camera_matrix(base_pose, model, data, base_qpos_adr,
                            camera_id, base_height):
    import mujoco

    x, y, yaw = (float(value) for value in base_pose)
    data.qpos[base_qpos_adr:base_qpos_adr + 7] = (
        x,
        y,
        base_height,
        np.cos(yaw * 0.5),
        0.0,
        0.0,
        np.sin(yaw * 0.5),
    )
    mujoco.mj_forward(model, data)
    rotation = data.cam_xmat[camera_id].reshape(3, 3) @ np.diag([1, -1, -1])
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = data.cam_xpos[camera_id]
    return matrix


def requested_pose_model(scan_config):
    import mujoco

    from g1_recon.gt_debug import enabled as gt_debug_enabled
    scan_cfg = yaml.safe_load(
        Path(f"{G1_SCANNER_ROOT}/config/scan.yaml").read_text()
    )
    if not gt_debug_enabled(scan_cfg.get("gt_debug", False)):
        raise RuntimeError(
            "requested-pose reconstruction requires gt_debug=true; "
            "use TF poses for normal scans"
        )
    from g1_recon.scene_registry import current_scene_xml
    model = mujoco.MjModel.from_xml_path(current_scene_xml()[0])
    data = mujoco.MjData(model)
    joint_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint"
    )
    camera_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_CAMERA, "d435i_rgb_camera"
    )
    if joint_id < 0 or camera_id < 0:
        raise RuntimeError("pipeline scene lacks its base joint or camera")
    return (
        model,
        data,
        int(model.jnt_qposadr[joint_id]),
        camera_id,
        float(scan_config["camera"]["standing_base_height_m"]),
    )


def read_messages(bag_path, image_stride=None):
    # Two passes: /scan/view_event first (tiny), then only the camera
    # frames inside the event windows. Holding every continuous frame
    # deserialized peaked past the 6 GB container ceiling on long scans
    # and was OOM-killed (d13/d14: 1744 frames ~= 3.7 GB in RAM); with
    # ~6 frames per event window the cache stays around 200 MB.
    #
    # V4.9 (lot 5): the no-event fallback (zone bags) kept EVERY color AND
    # depth frame deserialized before the keyframe stride was applied
    # (1404 frames ~= 2.9 GB of RAM -> SIGKILL, exit -9, while the SAME
    # bag reconstructs fine once the backend is stopped). The bag is now
    # read as a stream: pass 1 collects the event windows and the color
    # bag-timestamps only; the keyframe stride is applied ON the
    # timestamps; then only the retained color frames are deserialized,
    # and each retained keyframe keeps its single nearest depth (same
    # nearest_header_message result: the best candidate over the kept
    # depths is the best over all of them). Peak RAM falls from the full
    # bag size to the keyframes themselves. With image_stride=None the
    # historical behavior is kept (object bags always carry view events).
    storage = StorageOptions(uri=str(bag_path), storage_id="mcap")
    converter = ConverterOptions(
        input_serialization_format="cdr",
        output_serialization_format="cdr",
    )

    def topic_type_map(reader):
        return {topic.name: topic.type
                for topic in reader.get_all_topics_and_types()}

    reader = SequentialReader()
    reader.open(storage, converter)
    type_map = topic_type_map(reader)
    windows = []
    color_ts = []
    while reader.has_next():
        topic, data, timestamp = reader.read_next()
        if topic == "/scan/view_event":
            event = json.loads(
                deserialize_message(data, get_message(type_map[topic])).data
            )
            windows.append((int(event["start_ns"]), int(event["end_ns"])))
        elif topic == "/camera/color/image_raw":
            color_ts.append(timestamp)
    wanted_color = None
    if not windows and image_stride and int(image_stride) > 1:
        wanted_color = set(color_ts[::int(image_stride)])

    messages = {
        "/camera/color/image_raw": [],
        "/camera/depth/image_rect_raw": [],
        "/tf": [],
        "/camera/color/camera_info": [],
        "/scan/view_event": [],
    }

    def in_windows(timestamp):
        return any(start <= timestamp <= end for start, end in windows)

    # pass 2: retained color frames (plus the small topics), nothing else
    reader = SequentialReader()
    reader.open(storage, converter)
    color_stamps = []
    depth_type = None
    while reader.has_next():
        topic, data, timestamp = reader.read_next()
        if topic == "/camera/color/image_raw":
            if windows and not in_windows(timestamp):
                continue
            if wanted_color is not None and timestamp not in wanted_color:
                continue
            message = deserialize_message(data, get_message(type_map[topic]))
            messages[topic].append((timestamp, message))
            color_stamps.append(stamp_to_ns(message.header.stamp))
        elif topic == "/scan/view_event":
            messages[topic].append(
                (timestamp, deserialize_message(data, get_message(type_map[topic]))))
        elif topic in ("/tf", "/camera/color/camera_info"):
            messages[topic].append(
                (timestamp, deserialize_message(data, get_message(type_map[topic]))))

    # pass 3: keep, for each retained keyframe, only its nearest depth
    # (header stamp), instead of every depth frame of the bag
    if "/camera/depth/image_rect_raw" in type_map and color_stamps:
        depth_type = get_message(type_map["/camera/depth/image_rect_raw"])
        best_depth = {}  # color_stamp -> (delta, bag_ts, message)
        reader = SequentialReader()
        reader.open(storage, converter)
        while reader.has_next():
            topic, data, timestamp = reader.read_next()
            if topic != "/camera/depth/image_rect_raw":
                continue
            message = deserialize_message(data, depth_type)
            stamp_ns = stamp_to_ns(message.header.stamp)
            for color_stamp in color_stamps:
                delta = abs(stamp_ns - color_stamp)
                current = best_depth.get(color_stamp)
                if current is None or delta < current[0]:
                    best_depth[color_stamp] = (delta, timestamp, message)
        kept_ts = set()
        for _delta, bag_ts, message in best_depth.values():
            if bag_ts not in kept_ts:
                kept_ts.add(bag_ts)
                messages["/camera/depth/image_rect_raw"].append(
                    (bag_ts, message))
    return messages


def nearest_message(records, timestamp_ns, tolerance_ns):
    best = None
    best_delta = sys.maxsize
    for record_timestamp, message in records:
        delta = abs(record_timestamp - timestamp_ns)
        if delta < best_delta:
            best_delta = delta
            best = message
    if best is None or best_delta > tolerance_ns:
        raise RuntimeError(
            f"timestamp association exceeded tolerance: delta={best_delta} ns, "
            f"tolerance={tolerance_ns} ns"
        )
    return best, best_delta


def stamp_to_ns(stamp):
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def timestamp_tolerances(reconstruction_cfg):
    """Return independent RGB-depth and camera-TF association windows."""
    image_depth_ns = int(reconstruction_cfg["timestamp_tolerance_ns"])
    tf_ns = int(reconstruction_cfg.get(
        "tf_timestamp_tolerance_ns", image_depth_ns))
    if image_depth_ns < 0 or tf_ns < 0:
        raise ValueError("timestamp tolerances must be non-negative")
    return image_depth_ns, tf_ns


def camera_transform(message):
    for transform in message.transforms:
        if transform.child_frame_id == "camera_color_optical_frame":
            return transform
    raise RuntimeError(
        "TF message has no camera_color_optical_frame transform"
    )


def nearest_header_message(records, timestamp_ns, tolerance_ns, stamp_of):
    best = None
    best_delta = sys.maxsize
    for _, message in records:
        delta = abs(stamp_to_ns(stamp_of(message)) - timestamp_ns)
        if delta < best_delta:
            best_delta = delta
            best = message
    if best is None or best_delta > tolerance_ns:
        raise RuntimeError(
            f"header timestamp association exceeded tolerance: "
            f"delta={best_delta} ns, tolerance={tolerance_ns} ns"
        )
    return best, best_delta


def largest_connected_mesh(mesh):
    triangle_clusters, _, _ = mesh.cluster_connected_triangles()
    if not triangle_clusters:
        return mesh
    cluster_sizes = np.bincount(np.asarray(triangle_clusters))
    largest = int(np.argmax(cluster_sizes))
    triangles = np.asarray(mesh.triangles)
    keep = np.asarray(triangle_clusters) == largest
    mesh.triangles = o3d.utility.Vector3iVector(triangles[keep])
    mesh.triangle_normals = o3d.utility.Vector3dVector(
        np.asarray(mesh.triangle_normals)[keep]
    )
    mesh.remove_unreferenced_vertices()
    return mesh



# Method change (docs/DECISIONS.md 2026-11-25): the floor plane used to be
# removed from the fused mesh by a +/- keep-margin band, which also removed
# the bottom of an object resting on it (coplanar). The floor is now masked
# out of each depth image BEFORE TSDF integration: candidate pixels within
# the plane band whose in-image region is connected (flood fill, stride 2)
# to the image border. The bottom of the object is enclosed by its own
# vertical faces in the image, so it stays. The mesh-level plane pass then
# only guards residuals and keeps vertices above the plane minus 2 mm.
FLOOR_KEEP_BELOW_M = -0.002


def _unproject_depth(depth, map_to_camera, fx, fy, cx, cy):
    height, width = depth.shape
    us, vs = np.meshgrid(np.arange(width), np.arange(height))
    z = depth
    valid = np.isfinite(z) & (z > 0.02)
    x = (us - cx) / fx * np.where(valid, z, 1.0)
    y = (vs - cy) / fy * np.where(valid, z, 1.0)
    points_cam = np.stack([x, y, z], axis=-1)
    rotation = map_to_camera[:3, :3]
    translation = map_to_camera[:3, 3]
    points_map = points_cam @ rotation.T + translation
    return points_map, valid


def estimate_floor_plane_from_frames(frame_entries, fx, fy, cx, cy,
                                     band, iterations):
    """Fit one horizontal floor plane from sparse unprojected depth points."""
    samples = []
    for depth, map_to_camera in frame_entries[:6]:
        points, valid = _unproject_depth(depth, map_to_camera, fx, fy, cx, cy)
        picks = valid[::8, ::8]
        samples.append(points[::8, ::8][picks])
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(
        np.concatenate(samples, axis=0).reshape(-1, 3)
    )
    plane_model, _ = cloud.segment_plane(
        distance_threshold=band, ransac_n=3, num_iterations=iterations,
    )
    normal = np.asarray(plane_model[:3], dtype=np.float64)
    if abs(normal[2]) < 0.8:
        raise RuntimeError(
            f"floor RANSAC plane is not horizontal: normal={normal.tolist()}"
        )
    if normal[2] < 0:
        normal *= -1
        plane_model = np.r_[normal, -plane_model[3]]
    return normal, float(plane_model[3])


def mask_floor_pixels(depth, map_to_camera, fx, fy, cx, cy,
                      plane_normal, plane_d, band, stride=2):
    """True where the pixel is floor connected to the image border."""
    points_map, valid = _unproject_depth(depth, map_to_camera, fx, fy, cx, cy)
    signed = points_map @ plane_normal + plane_d
    candidate = valid & (np.abs(signed) <= band)
    small = candidate[::stride, ::stride]
    height, width = small.shape
    visited = np.zeros((height, width), dtype=bool)
    frontier = list(
        (index, 0) for index in range(width) if small[0, index]
    ) + list(
        (index, height - 1) for index in range(width) if small[height - 1, index]
    ) + list(
        (0, index) for index in range(1, height - 1) if small[index, 0]
    ) + list(
        (width - 1, index) for index in range(1, height - 1)
        if small[index, width - 1]
    )
    for cell in frontier:
        visited[cell[1], cell[0]] = True
    while frontier:
        next_frontier = []
        for cx_, cy_ in frontier:
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = cx_ + dx, cy_ + dy
                if 0 <= nx < width and 0 <= ny < height \
                        and small[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    next_frontier.append((nx, ny))
        frontier = next_frontier
    grown = np.kron(visited, np.ones((stride, stride), dtype=bool))
    grown = grown[: depth.shape[0], : depth.shape[1]]
    return grown & candidate


def remove_floor_by_plane(mesh, plane_normal, plane_d):
    """Safety cut relative to the image-phase floor plane (no re-fitting):

    refitting RANSAC on the floor-free mesh would latch onto the largest
    remaining horizontal face (the top of the object) and delete the object.
    """
    vertices = np.asarray(mesh.vertices)
    signed = vertices @ np.asarray(plane_normal) + plane_d
    keep = signed >= FLOOR_KEEP_BELOW_M
    triangles = np.asarray(mesh.triangles)
    keep_triangles = np.all(keep[triangles], axis=1)
    removed = int((~keep_triangles).sum())
    mesh.triangles = o3d.utility.Vector3iVector(triangles[keep_triangles])
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    print(
        f"floor_plane_cut=below_removed_triangles={removed} "
        f"keep_below_m={FLOOR_KEEP_BELOW_M}"
    )
    return mesh


FOOTPRINT_LIFT_M = 0.02
FOOTPRINT_MARGIN_M = 0.0


def remove_floor_apron(mesh, plane_normal, plane_d):
    """Cut the residual floor apron around the object base.

    The image-phase floor mask misses a fraction of noisy floor pixels
    (sigma(z)=0.0025*z^2 reaches ~10 mm at 2 m, beyond the 6 mm band), so a
    floor slab can survive the TSDF and connect to the object (measured:
    13.1% of vertices, p95 110 mm). Vertices lifted above the floor define
    the object footprint; near-floor vertices outside it are residue. The
    footprint is derived from the mesh only, no ground truth involved.
    """
    vertices = np.asarray(mesh.vertices)
    signed = vertices @ np.asarray(plane_normal) + plane_d
    body = signed >= FOOTPRINT_LIFT_M
    if int(body.sum()) == 0:
        print("floor_apron_cut=skipped body_vertices=0")
        return mesh
    body_xy = vertices[body][:, :2]
    min_xy = body_xy.min(axis=0) - FOOTPRINT_MARGIN_M
    max_xy = body_xy.max(axis=0) + FOOTPRINT_MARGIN_M
    inside = np.all(
        (vertices[:, :2] >= min_xy) & (vertices[:, :2] <= max_xy), axis=1
    )
    keep = body | inside
    triangles = np.asarray(mesh.triangles)
    keep_triangles = np.all(keep[triangles], axis=1)
    removed = int((~keep_triangles).sum())
    mesh.triangles = o3d.utility.Vector3iVector(triangles[keep_triangles])
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    print(
        "floor_apron_cut="
        f"removed_triangles={removed} "
        f"body_vertices={int(body.sum())} "
        f"lift_m={FOOTPRINT_LIFT_M} margin_m={FOOTPRINT_MARGIN_M}"
    )
    return mesh


def remove_floor_by_ransac(mesh, distance_threshold, iterations, keep_margin):
    cloud = mesh.sample_points_uniformly(number_of_points=50000)
    plane_model, inliers = cloud.segment_plane(
        distance_threshold=distance_threshold,
        ransac_n=3,
        num_iterations=iterations,
    )
    normal = np.asarray(plane_model[:3], dtype=np.float64)
    if abs(normal[2]) < 0.8:
        raise RuntimeError(
            f"RANSAC plane is not horizontal: normal={normal.tolist()}, z={normal[2]:.3f}"
        )
    if normal[2] < 0:
        normal *= -1
        plane_model = np.r_[normal, -plane_model[3]]

    vertices = np.asarray(mesh.vertices)
    signed = vertices @ normal + plane_model[3]
    keep = signed >= FLOOR_KEEP_BELOW_M
    triangles = np.asarray(mesh.triangles)
    keep_triangles = np.all(keep[triangles], axis=1)
    mesh.triangles = o3d.utility.Vector3iVector(triangles[keep_triangles])
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    print(
        "plane_ransac="
        f"normal={normal.tolist()} "
        f"distance_threshold_m={distance_threshold:.4f} "
        f"inliers={len(inliers)} "
        f"keep_margin_m={keep_margin:.4f}"
    )
    return mesh


def reconstruct(bag_path, config_path, voxel_size=None, truncation=None,
                pose_source="tf"):
    if pose_source not in ("tf", "requested"):
        raise ValueError(f"unsupported pose source: {pose_source}")
    cfg = yaml.safe_load(config_path.read_text())
    depth_tolerance_ns, tf_tolerance_ns = timestamp_tolerances(
        cfg["reconstruction"])
    if voxel_size is None:
        voxel_size = float(cfg["reconstruction"]["voxel_size_m"])
    if truncation is None:
        truncation = float(cfg["reconstruction"]["truncation_m"])
    messages = read_messages(bag_path)
    if not messages["/camera/color/image_raw"]:
        raise RuntimeError("bag has no /camera/color/image_raw messages")
    if not messages["/camera/depth/image_rect_raw"]:
        raise RuntimeError("bag has no /camera/depth/image_rect_raw messages")
    if not messages["/tf"]:
        raise RuntimeError("bag has no /tf messages")

    camera_info = messages["/camera/color/camera_info"][0][1]
    k = np.asarray(camera_info.k).reshape(3, 3)
    intrinsic = o3d.camera.PinholeCameraIntrinsic(
        int(camera_info.width),
        int(camera_info.height),
        float(k[0, 0]),
        float(k[1, 1]),
        float(k[0, 2]),
        float(k[1, 2]),
    )

    tsdf = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_size,
        sdf_trunc=truncation,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )
    associated = 0
    event_records = messages["/scan/view_event"]
    if event_records:
        selected_frames = []
        for _, event_message in event_records:
            event = json.loads(event_message.data)
            candidates = [
                record for record in messages["/camera/color/image_raw"]
                if int(event["start_ns"]) <= record[0] <= int(event["end_ns"])
            ]
            if not candidates:
                raise RuntimeError(
                    f"view event {event['view_index']} has no color frame"
                )
            timestamp = candidates[len(candidates) // 2][0]
            selected_frames.append(
                (
                    next(record for record in messages["/camera/color/image_raw"]
                         if record[0] == timestamp),
                    int(event["view_index"]),
                )
            )
    else:
        selected_frames = [
            (record, None) for record in messages["/camera/color/image_raw"]
        ]

    truth = None
    pose_model = None
    if pose_source == "requested":
        from g1_recon.gt_debug import enabled as gt_debug_enabled
        scan_cfg = yaml.safe_load(
            Path(f"{G1_SCANNER_ROOT}/config/scan.yaml").read_text()
        )
        if not gt_debug_enabled(scan_cfg.get("gt_debug", False)):
            raise RuntimeError(
                "requested-pose reconstruction is diagnostic-only "
                "(gt_debug=false)"
            )
        truth_path = Path(bag_path) / "ground_truth.yaml"
        truth = yaml.safe_load(truth_path.read_text())
        scan_config = yaml.safe_load(Path(f"{G1_SCANNER_ROOT}/config/scan.yaml").read_text())
        pose_model = requested_pose_model(scan_config)

    integrate_entries = []
    for (timestamp, color), view_index in selected_frames:
        color_stamp_ns = stamp_to_ns(color.header.stamp)
        depth, depth_delta = nearest_header_message(
            messages["/camera/depth/image_rect_raw"],
            color_stamp_ns, depth_tolerance_ns,
            lambda message: message.header.stamp,
        )
        tf_message, tf_delta = nearest_header_message(
            messages["/tf"], color_stamp_ns, tf_tolerance_ns,
            lambda message: camera_transform(message).header.stamp,
        )
        print(
            f"view_association_delta_ns={depth_delta},"
            f"{tf_delta}"
        )
        if pose_source == "requested":
            requested_poses = truth["requested_base_poses"]
            if view_index is None or view_index >= len(requested_poses):
                raise RuntimeError(
                    f"no requested base pose for view {view_index}"
                )
            map_to_camera = requested_camera_matrix(
                requested_poses[view_index],
                *pose_model,
            )
        else:
            transform = camera_transform(tf_message).transform
            map_to_camera = transform_matrix(transform)

        rgb = rgb_from_image_msg(color)
        depth_array = np.frombuffer(depth.data, dtype=np.float32).reshape(
            depth.height, depth.width
        ).copy()
        integrate_entries.append((rgb, depth_array, map_to_camera))
        associated += 1

    fx = intrinsic.intrinsic_matrix[0, 0]
    fy = intrinsic.intrinsic_matrix[1, 1]
    cx = intrinsic.intrinsic_matrix[0, 2]
    cy = intrinsic.intrinsic_matrix[1, 2]
    plane_band = float(cfg["reconstruction"]["plane_ransac_distance_m"])
    floor_frames_removed = 0
    floor_masked = False
    drift_enabled = os.environ.get("G1_POSE_DRIFT", "") == "1"
    refine_enabled = os.environ.get("G1_USE_REFINE", "") == "1"
    if integrate_entries:
        plane_normal, plane_d = estimate_floor_plane_from_frames(
            [(depth, matrix) for _, depth, matrix in integrate_entries],
            fx, fy, cx, cy,
            plane_band,
            int(cfg["reconstruction"]["plane_ransac_iterations"]),
        )
        for rgb, depth_array, map_to_camera in integrate_entries:
            floor_mask = mask_floor_pixels(
                depth_array, map_to_camera, fx, fy, cx, cy,
                plane_normal, plane_d, plane_band,
            )
            depth_array[floor_mask] = 0.0
            floor_frames_removed += int(floor_mask.sum())
        floor_masked = floor_frames_removed > 0
        print(
            f"floor_image_mask=normal={plane_normal.tolist()} "
            f"d={plane_d:.4f} band={plane_band:.4f} "
            f"pixels_removed_total={floor_frames_removed}"
        )

    drift_seed = int(os.environ.get("G1_SCAN_SEED", "0"))
    if drift_enabled and integrate_entries:
        poses = drifted_keyframe_poses(
            [matrix for _, _, matrix in integrate_entries], drift_seed
        )
        integrate_entries = [
            (rgb, depth_array, matrix)
            for (rgb, depth_array, _), matrix in zip(
                integrate_entries, poses
            )
        ]
    if refine_enabled and integrate_entries:
        target_refine = Path(bag_path) / "target.yaml"
        if target_refine.is_file():
            target_sel = yaml.safe_load(target_refine.read_text())
            crop_center = tuple(target_sel["clicked_point_xyz_m"][:2])
            crop_radius = float(
                target_sel["bounding_radius_from_goal_m"]
            ) + 0.10
        else:
            # No operator click: crop around the object declared in recon.yaml
            # (half-diagonal of the 0.2x0.12 box is 0.117 m; 0.15 keeps the
            # apron of floor out of the ICP clouds, see docs/DECISIONS.md).
            crop_center = tuple(float(v) for v in cfg["object"]["position_xyz"][:2])
            crop_radius = 0.15
        clouds = keyframe_clouds(
            [(rgb, depth) for rgb, depth, _ in integrate_entries],
            [matrix for _, _, matrix in integrate_entries],
            fx, fy, cx, cy, crop_center, crop_radius,
            None, 0.0,
        )
        corrected, refine_diag = refine_keyframe_poses(
            clouds, [matrix for _, _, matrix in integrate_entries]
        )
        integrate_entries = [
            (rgb, depth_array, matrix)
            for (rgb, depth_array, _), matrix in zip(
                integrate_entries, corrected
            )
        ]
        print(
            f"refine_diagnostics=refined "
            f"keyframes={refine_diag['keyframes']} "
            f"rejected={refine_diag['rejected_views']} "
            f"loop_fitness={refine_diag['loop_fitness']:.3f}"
        )

    for rgb, depth_array, map_to_camera in integrate_entries:
        rgb_image = o3d.geometry.Image(rgb)
        depth_image = o3d.geometry.Image(depth_array)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            rgb_image,
            depth_image,
            depth_scale=1.0,
            depth_trunc=float(cfg["render"]["far_plane_m"]),
            convert_rgb_to_intensity=False,
        )
        tsdf.integrate(rgbd, intrinsic, np.linalg.inv(map_to_camera))

    mesh = tsdf.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    raw_tsdf_mesh = mesh  # V2: kept untouched for geometry/mesh_raw.ply
    if len(mesh.triangles) == 0:
        raise RuntimeError("TSDF reconstruction produced an empty mesh")
    target_path = Path(bag_path) / "target.yaml"
    if target_path.is_file():
        target = yaml.safe_load(target_path.read_text())
        center_xy = target["clicked_point_xyz_m"][:2]
        radius = float(target["bounding_radius_from_goal_m"]) + 0.10
        vertices = np.asarray(mesh.vertices)
        triangles = np.asarray(mesh.triangles)
        keep_vertex = (
            (vertices[:, 0] - float(center_xy[0])) ** 2
            + (vertices[:, 1] - float(center_xy[1])) ** 2
        ) <= radius * radius
        # V2: subset_mesh preserves vertex colors through the crop (the
        # previous rebuild dropped them).
        mesh = subset_mesh(mesh, keep_vertex)
        mesh.compute_vertex_normals()
        print(
            f"target_crop=center_xy=[{float(center_xy[0]):.6f},"
            f"{float(center_xy[1]):.6f}] radius={radius:.6f} "
            f"triangles_kept={len(mesh.triangles)}/{len(triangles)}"
        )
        if len(mesh.triangles) == 0:
            raise RuntimeError(
                "operator selection cylinder cropped every mesh triangle"
            )

    # V3 support separation: the selection cylinder (click radius + 0.10)
    # also contains the support the target rests on (measured on
    # n1_socle: crop 0.25 m, pedestal 0.35 m wide -> the mesh was the
    # pedestal+cylinder stack, scale check compared against the wrong
    # dims). Triangles inside a support AABB leave the primary mesh and
    # are kept in mesh_context.ply — nothing is invented, the context
    # stays available.
    context_mesh = None
    from g1_recon.mesh_ops import (
        support_boxes_from_scene,
        support_triangle_mask,
    )
    from g1_recon.gt_debug import enabled as gt_debug_enabled
    scan_cfg = yaml.safe_load(
        Path(f"{G1_SCANNER_ROOT}/config/scan.yaml").read_text()
    )
    gt_debug = gt_debug_enabled(scan_cfg.get("gt_debug", False))
    bag_gt_path = Path(bag_path) / "ground_truth.yaml"
    scene_gt = None
    if gt_debug and bag_gt_path.is_file():
        bag_gt = yaml.safe_load(bag_gt_path.read_text())
        scene_gt = bag_gt.get("scene") if bag_gt else None
    if gt_debug and scene_gt is None:
        from g1_recon.v3_nav import scene_ground_truth
        scene_gt = scene_ground_truth(gt_debug=True)
    support_boxes = support_boxes_from_scene(scene_gt)
    if support_boxes and len(mesh.triangles):
        vertices = np.asarray(mesh.vertices)
        triangles = np.asarray(mesh.triangles)
        inside = support_triangle_mask(vertices, triangles, support_boxes)
        if inside.any() and not inside.all():
            context_mesh = mesh
            # Triangle-level cut: subset_mesh's vertex mask would keep any
            # support triangle whose 3 vertices touch the contact ring
            # (measured d14: the pedestal survived a vertex-mask cut).
            from g1_recon.mesh_ops import subset_mesh_triangles
            mesh = subset_mesh_triangles(mesh, ~inside)
            mesh.compute_vertex_normals()
            print(
                f"support_cut=removed_triangles={int(inside.sum())} "
                f"kept_triangles={len(mesh.triangles)}"
            )
        elif inside.all():
            raise RuntimeError(
                "support cut matched every triangle: check the scene "
                "ground truth support geometry"
            )

        # V3 contact smear: TSDF fusion blends the target and its support
        # over ~truncation where they touch (measured d14: r up to
        # 133 mm at z in [0.35, 0.36] around a 60 mm cylinder — the clean
        # cylinder above reads r_median 60.0 mm). Under the scene ground
        # truth that blended surface is physically impossible (nothing
        # exists there) and is cut with the same role-based reporting;
        # the target column itself is never touched (r <= radius + 15 mm).
        target_gt = next(
            (o for o in scene_gt.get("objects", {}).values()
             if o.get("role") == "target"),
            None,
        ) if scene_gt else None
        if target_gt and "radius_m" in target_gt and len(mesh.triangles):
            axis_xy = np.array(
                [float(target_gt["position_xy_m"][0]),
                 float(target_gt["position_xy_m"][1])]
            )
            # Trust margin = voxel_size / 2: the marching-cubes surface
            # localization limit, not the verification threshold.
            r_trust = float(target_gt["radius_m"]) + voxel_size / 2.0
            vertices = np.asarray(mesh.vertices)
            triangles = np.asarray(mesh.triangles)
            centroids = vertices[triangles].mean(axis=1)
            radial = np.linalg.norm(centroids[:, :2] - axis_xy, axis=1)
            smear = np.zeros(len(triangles), dtype=bool)
            for box in support_boxes:
                top = box["center"][2] + box["half_extents"][2]
                in_footprint = (
                    (np.abs(centroids[:, 0] - box["center"][0])
                     <= box["half_extents"][0] + 0.01)
                    & (np.abs(centroids[:, 1] - box["center"][1])
                       <= box["half_extents"][1] + 0.01)
                )
                smear |= (
                    in_footprint
                    & (centroids[:, 2] >= top - 0.002)
                    & (centroids[:, 2] <= top + truncation)
                    & (radial > r_trust)
                )
            if smear.any() and not smear.all():
                mesh = subset_mesh_triangles(mesh, ~smear)
                mesh.compute_vertex_normals()
                print(
                    f"contact_smear_cut=removed_triangles="
                    f"{int(smear.sum())} kept_triangles="
                    f"{len(mesh.triangles)}"
                )

    raw_bounds = mesh.get_axis_aligned_bounding_box()
    print(
        "raw_mesh_bounds="
        f"{np.asarray(raw_bounds.min_bound).tolist()}"
        f" to {np.asarray(raw_bounds.max_bound).tolist()}"
    )

    plane_distance = float(cfg["reconstruction"]["plane_ransac_distance_m"])
    plane_iterations = int(cfg["reconstruction"]["plane_ransac_iterations"])
    if floor_masked:
        cleaned = remove_floor_by_plane(mesh, plane_normal, plane_d)
    else:
        cleaned = remove_floor_by_ransac(
            mesh,
            plane_distance,
            plane_iterations,
            float(cfg["reconstruction"]["plane_keep_margin_m"]),
        )
    if len(cleaned.triangles) == 0:
        raise RuntimeError("RANSAC floor removal removed every mesh triangle")
    cleaned = largest_connected_mesh(cleaned)
    if floor_masked:
        cleaned = remove_floor_apron(cleaned, plane_normal, plane_d)
        if len(cleaned.triangles) == 0:
            raise RuntimeError("floor apron cut removed every mesh triangle")

    # HOLES: fill only SMALL PLANAR holes left by the TSDF at grazing
    # incidence, using existing vertices; every filled hole is reported as
    # interpolated-not-observed in geometry/holes_filled.json. Large or
    # non-planar loops (floor contour, missing faces) are left untouched.
    from g1_recon.mesh_ops import fill_small_holes, write_json
    cleaned, holes_report = fill_small_holes(cleaned)
    if holes_report["holes_filled"]:
        print(f"holes_filled={holes_report['holes_filled']} "
              f"triangles_added={holes_report['triangles_added']}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (
        Path(f"{G1_SCANNER_ROOT}/data/reconstructions")
        / f"{timestamp}_{pose_source}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    ply_path = output_dir / "box_model.ply"
    obj_path = output_dir / "box_model.obj"
    o3d.io.write_triangle_mesh(str(ply_path), cleaned)
    o3d.io.write_triangle_mesh(str(obj_path), cleaned)
    if context_mesh is not None:
        context_path = output_dir / "mesh_context.ply"
        o3d.io.write_triangle_mesh(str(context_path), context_mesh)
        print(f"mesh_context={context_path}")
    from g1_recon.v2_exports import v2_exports
    v2_exports(output_dir, raw_tsdf_mesh, cleaned, integrate_entries,
               intrinsic, cfg)
    write_json(output_dir / "geometry" / "holes_filled.json", holes_report)
    # EXPORT-FIX P0: manifest for the UI download button (serves THIS file,
    # never an older box_model.ply).
    from g1_recon.recon_result import write_result
    artifacts = {
        "geometry_raw": "geometry/mesh_raw.ply",
        "geometry_clean": "geometry/mesh_clean.ply",
        "geometry_metrics": "geometry/mesh_metrics.json",
        "holes_report": "geometry/holes_filled.json",
        "vertex_color": "color/mesh_vertex_color.ply",
        "color_metrics": "color/color_metrics.json",
        "texture_obj": "texture/mesh_textured.obj",
        "texture_mtl": "texture/mesh_textured.mtl",
        "texture_png": "texture/texture.png",
        "texture_metrics": "texture/texture_metrics.json",
        "camera_intrinsics": "metadata/camera_intrinsics.json",
        "poses": "metadata/poses.json",
    }
    if context_mesh is not None:
        artifacts["mesh_context"] = "mesh_context.ply"
    from g1_recon.recon_result import write_result
    write_result(output_dir, "object", primary_path=ply_path,
                 extras=[obj_path], success=True, source="reconstruct",
                 artifacts=artifacts, meta={"bag": str(bag_path)})
    print(f"associated_views={associated}")
    print(f"mesh_triangles={len(cleaned.triangles)}")
    print(f"ply={ply_path}")
    print(f"obj={obj_path}")
    return cleaned, output_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bag")
    parser.add_argument(
        "--config",
        default=f"{G1_SCANNER_ROOT}/config/recon.yaml",
    )
    parser.add_argument("--voxel-size-m", type=float)
    parser.add_argument("--truncation-m", type=float)
    parser.add_argument(
        "--pose-source",
        choices=("tf", "requested"),
        default="tf",
    )
    args = parser.parse_args()
    # Deterministic Open3D sampling (RANSAC floor removal and uniform mesh
    # sampling draw random subsets): without a fixed seed two runs on the
    # same bag can differ (floor slabs kept, broken baselines). Measurement
    # determinism only; no threshold touched (mission 7 decision).
    o3d.utility.random.seed(0)
    bag_path = Path(args.bag)
    if not bag_path.is_dir():
        raise SystemExit(f"bag directory does not exist: {bag_path}")
    mesh, output_dir = reconstruct(
        bag_path,
        Path(args.config),
        args.voxel_size_m,
        args.truncation_m,
        args.pose_source,
    )
    from g1_recon.gt_debug import enabled as gt_debug_enabled
    scan_cfg = yaml.safe_load(
        Path(f"{G1_SCANNER_ROOT}/config/scan.yaml").read_text()
    )
    gt_debug = gt_debug_enabled(scan_cfg.get("gt_debug", False))
    metadata_path = bag_path / (
        "ground_truth.yaml" if gt_debug else "scan_metadata.yaml"
    )
    if not metadata_path.is_file():
        raise SystemExit(f"scan metadata is missing beside bag: {metadata_path}")
    from g1_recon.verify_scale import verify_scale
    cfg = yaml.safe_load(Path(args.config).read_text())
    threshold_mm = float(cfg["reconstruction"]["scale_error_threshold_mm"])
    bag_metadata = yaml.safe_load(metadata_path.read_text()) or {}
    if gt_debug:
        verification_gt_path = metadata_path
        skip_scale = str(
            bag_metadata.get("scale_verification", "")
        ).startswith("skip")
        scene_target = None
        if bag_metadata.get("scene"):
            scene_target = next(
                (obj for obj in bag_metadata["scene"]["objects"].values()
                 if obj.get("role") == "target"),
                None,
            )
        if scene_target:
            if "radius_m" in scene_target:
                dims = [2.0 * float(scene_target["radius_m"]),
                        2.0 * float(scene_target["radius_m"]),
                        float(scene_target["height_m"])]
            else:
                dims = list(scene_target["dimensions_xyz_m"])
            bag_metadata["object"] = {
                "dimensions_xyz_m": dims,
                "position_xyz_m": list(scene_target["position_xyz_m"]),
            }
            verification_gt_path = metadata_path.with_suffix(".verify.yaml")
            verification_gt_path.write_text(
                yaml.safe_dump(bag_metadata, sort_keys=False)
            )
        if skip_scale:
            print(
                "scale_verification=skipped "
                f"({bag_metadata['scale_verification']})"
            )
            return
        if not verify_scale(mesh, verification_gt_path, threshold_mm):
            raise SystemExit(1)
    else:
        dims = (bag_metadata.get("object") or {}).get("dimensions_xyz_m")
        if not dims or len(dims) != 3 or any(float(value) <= 0 for value in dims):
            print("scale_verification=skipped (no measured object extents)")
            return
        if not verify_scale(mesh, metadata_path, threshold_mm):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
