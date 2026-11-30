#!/usr/bin/env python3
from g1_recon.g1_paths import G1_SCANNER_ROOT  # intégration rpl_deploy (M5b)
import os
import sys
from datetime import datetime
from pathlib import Path

import cv2
import mujoco
import numpy as np
import yaml
from rclpy.serialization import serialize_message
from rosbag2_py import (
    ConverterOptions,
    SequentialWriter,
    StorageOptions,
    TopicMetadata,
)
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Point, Quaternion, Transform, TransformStamped, Vector3
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Header
from tf2_msgs.msg import TFMessage


def matrix_from_quat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def quat_from_matrix(r):
    trace = np.trace(r)
    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def camera_pose_mujoco(position, target):
    forward = target - position
    forward /= np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    # MuJoCo camera: local -Z forward and Y up.
    r_wc_mj = np.column_stack((right, up, -forward))
    return r_wc_mj


def stamp_ns(ns):
    sec = int(ns // 1_000_000_000)
    nanosec = int(ns % 1_000_000_000)
    return Time(sec=sec, nanosec=nanosec)


def make_header(ns):
    return Header(stamp=stamp_ns(ns), frame_id="camera_color_optical_frame")


def create_writer(uri):
    writer = SequentialWriter()
    writer.open(
        StorageOptions(uri=str(uri), storage_id="mcap"),
        ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        ),
    )
    topics = [
        ("clock", "/clock", "rosgraph_msgs/msg/Clock"),
        ("tf", "/tf", "tf2_msgs/msg/TFMessage"),
        ("color", "/camera/color/image_raw", "sensor_msgs/msg/Image"),
        ("color_info", "/camera/color/camera_info", "sensor_msgs/msg/CameraInfo"),
        ("depth", "/camera/depth/image_rect_raw", "sensor_msgs/msg/Image"),
        ("depth_info", "/camera/depth/camera_info", "sensor_msgs/msg/CameraInfo"),
    ]
    for _, name, typ in topics:
        writer.create_topic(TopicMetadata(
            name=name,
            type=typ,
            serialization_format="cdr",
        ))
    return writer


def main():
    os.environ.setdefault("MUJOCO_GL", "egl")
    project = Path(G1_SCANNER_ROOT)
    cfg = yaml.safe_load((project / "config/recon.yaml").read_text())
    width = int(cfg["camera"]["width"])
    height = int(cfg["camera"]["height"])
    vfov = float(cfg["camera"]["vfov_deg"])
    radius = float(cfg["camera"]["orbit_radius"])
    orbit_height = float(cfg["camera"]["orbit_height"])
    view_count = int(cfg["camera"]["view_count"])
    near = float(cfg["render"]["near_plane_m"])
    far = float(cfg["render"]["far_plane_m"])

    model_path = project / "ros_ws/src/g1_recon/models/test_box.xml"
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "scan_camera")
    color_renderer = mujoco.Renderer(model, height=height, width=width)
    depth_renderer = mujoco.Renderer(model, height=height, width=width)
    depth_renderer.enable_depth_rendering()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    bag = project / "data/bags" / f"synthetic_scan_{timestamp}"
    png_dir = project / "data/png/synthetic_scan"
    bag.parent.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)

    writer = create_writer(bag)
    fx = fy = float((height * 0.5) / np.tan(np.deg2rad(vfov) * 0.5))
    cx = float((width - 1) * 0.5)
    cy = float((height - 1) * 0.5)

    object_cfg = cfg["object"]
    object_size = np.array(object_cfg["size_xyz"], dtype=np.float64)
    object_position = np.array(object_cfg["position_xyz"], dtype=np.float64)
    camera_poses = []

    for index in range(view_count):
        angle = 2 * np.pi * index / view_count
        position = np.array([
            radius * np.cos(angle),
            radius * np.sin(angle),
            orbit_height,
        ])
        target = object_position
        r_wc_mj = camera_pose_mujoco(position, target)
        q_mj = quat_from_matrix(r_wc_mj)

        model.cam_pos[camera_id] = position
        model.cam_quat[camera_id] = q_mj
        mujoco.mj_forward(model, data)
        color_renderer.update_scene(data, camera=camera_id)
        rgb = color_renderer.render().copy()

        depth_renderer.update_scene(data, camera=camera_id)
        depth = depth_renderer.render().copy()
        depth = np.where((depth > near) & (depth < far), depth, 0.0).astype(np.float32)

        ns = 1_000_000_000 + index * 100_000_000
        header = make_header(ns)

        cv2.imwrite(str(png_dir / f"view_{index:02d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if index == 0:
            cv2.imwrite(str(project / "data/png/synthetic_view0_rgb.png"),
                        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(project / "data/png/synthetic_view0_depth.png"),
                        cv2.applyColorMap(
                            np.clip(depth / far * 255, 0, 255).astype(np.uint8),
                            cv2.COLORMAP_TURBO,
                        ))

        clock = Clock(clock=stamp_ns(ns))
        writer.write("/clock", serialize_message(clock), ns)

        # MuJoCo -Z/Y convention to the ROS optical frame (+Z forward, X right, Y down).
        r_mj_to_ros = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
        r_wc_ros = r_wc_mj @ r_mj_to_ros
        q_ros = quat_from_matrix(r_wc_ros)
        transform = TransformStamped(
            header=Header(stamp=stamp_ns(ns), frame_id="map"),
            child_frame_id="camera_color_optical_frame",
            transform=Transform(
                translation=Vector3(x=float(position[0]), y=float(position[1]), z=float(position[2]),
                                    ),
                rotation=Quaternion(x=float(q_ros[1]), y=float(q_ros[2]),
                                    z=float(q_ros[3]), w=float(q_ros[0]),
                                    ),
            ),
        )
        writer.write("/tf", serialize_message(TFMessage(transforms=[transform])), ns)

        image = Image(
            header=header,
            height=height,
            width=width,
            encoding="rgb8",
            is_bigendian=0,
            step=width * 3,
            data=rgb.astype(np.uint8).tobytes(),
        )
        writer.write("/camera/color/image_raw", serialize_message(image), ns)

        depth_image = Image(
            header=header,
            height=height,
            width=width,
            encoding="32FC1",
            is_bigendian=0,
            step=width * 4,
            data=depth.astype(np.float32).tobytes(),
        )
        writer.write("/camera/depth/image_rect_raw", serialize_message(depth_image), ns)

        k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        camera_info = CameraInfo(
            header=header,
            height=height,
            width=width,
            distortion_model="plumb_bob",
            d=[],
            k=k,
            r=r,
            p=p,
            binning_x=0,
            binning_y=0,
        )
        writer.write("/camera/color/camera_info", serialize_message(camera_info), ns)
        writer.write("/camera/depth/camera_info", serialize_message(camera_info), ns)

        pose = np.eye(4)
        pose[:3, :3] = r_wc_ros
        pose[:3, 3] = position
        camera_poses.append({
            "index": index,
            "timestamp_ns": ns,
            "position": position.tolist(),
            "quaternion_ros_xyzw": [float(q_ros[1]), float(q_ros[2]), float(q_ros[3]), float(q_ros[0])],
            "transform_map_camera": pose.tolist(),
        })

        if index == 0:
            validate_view0(
                depth,
                fx,
                fy,
                cx,
                cy,
                position,
                r_wc_mj,
                object_position,
                object_size,
                near,
                far,
            )

    color_renderer.close()
    depth_renderer.close()
    writer.close()

    ground_truth = {
        "object": {
            "dimensions_xyz_m": object_size.tolist(),
            "position_xyz_m": object_position.tolist(),
        },
        "camera": {
            "width": width,
            "height": height,
            "vfov_deg": vfov,
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
            "orbit_radius_m": radius,
            "orbit_height_m": orbit_height,
            "view_count": view_count,
            "near_plane_m": near,
            "far_plane_m": far,
        },
        "camera_poses": camera_poses,
    }
    ground_truth_path = bag / "ground_truth.yaml"
    ground_truth_path.write_text(yaml.safe_dump(ground_truth, sort_keys=False))

    print(f"bag={bag}")
    print(f"ground_truth={ground_truth_path}")
    print(f"rgb_png={png_dir / 'view_00.png'}")
    print(f"depth_png={project / 'data/png/synthetic_view0_depth.png'}")


def ray_box_intersection(origin, direction, center, size):
    lower = center - size * 0.5
    upper = center + size * 0.5
    t0 = 0.0
    t1 = float("inf")
    for axis in range(3):
        if abs(direction[axis]) < 1e-12:
            if origin[axis] < lower[axis] or origin[axis] > upper[axis]:
                return None
            continue
        t_a = (lower[axis] - origin[axis]) / direction[axis]
        t_b = (upper[axis] - origin[axis]) / direction[axis]
        t0 = max(t0, min(t_a, t_b))
        t1 = min(t1, max(t_a, t_b))
    if t1 >= t0:
        return t0
    return None


def validate_view0(depth, fx, fy, cx, cy, position, r_wc_mj,
                  object_position, object_size, near, far):
    project = Path(G1_SCANNER_ROOT)
    cfg = yaml.safe_load((project / "config/recon.yaml").read_text())
    tolerance_m = float(cfg["reconstruction"]["reprojection_error_threshold_m"])
    u = int(round(cx))
    v = int(round(cy))
    central_depth = float(depth[v, u])
    if central_depth <= near or central_depth >= far:
        raise RuntimeError(
            f"central depth {central_depth:.6f} m outside [{near:.3f}, {far:.3f}] m"
        )

    forward_world = object_position - position
    forward_world /= np.linalg.norm(forward_world)
    center_hit = ray_box_intersection(
        position,
        forward_world,
        object_position,
        object_size,
    )
    if center_hit is None:
        raise RuntimeError("central ray does not intersect object box")

    error_m = abs(central_depth - center_hit)
    if error_m > tolerance_m:
        raise RuntimeError(
            f"central-depth/analytic mismatch {error_m:.6f} m exceeds {tolerance_m:.6f} m"
        )

    valid_surface = 0
    surface_mismatch = 0
    max_surface_error_m = 0.0
    for y in range(0, depth.shape[0], 8):
        for x in range(0, depth.shape[1], 8):
            z = float(depth[y, x])
            if z <= near or z >= far:
                continue
            direction_mj = np.array([
                (x - cx) / fx,
                -(y - cy) / fy,
                -1.0,
            ])
            direction_mj /= np.linalg.norm(direction_mj)
            direction_world = r_wc_mj @ direction_mj
            analytic_hit = ray_box_intersection(
                position,
                direction_world,
                object_position,
                object_size,
            )
            if analytic_hit is None:
                continue
            hit_error_m = abs(z - analytic_hit)
            if hit_error_m <= tolerance_m:
                valid_surface += 1
            else:
                surface_mismatch += 1
            max_surface_error_m = max(max_surface_error_m, float(hit_error_m))

    if valid_surface == 0:
        raise RuntimeError("no reprojection points landed on the box surface")
    if surface_mismatch > 0:
        raise RuntimeError(
            f"{surface_mismatch} surface points exceeded the "
            f"{tolerance_m:.3f} m tolerance; "
            f"max_surface_error_m={max_surface_error_m:.6f}"
        )

    print(
        "hypothesis_principal_wminus1 "
        f"depth_m={float(depth[v, u - 1]):.6f} "
        f"if_u={u - 1:.1f}"
    )
    print(
        "S3 validation "
        f"central_depth_m={central_depth:.6f} "
        f"analytic_hit_m={center_hit:.6f} "
        f"error_m={error_m:.6f} "
        f"near_m={near:.3f} far_m={far:.3f} "
        f"tolerance_m={tolerance_m:.3f} "
        f"surface_points={valid_surface} "
        f"max_surface_error_m={max_surface_error_m:.6f}"
    )


if __name__ == "__main__":
    main()
