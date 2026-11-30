import math
import sys

import numpy as np
import pytest

sys.path.insert(0, "/workspace/ros_ws/src/g1_recon")

from g1_recon.viewpoint_planner import generate_viewpoints, sphere_in_field


def test_eight_distinct_views_face_object_and_cover_sphere():
    center = (0.0, 0.0, 0.04)
    radius = 0.1241
    mount = (0.05366, 0.01753, 0.47387)
    yaw_offset = 0.0
    pitch_down = 0.8307767239493009
    standing_height = 0.793
    base, cameras, orbit = generate_viewpoints(
        center_xyz=center,
        bounding_radius_m=radius,
        view_count=8,
        base_to_camera_xyz_m=mount,
        vfov_deg=43.0,
        hfov_deg=55.41816498596493,
        min_depth_m=0.28,
        pitch_down_rad=pitch_down,
        camera_yaw_offset_rad=yaw_offset,
        standing_base_height_m=standing_height,
    )
    assert len(base) == 8
    assert len(cameras) == 8
    assert len({pose.as_tuple() for pose in base}) == 8
    assert orbit > 0.7

    for base_pose, camera in zip(base, cameras):
        camera_yaw = base_pose.yaw + yaw_offset
        camera_x = (
            base_pose.x
            + mount[0] * math.cos(base_pose.yaw)
            - mount[1] * math.sin(base_pose.yaw)
        )
        camera_y = (
            base_pose.y
            + mount[0] * math.sin(base_pose.yaw)
            + mount[1] * math.cos(base_pose.yaw)
        )
        target_yaw = math.atan2(center[1] - camera_y, center[0] - camera_x)
        assert abs(
            (camera_yaw - target_yaw + math.pi) % (2 * math.pi) - math.pi
        ) < 1e-6
        distance = math.dist(camera.position_xyz, center)
        angular_radius = math.asin(radius / distance)
        center_elevation = math.atan2(
            camera.position_xyz[2] - center[2],
            math.hypot(camera_x - center[0], camera_y - center[1]),
        )
        assert distance - radius > 0.28
        assert abs(center_elevation - pitch_down) + angular_radius <= math.radians(43.0 / 2)
        assert sphere_in_field(
            camera.position_xyz,
            center,
            radius,
            43.0,
            55.41816498596493,
            0.28,
        )


def test_impossible_field_of_view_raises():
    with pytest.raises(ValueError, match="No valid orbit radius"):
        generate_viewpoints(
            center_xyz=(0.0, 0.0, 0.04),
            bounding_radius_m=10.0,
            view_count=8,
            base_to_camera_xyz_m=(0.0, 0.0, 1.0),
            vfov_deg=1.0,
            hfov_deg=1.0,
            min_depth_m=0.28,
            pitch_down_rad=0.8307767,
            standing_base_height_m=0.8,
        )


def test_ground_projected_camera_axis_faces_object_at_every_view():
    center = (0.0, 0.0, 0.04)
    mount = (0.05366, 0.01753, 0.47387)
    poses, _, _ = generate_viewpoints(
        center_xyz=center,
        bounding_radius_m=0.1241,
        view_count=8,
        base_to_camera_xyz_m=mount,
        vfov_deg=43.0,
        hfov_deg=55.41816498596493,
        min_depth_m=0.28,
        pitch_down_rad=0.8307767239493009,
        standing_base_height_m=0.793,
    )
    for index, base in enumerate(poses):
        camera_x = base.x + mount[0] * math.cos(base.yaw) - mount[1] * math.sin(base.yaw)
        camera_y = base.y + mount[0] * math.sin(base.yaw) + mount[1] * math.cos(base.yaw)
        camera_yaw = base.yaw
        axis = np.array([math.cos(camera_yaw), math.sin(camera_yaw)])
        to_object = np.array([center[0] - camera_x, center[1] - camera_y])
        axis /= np.linalg.norm(axis)
        to_object /= np.linalg.norm(to_object)
        angle = math.degrees(math.acos(np.clip(np.dot(axis, to_object), -1, 1)))
        print(f"view_{index}_ground_axis_error_deg={angle:.6f}")
        assert angle < 1.0
