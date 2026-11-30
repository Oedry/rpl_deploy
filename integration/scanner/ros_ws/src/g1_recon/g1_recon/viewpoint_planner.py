#!/usr/bin/env python3
import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class BasePose:
    x: float
    y: float
    yaw: float

    def as_tuple(self) -> Tuple[float, float, float]:
        return (self.x, self.y, self.yaw)


@dataclass(frozen=True)
class CameraPose:
    position_xyz: Tuple[float, float, float]
    yaw: float
    pitch_down: float


def yaw_to_target(position_xyz: Sequence[float], target_xyz: Sequence[float]) -> float:
    dx = target_xyz[0] - position_xyz[0]
    dy = target_xyz[1] - position_xyz[1]
    if math.hypot(dx, dy) < 1e-9:
        raise ValueError("base position is too close to object center")
    return math.atan2(dy, dx)


def sphere_in_field(
    camera_position_xyz: Sequence[float],
    target_xyz: Sequence[float],
    sphere_radius_m: float,
    vfov_deg: float,
    hfov_deg: float,
    min_depth_m: float,
) -> bool:
    camera = np.array(camera_position_xyz, dtype=float)
    target = np.array(target_xyz, dtype=float)
    distance = float(np.linalg.norm(camera - target))
    if distance - sphere_radius_m <= min_depth_m:
        return False
    half_v = math.radians(vfov_deg) * 0.5
    half_h = math.radians(hfov_deg) * 0.5
    angular_radius = math.asin(min(0.999, sphere_radius_m / distance))
    return (
        angular_radius <= half_v
        and angular_radius <= half_h
        and distance - sphere_radius_m > min_depth_m
    )


def generate_viewpoints(
    center_xyz: Sequence[float],
    bounding_radius_m: float,
    view_count: int,
    base_to_camera_xyz_m: Sequence[float],
    vfov_deg: float,
    hfov_deg: float,
    min_depth_m: float,
    pitch_down_rad: float,
    camera_yaw_offset_rad: float = 0.0,
    standing_base_height_m: float = 0.0,
) -> Tuple[List[BasePose], List[CameraPose], float]:
    """Generate base poses whose fixed-orientation camera contains the sphere.

    The camera's world yaw is the base yaw plus its measured mount yaw offset.
    The orbit grows in 5 cm steps until the sphere's angular radius, vertical
    offset from the optical axis, and minimum-depth clearance fit the camera.
    """
    if view_count < 3:
        raise ValueError("view_count must be at least 3")
    if bounding_radius_m <= 0:
        raise ValueError("bounding_radius_m must be positive")
    if vfov_deg <= 0 or hfov_deg <= 0:
        raise ValueError("camera fields of view must be positive")

    center = tuple(float(value) for value in center_xyz)
    mount = tuple(float(value) for value in base_to_camera_xyz_m)
    base_height = standing_base_height_m
    if not 0 < vfov_deg < 180 or not 0 < hfov_deg < 180:
        raise ValueError("camera fields of view must be between 0 and 180 degrees")

    candidate = bounding_radius_m + min_depth_m
    for _ in range(200):
        base_poses = []
        camera_poses = []
        all_valid = True
        for index in range(view_count):
            angle = 2.0 * math.pi * index / view_count
            base_x = center[0] + candidate * math.cos(angle)
            base_y = center[1] + candidate * math.sin(angle)
            base_yaw = yaw_to_target((base_x, base_y, base_height), center)
            for _ in range(10):
                camera_x = (
                    base_x
                    + mount[0] * math.cos(base_yaw)
                    - mount[1] * math.sin(base_yaw)
                )
                camera_y = (
                    base_y
                    + mount[0] * math.sin(base_yaw)
                    + mount[1] * math.cos(base_yaw)
                )
                target_yaw = math.atan2(center[1] - camera_y, center[0] - camera_x)
                updated_yaw = target_yaw - camera_yaw_offset_rad
                yaw_delta = math.atan2(
                    math.sin(updated_yaw - base_yaw),
                    math.cos(updated_yaw - base_yaw),
                )
                base_yaw += yaw_delta
                if abs(yaw_delta) < 1e-9:
                    break

            camera_x = (
                base_x
                + mount[0] * math.cos(base_yaw)
                - mount[1] * math.sin(base_yaw)
            )
            camera_y = (
                base_y
                + mount[0] * math.sin(base_yaw)
                + mount[1] * math.cos(base_yaw)
            )
            camera_z = base_height + mount[2]
            camera_position = (camera_x, camera_y, camera_z)
            camera_offset = np.asarray(center, dtype=float) - np.asarray(
                camera_position,
                dtype=float,
            )
            distance = float(np.linalg.norm(camera_offset))
            horizontal_distance = float(np.linalg.norm(camera_offset[:2]))
            angular_radius = math.asin(
                min(0.999, bounding_radius_m / distance)
            )
            center_elevation = math.atan2(
                -camera_offset[2],
                horizontal_distance,
            )
            vertical_error = abs(center_elevation - pitch_down_rad)
            valid = (
                distance - bounding_radius_m > min_depth_m
                and angular_radius <= math.radians(hfov_deg) * 0.5
                and vertical_error + angular_radius
                <= math.radians(vfov_deg) * 0.5
            )
            all_valid = all_valid and valid
            base_poses.append(BasePose(base_x, base_y, base_yaw))
            camera_poses.append(
                CameraPose(
                    camera_position,
                    base_yaw + camera_yaw_offset_rad,
                    pitch_down_rad,
                )
            )
        if all_valid:
            return base_poses, camera_poses, candidate
        candidate += 0.05

    raise ValueError(
        "No valid orbit radius: sphere or minimum depth is not satisfiable "
        "with the configured fields of view"
    )
