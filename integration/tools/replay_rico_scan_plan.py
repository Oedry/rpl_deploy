#!/usr/bin/env python3
"""DIAGNOSTIC ONLY: replay pure planners against RICO XML geometry.

This tool is deliberately outside the runtime scan path and is not suitable
for target selection or obstacle data on a physical robot.
"""

import argparse
import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCANNER_ROOT = REPO_ROOT / "integration" / "scanner"
SCENE_XML = REPO_ROOT / "deploy" / "deploy_mujoco" / "scene" / "rico_scene_g1_43dof_static.xml"
STATIC_XML = SCENE_XML.parent / "rico_scene_static.xml"

os.environ["G1_SCANNER_ROOT"] = str(SCANNER_ROOT)
os.environ["G1_SCENE_XML"] = str(SCENE_XML)
os.environ["RPL_OBSTACLES_JSON"] = ""
os.environ.setdefault("G1_ROBOT_RADIUS_M", "0.55")
sys.path.insert(
    0,
    str(SCANNER_ROOT / "ros_ws" / "src" / "g1_recon"),
)

import numpy as np
import yaml

from g1_recon.safety_geometry import CLEARANCE_M
from g1_recon.scan_route import (
    Pose2,
    plan_avoiding_route,
    plan_circular_route,
)
from g1_recon.v3_nav import nav_obstacles
from g1_recon.viewpoint_planner import generate_viewpoints


def _vector(value, default=(0.0, 0.0, 0.0)):
    return np.asarray(
        [float(part) for part in value.split()] if value else default,
        dtype=float,
    )


def _rotation(element):
    if element.get("quat"):
        w, x, y, z = _vector(element.get("quat"), (1.0, 0.0, 0.0, 0.0))
        return np.asarray([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])
    if element.get("euler"):
        x, y, z = _vector(element.get("euler"))
        rx = np.asarray([
            [1, 0, 0],
            [0, math.cos(x), -math.sin(x)],
            [0, math.sin(x), math.cos(x)],
        ])
        ry = np.asarray([
            [math.cos(y), 0, math.sin(y)],
            [0, 1, 0],
            [-math.sin(y), 0, math.cos(y)],
        ])
        rz = np.asarray([
            [math.cos(z), -math.sin(z), 0],
            [math.sin(z), math.cos(z), 0],
            [0, 0, 1],
        ])
        return rz @ ry @ rx
    return np.eye(3)


def _mesh_vertices(mesh_name, assets, scene_dir):
    mesh = assets.get(mesh_name)
    if mesh is None:
        return None
    compiler = assets["__compiler__"]
    path = scene_dir / compiler.get("meshdir", "assets") / mesh.get("file", "")
    try:
        scale = np.asarray([
            float(part)
            for part in mesh.get("scale", "1 1 1").split()
        ])
        vertices = [
            np.asarray([float(part) for part in line.split()[1:4]]) * scale
            for line in path.read_text().splitlines()
            if line.startswith("v ")
        ]
    except (OSError, ValueError):
        return None
    return np.asarray(vertices) if vertices else None


def _collision_geometries(xml_path):
    root = ET.parse(xml_path).getroot()
    assets = {
        child.get("name"): child
        for child in root.findall("./asset/mesh")
        if child.get("name")
    }
    compiler = root.find("./compiler")
    assets["__compiler__"] = compiler if compiler is not None else ET.Element("compiler")
    geometries = []

    def visit(parent, parent_position, parent_rotation, owner=""):
        for child in parent:
            if child.tag == "body":
                body_position = parent_position + parent_rotation @ _vector(child.get("pos"))
                body_rotation = parent_rotation @ _rotation(child)
                visit(child, body_position, body_rotation, child.get("name", owner))
                continue
            if child.tag != "geom" or child.get("class") not in (
                "collision",
                "collision_visible",
            ):
                continue

            geom_position = parent_position + parent_rotation @ _vector(child.get("pos"))
            geom_rotation = parent_rotation @ _rotation(child)
            geom_type = child.get("type", "mesh" if child.get("mesh") else "")
            if geom_type == "box":
                half_size = _vector(child.get("size"))
                local_corners = np.asarray([
                    [sx * half_size[0], sy * half_size[1], sz * half_size[2]]
                    for sx in (-1, 1)
                    for sy in (-1, 1)
                    for sz in (-1, 1)
                ])
            elif geom_type in ("cylinder", "capsule"):
                radius, half_height = _vector(child.get("size"))[:2]
                local_corners = np.asarray([
                    [sx * radius, sy * radius, sz * half_height]
                    for sx in (-1, 1)
                    for sy in (-1, 1)
                    for sz in (-1, 1)
                ])
            elif geom_type == "sphere":
                radius = float(child.get("size", "0").split()[0])
                local_corners = np.asarray([
                    [sx * radius, sy * radius, sz * radius]
                    for sx in (-1, 1)
                    for sy in (-1, 1)
                    for sz in (-1, 1)
                ])
            elif geom_type == "mesh":
                vertices = _mesh_vertices(
                    child.get("mesh", ""), assets, xml_path.parent
                )
                if vertices is None:
                    continue
                local_corners = vertices
            else:
                continue

            world_points = (geom_rotation @ local_corners.T).T + geom_position
            low = world_points.min(axis=0)
            high = world_points.max(axis=0)
            geometries.append({
                "name": child.get("name", ""),
                "owner": owner or child.get("name", ""),
                "type": geom_type,
                "low": low,
                "high": high,
            })

    worldbody = root.find("./worldbody")
    if worldbody is None:
        raise ValueError(f"{xml_path} has no worldbody")
    visit(worldbody, np.zeros(3), np.eye(3))
    return geometries


def _box_distance_xy(point, geometry):
    low, high = geometry["low"], geometry["high"]
    dx = max(float(low[0] - point[0]), 0.0, float(point[0] - high[0]))
    dy = max(float(low[1] - point[1]), 0.0, float(point[1] - high[1]))
    return math.hypot(dx, dy)


def _print_geometry(geometries, center_xy):
    nearby = [
        geometry
        for geometry in geometries
        if geometry["high"][2] > 0.02
        and _box_distance_xy(center_xy, geometry) <= 2.2
    ]
    print("RICO collision geometries within 2.2 m of click (world AABBs):")
    for geometry in nearby:
        low, high = geometry["low"], geometry["high"]
        size = high - low
        distance = _box_distance_xy(center_xy, geometry)
        print(
            f"  {geometry['name'] or geometry['owner']} "
            f"owner={geometry['owner']} type={geometry['type']} "
            f"center=({(low[0]+high[0])/2:.3f},"
            f"{(low[1]+high[1])/2:.3f},"
            f"{(low[2]+high[2])/2:.3f}) "
            f"size=({size[0]:.3f},{size[1]:.3f},{size[2]:.3f}) "
            f"d_click={distance:.3f}"
        )
    return nearby


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--click-z",
        type=float,
        default=0.66,
        help="depth point Z; default is the suitcase's top-front edge from XML",
    )
    args = parser.parse_args()

    scan_cfg = yaml.safe_load(
        (SCANNER_ROOT / "config" / "scan.yaml").read_text()
    )
    backend_cfg = yaml.safe_load(
        (SCANNER_ROOT / "config" / "pipeline_backend.yaml").read_text()
    )
    camera = scan_cfg["camera"]
    center = (32.60, 1.69, args.click_z)
    current = Pose2(32.39, 0.58, 1.6)
    bounding_radius = 0.15
    view_count = 12

    obstacles = nav_obstacles(
        center[:2], bounding_radius, obstacles=None
    )
    viewpoints, _, orbit = generate_viewpoints(
        center_xyz=center,
        bounding_radius_m=bounding_radius,
        view_count=view_count,
        base_to_camera_xyz_m=camera["base_to_camera_xyz_m"],
        vfov_deg=float(camera["vfov_deg"]),
        hfov_deg=float(camera["hfov_deg"]),
        min_depth_m=float(camera["min_depth_m"]),
        pitch_down_rad=float(camera["pitch_down_rad"]),
        camera_yaw_offset_rad=float(camera["camera_yaw_offset_rad"]),
        standing_base_height_m=float(camera["standing_base_height_m"]),
    )
    if obstacles:
        ordered, path, _ = plan_avoiding_route(
            current,
            viewpoints,
            center[:2],
            bounding_radius,
            obstacles,
            clearance_m=0.3,
            obstacle_clearance_m=CLEARANCE_M,
            max_step_m=0.2,
        )
    else:
        ordered, path, _ = plan_circular_route(
            current,
            viewpoints,
            center[:2],
            bounding_radius,
            clearance_m=0.3,
            max_step_m=0.2,
        )

    geometries = _collision_geometries(STATIC_XML)
    nearby = _print_geometry(geometries, center[:2])
    print(
        f"click_xyz={center}; click_z_assumption={args.click_z:.3f}; "
        f"robot_start={current.as_tuple()}"
    )
    print(
        f"bounding_radius={bounding_radius:.3f} m; view_count={view_count}; "
        f"orbit_radius={orbit:.3f} m; CLEARANCE_M={CLEARANCE_M:.3f} m"
    )
    print(
        f"walker config: vx_max={backend_cfg['walker']['max_linear_speed_m_s']}, "
        f"wz_max={backend_cfg['walker']['max_angular_speed_rad_s']}"
    )
    print(f"obstacles_received_xy_radius={obstacles}")

    def report_point(index, pose, label):
        distance = math.hypot(pose.x - center[0], pose.y - center[1])
        distances = [
            (_box_distance_xy((pose.x, pose.y), geometry), geometry)
            for geometry in nearby
        ]
        nearest_distance, nearest = min(distances, default=(math.inf, None),
                                        key=lambda item: item[0])
        wall_distances = [
            distance for distance, geometry in distances
            if geometry["owner"].startswith("Murs")
            or geometry["name"].startswith("Murs")
        ]
        target_distances = [
            distance for distance, geometry in distances
            if geometry["owner"] == "ValiseBleue"
        ]
        wall_distance = min(wall_distances, default=math.inf)
        target_distance = min(target_distances, default=math.inf)
        inside = [
            geometry["name"] or geometry["owner"]
            for distance, geometry in distances
            if distance <= 1e-9
        ]
        feasible = nearest_distance >= 0.55
        print(
            f"{label}[{index:02d}] ({pose.x:.3f},{pose.y:.3f},"
            f"{pose.yaw:.3f}) r_click={distance:.3f} "
            f"d_valise={target_distance:.3f} d_mur={wall_distance:.3f} "
            f"nearest={nearest_distance:.3f}:{nearest['name'] if nearest else '-'} "
            f"inside={inside or '-'} feasible_r0.55={feasible}"
        )
        return feasible

    view_feasible = [
        report_point(index, point, "view")
        for index, point in enumerate(ordered)
    ]
    route_points = path[1:]
    route_feasible = [
        report_point(index, point, "route")
        for index, point in enumerate(route_points)
    ]
    print(
        f"viewpoints feasible={sum(view_feasible)}/{len(view_feasible)}; "
        f"route waypoints feasible={sum(route_feasible)}/{len(route_feasible)}"
    )


if __name__ == "__main__":
    main()
