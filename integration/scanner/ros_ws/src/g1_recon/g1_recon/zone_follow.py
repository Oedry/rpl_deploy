"""T2: zone tracée par l'opérateur -> parcours de la zone.

La planification réutilise le générateur M9 `zone_route.plan_zone_route`
SANS modification (marge de dégagement 0,42 m, allées 60 %, anneau POI,
retour au départ). Seul ajout : les allées sont clippées au polygone tracé
(échec clair si le clip ne laisse rien). Runtime callers must pass live
RGB-D obstacles; scene-derived obstacles are diagnostic-only.
"""
from g1_recon.g1_paths import G1_SCANNER_ROOT  # intégration rpl_deploy (M5b)
import math
import os
from pathlib import Path

import yaml

from g1_recon.zone_route import (
    LANE_OVERLAP,
    camera_ground_footprint,
    lane_spacing_m,
    plan_lanes,
)
from g1_recon.safety_geometry import CLEARANCE_M, SAFETY_MARGIN_M

# Valeurs mesurées, docs/DECISIONS.md (mission 4) — identiques à zone_runner.
CAM_HEIGHT_M = 1.26687
CAM_PITCH_RAD = 0.830776724
CAM_VFOV_DEG = 43.0
DEFAULT_SCENE_XML = \
    f"{G1_SCANNER_ROOT}/ros_ws/src/g1_recon/models/g1_pipeline_test.xml"


def obstacle_provider(*, gt_debug=False):
    """Diagnostic-only scene obstacles, [(x, y, rayon_m)].

    La marge 0,42 m est appliquée plus loin par plan_zone_route (inchangée) ;
    ici on ne fait que décrire la scène : ground truth d'une scène de zone
    générée (registre V4 : env G1_SCENE_XML ou sélection de l'interface,
    fichier ground_truth.yaml voisin) si elle existe, sinon l'objet de
    calibration de la scène par défaut (config/recon.yaml, lecture seule).
    """
    if not gt_debug:
        raise RuntimeError(
            "scene obstacles are diagnostic-only; a live sensor map is "
            "required (gt_debug=false)"
        )
    from g1_recon.scene_registry import current_scene_xml
    scene_xml = current_scene_xml()[0]
    gt_path = Path(scene_xml).parent / "ground_truth.yaml"
    obstacles = []
    if gt_path.is_file():
        gt = yaml.safe_load(gt_path.read_text())
        for name, obj in gt.get("objects", {}).items():
            if name == "wall":
                continue
            if "radius_m" in obj:
                radius = float(obj["radius_m"])
            else:
                dims = obj["dimensions_xyz_m"]
                radius = max(dims[0], dims[1]) / 2.0
            obstacles.append((float(obj["position_xy_m"][0]),
                              float(obj["position_xy_m"][1]), radius))
    if not obstacles:
        cfg = yaml.safe_load(Path(f"{G1_SCANNER_ROOT}/config/recon.yaml").read_text())
        x, y, _z = cfg["object"]["position_xyz"]
        obstacles.append((float(x), float(y), 0.30))
    return obstacles


def point_in_polygon(x, y, polygon):
    """Ray casting; polygon = [[x, y], ...] (ordre quelconque, fermé implicite)."""
    inside = False
    j = len(polygon) - 1
    for i in range(len(polygon)):
        xi, yi = polygon[i][0], polygon[i][1]
        xj, yj = polygon[j][0], polygon[j][1]
        if (yi > y) != (yj > y) and \
                x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi:
            inside = not inside
        j = i
    return inside


def plan_zone_follow(polygon_xy, far_plane_m, poi_xy=None, obstacles=None,
                     *, gt_debug=False):
    """Polygone opérateur -> waypoints d'allées clippés au polygone.

    bbox du polygone -> allées M9 (marge 0,42 m intérieure) -> on garde les
    waypoints à l'intérieur du polygone tracé. ValueError avec message
    français actionnable si le clip ne laisse rien de parcourable.
    Retourne (lane_waypoints, info).
    """
    xs = [float(p[0]) for p in polygon_xy]
    ys = [float(p[1]) for p in polygon_xy]
    bbox = (min(xs), min(ys), max(xs), max(ys))
    if obstacles is None:
        if not gt_debug:
            raise ValueError(
                "live RGB-D obstacles are required; unknown space is not free"
            )
        obstacles = obstacle_provider(gt_debug=True)
    _d_near, _d_far, half_width = camera_ground_footprint(
        CAM_HEIGHT_M, CAM_PITCH_RAD, CAM_VFOV_DEG, far_plane_m)
    spacing = lane_spacing_m(half_width, LANE_OVERLAP)
    # Dégagement depuis la surface de l'obstacle : rayon physique + corps +
    # marge. Avant V4.7, le rayon était ignoré et le contrôle de lancement
    # rejetait les waypoints — divergence mesurée sur F4 (mission V4.7).
    clearance = CLEARANCE_M
    circles = [(x, y, r + clearance) for x, y, r in obstacles]
    lanes = plan_lanes(bbox[0], bbox[1], bbox[2], bbox[3], spacing,
                       obstacles=circles)
    clipped = [wp for wp in lanes
               if point_in_polygon(wp[0], wp[1], polygon_xy)]
    if len(clipped) < 2:
        raise ValueError(
            "parcours impossible dans ce polygone : une fois la marge de "
            f"dégagement ({SAFETY_MARGIN_M:.2f} m) appliquée, il reste "
            "moins de deux points "
            "d'allée à l'intérieur ; tracez un rectangle plus grand")
    info = {
        "footprint_half_width_m": round(half_width, 4),
        "lane_spacing_m": round(spacing, 4),
        "obstacles": len(obstacles),
        "waypoints_total": len(clipped),
    }
    return clipped, info


def split_lanes(lane_waypoints, spacing_m):
    """Découpe la liste d'allées en lanes (nouvelle lane quand |Δy| > espacement/2)."""
    lanes = []
    for waypoint in lane_waypoints:
        if not lanes or abs(waypoint[1] - lanes[-1][0][1]) > spacing_m / 2.0:
            lanes.append([waypoint])
        else:
            lanes[-1].append(waypoint)
    return lanes
