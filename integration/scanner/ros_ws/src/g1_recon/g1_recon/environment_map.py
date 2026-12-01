"""V4.2: real scene geometry + pure zone validation for the operator console.

Single source of truth for the top-down map view of the console:
- scene geometry comes from the scene ground truth (real, never guessed);
  the default calibration scene falls back to config/recon.yaml (read only);
- zone feasibility reuses the EXISTING planner (zone_follow.plan_zone_follow,
  shared robot radius and safety margin) — no second planner is implemented;
- planner errors are translated into operator-facing French messages with a
  machine-readable code, so the console can explain a refusal instead of
  crashing at scan time.

Pure functions + small IO helpers. No ROS imports: unit-testable headless.
"""
from g1_recon.g1_paths import G1_SCANNER_ROOT  # intégration rpl_deploy (M5b)
from pathlib import Path

import numpy as np
import yaml

from g1_recon.zone_follow import (
    CAM_HEIGHT_M,
    CAM_PITCH_RAD,
    CAM_VFOV_DEG,
    camera_ground_footprint,
    plan_zone_follow,
    split_lanes,
)
from g1_recon.zone_route import (
    LANE_OVERLAP,
    lane_spacing_m,
)
from g1_recon.safety_geometry import (
    CLEARANCE_M,
    ROBOT_RADIUS_M,
    SAFETY_MARGIN_M,
)
from g1_recon.zone_selection import MAX_ZONE_SIZE_M, MIN_ZONE_SIZE_M
from g1_recon.perception import clicked_zone_polygon

RECON_CONFIG = f"{G1_SCANNER_ROOT}/config/recon.yaml"
PROPOSAL_OBSERVATION_STANDOFF_M = 0.35


# ---------------------------------------------------------------------------
# Real scene geometry (ground truth of the active scene)


def _object_entry(name, obj):
    """Normalize one ground-truth object into a map-view entry."""
    kind = str(obj.get("type", "box"))
    xy = obj.get("position_xy_m") or obj.get("position_xy")
    center_xyz = obj.get("position_xyz_m") or obj.get("position_xyz")
    if xy is None and center_xyz is not None:
        xy = [center_xyz[0], center_xyz[1]]
    if xy is None:
        return None
    entry = {
        "name": name,
        "role": str(obj.get("role", "obstacle")),
        "type": kind,
        "center_xy_m": [round(float(xy[0]), 4), round(float(xy[1]), 4)],
    }
    if center_xyz is not None:
        entry["center_z_m"] = round(float(center_xyz[2]), 4)
    dims = obj.get("dimensions_xyz_m") or obj.get("dimensions_xyz")
    if "height_m" in obj:
        entry["height_m"] = float(obj["height_m"])
    if kind == "box" and dims is not None:
        entry["footprint_xy_m"] = [float(dims[0]), float(dims[1])]
        entry.setdefault("height_m", float(dims[2]))
    elif kind in ("cylinder", "ellipsoid") and dims is not None:
        entry["radii_xy_m"] = [float(dims[0]), float(dims[1])]
        entry.setdefault("height_m",
                         float(dims[2] if kind == "cylinder" else dims[2] * 2))
    elif kind == "mesh" and dims is not None:
        # V5.2: library meshes (GT carries the library bbox). Without this
        # branch the target was DROPPED here and /selection/propose answered
        # "aucune géométrie connue" on f9_realiste_socle.
        entry["footprint_xy_m"] = [float(dims[0]), float(dims[1])]
        entry.setdefault("height_m", float(dims[2]))
    elif "radius_m" in obj:
        entry["radii_xy_m"] = [float(obj["radius_m"])] * 2
    else:
        return None
    return entry


def footprint_radius(entry):
    """Half-diagonal (box) or max radius (round) footprint, in metres.

    Accepts either a normalized map entry or a raw ground-truth dict.
    """
    if "footprint_xy_m" not in entry and "radii_xy_m" not in entry:
        norm = _object_entry(entry.get("name", "obj"), entry)
        if norm is None:
            return 0.2
        entry = norm
    if "footprint_xy_m" in entry:
        dx, dy = entry["footprint_xy_m"]
        return float(np.hypot(dx, dy)) / 2.0
    rx, ry = entry["radii_xy_m"]
    return float(max(rx, ry))


def scene_objects(scene_xml=None, recon_config=RECON_CONFIG, *,
                  gt_debug=False):
    """Objects of the active scene, from its ground truth (real data).

    Returns (objects, target, has_ground_truth). The default calibration
    scene has no ground truth file: its object is described by
    config/recon.yaml (never modified). Scenes without any describable
    geometry return ([], None, False) — the console must then display
    "données géométriques insuffisantes" instead of an invented map.
    """
    if not gt_debug:
        raise RuntimeError(
            "scene objects are diagnostic-only (gt_debug=false)"
        )
    xml_path = Path(scene_xml) if scene_xml else None
    gt_path = xml_path.parent / "ground_truth.yaml" if xml_path else None
    if gt_path is not None and gt_path.is_file():
        gt = yaml.safe_load(gt_path.read_text())
        objects = []
        for name, obj in (gt.get("objects") or {}).items():
            if name == "wall":
                continue
            entry = _object_entry(name, obj)
            if entry is not None:
                objects.append(entry)
        target = next((o for o in objects if o["role"] == "target"), None)
        target_meta = gt.get("target") or {}
        unobservable = target_meta.get("unobservable")
        if target is not None and unobservable:
            target["unobservable"] = str(unobservable)
        return objects, target, True
    if xml_path is not None and xml_path.name != "g1_pipeline_test.xml":
        return [], None, False
    cfg = yaml.safe_load(Path(recon_config).read_text())
    obj = cfg["object"]
    entry = _object_entry("objet", {
        "role": "target", "type": "box",
        "position_xy_m": obj["position_xyz"][:2],
        "dimensions_xyz_m": obj["size_xyz"],
    })
    return ([entry] if entry else []), entry, False


def map_bounds(objects, margin_m=2.5, min_half=3.0):
    """Suggested viewport bounds covering objects + margin (>= min_half)."""
    if not objects:
        return {"x_min": -min_half, "y_min": -min_half,
                "x_max": min_half, "y_max": min_half}
    xs, ys = [], []
    for entry in objects:
        r = footprint_radius(entry)
        xs += [entry["center_xy_m"][0] - r, entry["center_xy_m"][0] + r]
        ys += [entry["center_xy_m"][1] - r, entry["center_xy_m"][1] + r]
    return {
        "x_min": round(min(xs) - margin_m, 3),
        "y_min": round(min(ys) - margin_m, 3),
        "x_max": round(max(xs) + margin_m, 3),
        "y_max": round(max(ys) + margin_m, 3),
    }


# ---------------------------------------------------------------------------
# Zone validation: the EXISTING planner, pure, with translated errors


def friendly_plan_error(message):
    """(code, human message) from a planner ValueError — never a fake ok."""
    text = str(message)
    low = text.lower()
    if ("moins de deux points d'allée" in text
            or "too small for the safety margin" in low
            or "trop petite pour la marge de dégagement" in low):
        return ("too_narrow",
                "This zone is too narrow for the robot to drive through "
                f"safely (clearance margin of {SAFETY_MARGIN_M} m "
                "enforced). Widen the selection or move it.")
    if "zone too small" in low or "zone trop petite : côté" in low:
        return ("too_small",
                "Zone too small. The minimum size is "
                f"{MIN_ZONE_SIZE_M:.0f} m per side.")
    return ("planner_error", text)


def polygon_size_m(polygon_xy):
    """Min-area oriented rectangle sides (min, max) of a map polygon."""
    points = np.asarray(polygon_xy, dtype=np.float64)[:, :2]
    best = None
    for index in range(len(points)):
        edge = points[(index + 1) % len(points)] - points[index]
        norm = np.linalg.norm(edge)
        if norm < 1e-9:
            continue
        u = edge / norm
        v = np.array([-u[1], u[0]])
        rel = points - points[index]
        width = float((rel @ u).max() - (rel @ u).min())
        height = float((rel @ v).max() - (rel @ v).min())
        if best is None or width * height < best[0]:
            best = (width * height, min(width, height), max(width, height))
    if best is None:
        return 0.0, 0.0
    return best[1], best[2]


def path_length_m(waypoints, start=None):
    """Polyline length through waypoints (+ return to start when given)."""
    points = [list(map(float, wp[:2])) for wp in waypoints]
    if start is not None:
        points = [[float(start[0]), float(start[1])]] + points
    total = 0.0
    for a, b in zip(points, points[1:]):
        total += float(np.hypot(b[0] - a[0], b[1] - a[1]))
    return round(total, 3)


def validate_zone(polygon_xy, far_plane_m, poi_xy=None, obstacles=None,
                  start_pose=None, strategy="reference", partial=None,
                  gt_debug=False):
    """Validate a map polygon WITHOUT publishing, moving or heavy compute.

    Reuses the zone planner (marge 0,42 m, allées 60 % — inchangées).
    strategy: "reference" (plan_zone_follow, P0), "optimized" (P3 :
    orientation adaptative + détours vérifiés, cf. zone_traj_opt) ou
    "adaptive" (V4.8 : multi-stratégies + scan partiel + repositionnement
    de départ, cf. zone_adaptive).
    partial (V4.8, strategy adaptive) : None/défaut = scan partiel autorisé ;
    False = exige un parcours complet de la zone.
    Returns a JSON-ready dict; ok is False with a code + operator message
    when the planner refuses. Never raises for a refusal.
    """
    polygon = [[float(p[0]), float(p[1])] for p in polygon_xy]
    if len(polygon) < 3:
        return {"ok": False, "code": "invalid_polygon",
                "message": "The selection needs at least 3 vertices."}
    side_min, side_max = polygon_size_m(polygon)
    if side_min < MIN_ZONE_SIZE_M:
        return {"ok": False, "code": "too_small",
                "message": f"Zone too small: side {side_min:.2f} m, "
                           f"minimum {MIN_ZONE_SIZE_M:.1f} m. Widen the "
                           "selection.",
                "size_xy_m": [round(side_min, 3), round(side_max, 3)]}
    if side_max > MAX_ZONE_SIZE_M:
        return {"ok": False, "code": "too_large",
                "message": f"Zone too large: side {side_max:.2f} m, "
                           f"maximum {MAX_ZONE_SIZE_M:.1f} m. Reduce the "
                           "selection.",
                "size_xy_m": [round(side_min, 3), round(side_max, 3)]}
    if obstacles is None:
        if gt_debug:
            from g1_recon.zone_follow import obstacle_provider
            obstacles = obstacle_provider(gt_debug=True)
        else:
            return {
                "ok": False,
                "code": "perception_unavailable",
                "message": (
                    "A live RGB-D occupancy map is required; unknown space "
                    "cannot be treated as free."
                ),
                "size_xy_m": [round(side_min, 3), round(side_max, 3)],
            }
    try:
        if strategy == "adaptive":
            # V4.8 : générateur multi-stratégies + scan partiel — cherche
            # des trajectoires sûres (orientations, ordres, repositionnement
            # de départ, réduction de segments) avant de refuser. Mêmes
            # cercles et mêmes règles que P0/P3 (r + 0,77).
            from g1_recon.zone_adaptive import plan_zone_adaptive
            adaptive = plan_zone_adaptive(
                polygon, CAM_HEIGHT_M, CAM_PITCH_RAD, CAM_VFOV_DEG,
                far_plane_m=far_plane_m, obstacles=obstacles, poi_xy=poi_xy,
                start_pose=start_pose,
                partial=(True if partial is None else bool(partial)))
            adaptive["size_xy_m"] = [round(side_min, 3), round(side_max, 3)]
            return adaptive
        if strategy == "optimized":
            from g1_recon.zone_follow import (
                CAM_HEIGHT_M as _ZF_CAM_H,
                CAM_PITCH_RAD as _ZF_CAM_P,
                CAM_VFOV_DEG as _ZF_CAM_F,
            )
            from g1_recon.zone_traj_opt import plan_zone_route_optimized
            _route, info = plan_zone_route_optimized(
                polygon, _ZF_CAM_H, _ZF_CAM_P, _ZF_CAM_F,
                far_plane_m=far_plane_m, obstacles=obstacles, poi_xy=poi_xy,
                start_pose=start_pose)
            lanes = info["lanes"]
        else:
            clipped, info = plan_zone_follow(polygon, far_plane_m,
                                             poi_xy=poi_xy,
                                             obstacles=obstacles)
            lanes = split_lanes(clipped, info["lane_spacing_m"])
    except ValueError as error:
        code, message = friendly_plan_error(error)
        return {"ok": False, "code": code, "message": message,
                "size_xy_m": [round(side_min, 3), round(side_max, 3)],
                "obstacles": obstacle_list(obstacles)}
    d_near, d_far, half_width = camera_ground_footprint(
        CAM_HEIGHT_M, CAM_PITCH_RAD, CAM_VFOV_DEG, far_plane_m)
    if strategy == "optimized":
        waypoints_total = sum(len(lane) for lane in lanes)
        path_len = info["total_length_m"]
    else:
        waypoints_total = info["waypoints_total"]
        path_len = path_length_m(clipped, start=start_pose)
    return {
        "ok": True,
        "polygon_map": [[round(float(p[0]), 4), round(float(p[1]), 4)]
                        for p in polygon],
        "size_xy_m": [round(side_min, 3), round(side_max, 3)],
        "lanes": [[[round(float(x), 3), round(float(y), 3),
                    round(float(yaw), 3)] for x, y, yaw in lane]
                  for lane in lanes],
        "waypoints_total": waypoints_total,
        "lane_count": len(lanes),
        "lane_spacing_m": info["lane_spacing_m"],
        "footprint_half_width_m": round(half_width, 4),
        "path_length_m": path_len,
        "obstacles": obstacle_list(obstacles),
        "strategy": strategy,
    }


def obstacle_list(obstacles):
    """[(x, y, r)] -> JSON list with the planner clearance (drawn as seen)."""
    return [{"x": round(float(x), 3), "y": round(float(y), 3),
             "r": round(float(r), 3),
             "clearance_m": round(float(r) + CLEARANCE_M, 3)}
            for x, y, r in obstacles]


# ---------------------------------------------------------------------------
# Automatic zone proposal (selection assistée)


def propose_zone_around(x, y, obj=None, obstacles=None, far_plane_m=2.0,
                        max_side_m=MAX_ZONE_SIZE_M, default_side_m=None):
    """Smallest axis-aligned square zone centered on (x, y) that the planner
    accepts. Driven by real geometry: object footprint + driving ring
    (clearance) + observation distance. Grows until the EXISTING planner
    validates it; honest failure if nothing fits under max_side_m.

    A camera click may supply ``default_side_m`` to request a fixed-size
    suggestion. The polygon is returned even when planning rejects it, so
    the operator can adjust the handles without losing the clicked anchor.
    """
    if default_side_m is not None:
        side = float(default_side_m)
        if not MIN_ZONE_SIZE_M <= side <= min(float(max_side_m),
                                               MAX_ZONE_SIZE_M):
            raise ValueError(
                f"default zone side must be between {MIN_ZONE_SIZE_M:.1f} "
                f"and {min(float(max_side_m), MAX_ZONE_SIZE_M):.1f} m")
        polygon = clicked_zone_polygon((x, y), side)
        result = validate_zone(polygon, far_plane_m, poi_xy=[x, y],
                               obstacles=obstacles)
        result.setdefault(
            "polygon_map",
            [[round(float(px), 4), round(float(py), 4)]
             for px, py in polygon])
        result.setdefault("size_xy_m", [round(side, 3), round(side, 3)])
        result["proposed"] = True
        result["proposal_center_xy"] = [round(float(x), 3),
                                        round(float(y), 3)]
        result["proposal_side_m"] = round(side, 3)
        return result

    obj_r = footprint_radius(obj) if obj else 0.2
    base = 2.0 * (obj_r + CLEARANCE_M + PROPOSAL_OBSERVATION_STANDOFF_M)
    side = float(np.clip(base, 1.6, max_side_m))
    last = None
    for _ in range(8):
        half = side / 2.0
        polygon = [[x - half, y - half], [x + half, y - half],
                   [x + half, y + half], [x - half, y + half]]
        last = validate_zone(polygon, far_plane_m, poi_xy=[x, y],
                             obstacles=obstacles)
        if last.get("ok"):
            last["proposed"] = True
            last["proposal_center_xy"] = [round(float(x), 3),
                                          round(float(y), 3)]
            return last
        if last.get("code") not in ("too_narrow",):
            return last
        side = min(side + 0.5, max_side_m)
        if side >= max_side_m and last.get("code") == "too_narrow":
            break
    return last
