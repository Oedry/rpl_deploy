"""V3 navigation helpers for the OBJECT scan (orbit) around obstacles.

Conventions (unchanged, mirrors zone_route.py):
  - SAFETY_MARGIN_M = 0.42 m, intangible;
  - the robot base keeps ROBOT_RADIUS_M + SAFETY_MARGIN_M from every
    free-standing obstacle CENTER (zone convention; for typical objects
    this is >= 0.42 m of surface clearance);
  - the scanned TARGET and the support it rests on are NOT navigation
    obstacles for the orbit: they are handled by the existing object
    keep-out convention (orbit > bounding_radius + min_depth, robot base
    never reaches the stack). Supports/obstacles standing FREE around the
    target use the full zone convention.

The scan center comes from the operator click, never from ground truth.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Sequence, Tuple

from g1_recon.zone_follow import obstacle_provider
from g1_recon.safety_geometry import CLEARANCE_M


def scene_ground_truth(*, gt_debug=False):
    """V3 scene ground truth (roles) for the active G1_SCENE_XML, or None.

    Used by scan_manager (bag ground_truth.yaml) and reconstruct.py
    (support separation): the file lives next to the scene xml and is
    never part of models/.
    """
    if not gt_debug:
        raise RuntimeError(
            "scene ground truth is diagnostic-only (gt_debug=false)"
        )
    import os
    import yaml
    from g1_recon.scene_registry import current_scene_xml
    scene_xml = current_scene_xml()[0]
    gt_path = Path(scene_xml).parent / "ground_truth.yaml"
    try:
        gt = yaml.safe_load(Path(gt_path).read_text())
    except (OSError, yaml.YAMLError):
        return None
    if gt and all("role" in obj for obj in gt.get("objects", {}).values()):
        return gt
    return None


def nav_obstacles(center_xy: Sequence[float], bounding_radius_m: float,
                  obstacles: Sequence[Tuple[float, float, float]] | None = None,
                  *, gt_debug: bool = False,
                  ) -> List[Tuple[float, float, float]]:
    """Obstacles relevant to the orbit.

    V3 ground truth (roles): everything EXCEPT the target stack — roles
    "target" and "support" (they rest under the scanned object and follow
    the object-orbit keep-out convention). Legacy scenes without roles:
    proximity rule (objects whose center is inside the target bounding
    sphere are the stack).
    """
    if obstacles is not None:
        cx, cy = float(center_xy[0]), float(center_xy[1])
        return [(x, y, r) for x, y, r in obstacles
                if math.hypot(x - cx, y - cy) > float(bounding_radius_m)]
    if not gt_debug:
        raise RuntimeError(
            "live perception obstacles are required; unknown space is not "
            "free (gt_debug=false)"
        )
    gt = scene_ground_truth(gt_debug=True)
    if gt:
        out = []
        for obj in gt["objects"].values():
            if obj["role"] in ("target", "support"):
                continue
            x, y = obj["position_xy_m"]
            if "radius_m" in obj:
                radius = float(obj["radius_m"])
            else:
                dims = obj["dimensions_xyz_m"]
                radius = max(dims[0], dims[1]) / 2.0
            out.append((float(x), float(y), radius))
        return out
    return nav_obstacles(center_xy, bounding_radius_m,
                         obstacles=obstacle_provider(gt_debug=True))


def avoid_point(point_xy: Tuple[float, float],
                obstacles: Sequence[Tuple[float, float, float]],
                clearance_m: float = CLEARANCE_M,
                ) -> Tuple[float, float, bool]:
    """Push a waypoint out of every obstacle clearance circle.

    Radial push from the violating obstacle center to clearance_m + 5 cm.
    Returns (x, y, moved). Never moves a point TOWARD another obstacle:
    pushes are applied iteratively until clear (bounded passes).
    """
    x, y = float(point_xy[0]), float(point_xy[1])
    moved = False
    for _ in range(8):
        violation = None
        for ox, oy, _radius in obstacles:
            d = math.hypot(x - ox, y - oy)
            if d < clearance_m:
                violation = (ox, oy, d)
                break
        if violation is None:
            break
        ox, oy, d = violation
        if d < 1e-9:
            # degenerate: push along +x
            x = ox + clearance_m + 0.05
        else:
            push = (clearance_m + 0.05 - d) / d
            x += (x - ox) * push
            y += (y - oy) * push
        moved = True
    return x, y, moved


def min_transit_radius(center_xy: Sequence[float],
                       obstacles: Sequence[Tuple[float, float, float]],
                       orbit_m: float,
                       max_look_m: float = 2.0) -> float:
    """Radius at which a transit arc around the target clears every NEAR
    obstacle circle: |d_i - R| >= clearance. Only obstacles whose clearance
    circle can intersect the transit band are considered (far obstacles are
    handled by waypoint pushes, never by absurd detours)."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    radius = float(orbit_m)
    near = [(ox, oy) for ox, oy, _ in obstacles
            if math.hypot(ox - cx, oy - cy) <= max_look_m]
    for _ in range(8):
        needed = radius
        for ox, oy in near:
            d = math.hypot(ox - cx, oy - cy)
            if abs(d - radius) < CLEARANCE_M:
                needed = max(needed, d + CLEARANCE_M)
        if needed <= radius + 1e-9:
            break
        radius = needed
    return radius
