"""Mission 9, step 4: zone coverage trajectory (pure planning).

- camera ground footprint from the real camera height, tilt, fov and the
  far_plane_m READ from config (values are passed in, never assumed);
- parallel lanes with 60 % overlap, heading along the lane;
- safety margin 0.42 m from zone edges and known obstacles;
- a ring around the point of interest, when there is one;
- return to the start pose for drift measurement by loop closure.
"""

from __future__ import annotations

import math

SAFETY_MARGIN_M = 0.42
LANE_OVERLAP = 0.60
RING_VIEWS = 8
RING_RADIUS_M = 0.8

# Rayon robot mesuré sur le modèle RPL 29 DOF (M5a, integration/tools/
# m5a_footprint.py, integration/results/m5a/footprint_report.json) :
# debout 0.339 m, hanches écartées 0.362 m, épaules 0.396 m, balancement
# des jambes en marche 0.451-0.508 m. La valeur 0.35 héritée du scanner
# historique ne couvrait que la posture immobile. La valeur retenue couvre
# le transit (pire cas mesuré arrondi à 5 cm). Surcharge possible par
# G1_ROBOT_RADIUS_M.
import os as _os
ROBOT_RADIUS_M = float(
    _os.environ.get("G1_ROBOT_RADIUS_M", "0.55")
)


def camera_ground_footprint(cam_height_m, pitch_down_rad, vfov_deg,
                            far_plane_m, near_plane_m=0.01):
    """Ground footprint distances of a downward-tilted camera.

    Returns (d_near, d_far, half_width_at_far). d_near/d_far are horizontal
    distances from the camera ground projection to the nearest/farthest
    visible ground point; d_far is also capped by the slant-range
    far_plane_m. Raises when the far ray never reaches the ground within
    far_plane_m.
    """
    if cam_height_m <= 0:
        raise ValueError("camera height must be positive")
    half = math.radians(vfov_deg) / 2.0
    far_angle = pitch_down_rad - half
    if far_angle <= 0.0:
        raise ValueError(
            "the upper fov edge never reaches the ground within the tilt")
    d_far = cam_height_m / math.tan(far_angle)
    slant_cap = math.sqrt(max(far_plane_m ** 2 - cam_height_m ** 2, 0.0))
    d_far_capped = min(d_far, slant_cap)
    if d_far_capped <= 0.0:
        raise ValueError("far_plane_m shorter than the camera height")
    near_angle = pitch_down_rad + half
    d_near = cam_height_m / math.tan(near_angle) if near_angle < math.pi / 2 \
        else 0.0
    half_width = d_far_capped * math.tan(
        math.radians(_hfov_from_vfov(vfov_deg, 640, 480)) / 2.0)
    return d_near, d_far_capped, half_width


def _hfov_from_vfov(vfov_deg, width, height):
    """Horizontal fov from the vertical fov and the aspect ratio."""
    v = math.radians(vfov_deg)
    return math.degrees(
        2.0 * math.atan(math.tan(v / 2.0) * (width / height)))


def lane_spacing_m(half_width, overlap=LANE_OVERLAP):
    return 2.0 * half_width * (1.0 - overlap)


def plan_lanes(x_min, y_min, x_max, y_max, spacing, margin_m=SAFETY_MARGIN_M,
               obstacles=(), heading="x"):
    """Boustrophedon lanes inside the zone bbox, minus obstacle clearances.

    obstacles: iterable of (x, y, clearance_radius). A lane is split around
    each clearance circle. Returns a list of (x, y, yaw) waypoints with yaw
    along the lane direction.
    """
    lo_x, hi_x = x_min + margin_m, x_max - margin_m
    lo_y, hi_y = y_min + margin_m, y_max - margin_m
    if lo_x > hi_x or lo_y > hi_y:
        raise ValueError("zone too small for the safety margin")
    if heading != "x":
        raise ValueError("only x-heading lanes are implemented")
    ys = _lane_offsets(lo_y, hi_y, spacing)
    waypoints = []
    for index, y in enumerate(ys):
        forward = index % 2 == 0
        yaw = 0.0 if forward else math.pi
        segments = _clip_segment((lo_x, hi_x), y, obstacles)
        for seg_lo, seg_hi in segments:
            xs = _sample_axis(seg_lo, seg_hi)
            if not forward:
                xs = list(reversed(xs))
            for x in xs:
                waypoints.append((x, y, yaw))
    return waypoints


def _lane_offsets(lo, hi, spacing):
    offsets = []
    y = lo
    while True:
        offsets.append(y)
        if hi - y <= spacing / 2.0 or y + spacing > hi + 1e-9:
            break
        y += spacing
    if offsets[-1] < hi - 1e-9 and hi - offsets[-1] > spacing / 2.0:
        offsets.append(hi)
    return offsets


def _clip_segment(lo_hi, y, obstacles):
    """Split (lo, hi) around clearance circles, keeping only free parts."""
    segments = [list(lo_hi)]
    for ox, oy, clearance in obstacles:
        if abs(oy - y) >= clearance:
            continue
        half = math.sqrt(clearance ** 2 - (oy - y) ** 2)
        blocked_lo, blocked_hi = ox - half, ox + half
        nxt = []
        for seg in segments:
            if blocked_hi <= seg[0] or blocked_lo >= seg[1]:
                nxt.append(seg)
                continue
            if blocked_lo > seg[0]:
                nxt.append([seg[0], blocked_lo])
            if blocked_hi < seg[1]:
                nxt.append([blocked_hi, seg[1]])
        segments = [s for s in nxt if s[1] - s[0] > 1e-6]
    return segments


def _sample_axis(lo, hi, step=0.8):
    if hi - lo <= step:
        return [(lo + hi) / 2.0]
    count = max(2, int(math.ceil((hi - lo) / step)) + 1)
    return [lo + i * (hi - lo) / (count - 1) for i in range(count)]


def ring_waypoints(poi_xy, radius_m=RING_RADIUS_M, views=RING_VIEWS):
    """Ring around the point of interest, camera facing the POI."""
    waypoints = []
    for index in range(views):
        angle = 2.0 * math.pi * index / views
        x = poi_xy[0] + radius_m * math.cos(angle)
        y = poi_xy[1] + radius_m * math.sin(angle)
        yaw = math.atan2(poi_xy[1] - y, poi_xy[0] - x)
        waypoints.append((x, y, yaw))
    return waypoints


def plan_zone_route(zone_bbox, cam_height_m, pitch_down_rad, vfov_deg,
                    far_plane_m, obstacles=(), poi_xy=None,
                    start_pose=None, overlap=LANE_OVERLAP):
    """Full zone trajectory: lanes, optional POI ring, return to start."""
    d_near, d_far, half_width = camera_ground_footprint(
        cam_height_m, pitch_down_rad, vfov_deg, far_plane_m)
    spacing = lane_spacing_m(half_width, overlap)
    clearance = ROBOT_RADIUS_M + SAFETY_MARGIN_M
    # Dégagement depuis la SURFACE (r + 0,77), convention unifiée V4.7
    # (mission lot 2/3) — le rayon physique n'est plus ignoré.
    obstacle_circles = [(x, y, r + clearance) for x, y, r in obstacles]
    lanes = plan_lanes(zone_bbox[0], zone_bbox[1], zone_bbox[2], zone_bbox[3],
                       spacing, obstacles=obstacle_circles)
    route = list(lanes)
    if poi_xy is not None:
        route.extend(ring_waypoints(poi_xy))
    if start_pose is not None:
        route.append((float(start_pose[0]), float(start_pose[1]),
                      float(start_pose[2])))
    info = {
        "footprint": {"d_near_m": round(d_near, 4),
                      "d_far_m": round(d_far, 4),
                      "half_width_m": round(half_width, 4)},
        "lane_spacing_m": round(spacing, 4),
        "lane_count": len(_lane_offsets(zone_bbox[1] + SAFETY_MARGIN_M,
                                        zone_bbox[3] - SAFETY_MARGIN_M,
                                        spacing)),
        "waypoints": route,
    }
    return route, info
