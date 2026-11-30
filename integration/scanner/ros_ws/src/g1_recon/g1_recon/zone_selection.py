"""Mission 9, step 2: operator zone selection geometry (pure, headless).

A rectangle drawn on the DISPLAYED image is projected onto the ground plane
(RANSAC on that image's depth, TF at the displayed timestamp) to give a
quadrilateral in `map`. Corners come from ray-plane intersection, never from
the (often invalid) corner depth. No ROS imports: unit-testable.
"""
import numpy as np

from g1_recon.operator_selection import (
    SelectionError,
    estimate_ground_plane,
    pixel_to_map,
)

MIN_ZONE_SIZE_M = 1.0
MAX_ZONE_SIZE_M = 6.0


class ZoneSelectionError(ValueError):
    """Raised for invalid zone selections (plane missing, size, rays)."""


def ground_points_from_depth(depth, intrinsics, map_to_camera, stride=4):
    """Subsampled depth image back-projected into map (Nx3 points)."""
    depth = np.asarray(depth, dtype=np.float64)
    height, width = depth.shape
    vs, us = np.mgrid[0:height:stride, 0:width:stride]
    z = depth[::stride, ::stride]
    valid = np.isfinite(z) & (z > 0.0)
    if not valid.any():
        return np.zeros((0, 3))
    fx, fy, cx, cy = (float(v) for v in intrinsics)
    dirs = np.stack([
        (us[valid] - cx) / fx,
        (vs[valid] - cy) / fy,
        np.ones(int(valid.sum())),
    ], axis=1)
    points_cam = z[valid][:, None] * dirs
    map_to_camera = np.asarray(map_to_camera, dtype=np.float64)
    return points_cam @ map_to_camera[:3, :3].T + map_to_camera[:3, 3]


def estimate_zone_ground_plane(depth, intrinsics, map_to_camera,
                               distance_threshold=0.006, seed=0):
    """Ground plane (normal, d) with n.x + d = 0, normal facing +z."""
    points = ground_points_from_depth(depth, intrinsics, map_to_camera)
    plane = estimate_ground_plane(points, distance_threshold=distance_threshold,
                                  seed=seed)
    if plane is None:
        raise ZoneSelectionError(
            "aucun plan de sol trouvé dans l'image affichée ; "
            "réessayez quand le sol est visible")
    return plane


def pixel_ray_to_map(x, y, intrinsics, map_to_camera):
    """Unit-ish ray direction in map for a pixel (optical frame, z forward)."""
    fx, fy, cx, cy = (float(v) for v in intrinsics)
    direction = np.array([
        (float(x) - cx) / fx,
        (float(y) - cy) / fy,
        1.0,
    ])
    map_to_camera = np.asarray(map_to_camera, dtype=np.float64)
    return map_to_camera[:3, :3] @ direction


def ray_plane_intersection(origin, direction, plane):
    """Intersection of a map ray with plane (normal, d), n.x + d = 0."""
    normal, d = plane
    denom = float(normal @ direction)
    if denom >= -1e-9:
        return None  # ray parallel to or pointing away from the ground
    t = -(float(normal @ origin) + float(d)) / denom
    if t <= 0.0:
        return None
    return np.asarray(origin) + t * np.asarray(direction)


def oriented_rect_sides(polygon):
    """Sides of the minimum-area oriented rectangle around 4+ ground points.

    An axis-aligned bounding box under-measures a rotated footprint; the
    min-area rectangle over the polygon edge directions does not (measured:
    identical here for a front-facing view, correct for yawed views).
    """
    points = np.asarray(polygon, dtype=np.float64)[:, :2]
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
    return best[1], best[2]


def project_rectangle_to_map(rect_px, depth, intrinsics, map_to_camera,
                             plane=None, min_size_m=MIN_ZONE_SIZE_M,
                             max_size_m=MAX_ZONE_SIZE_M):
    """Rectangle in image pixels -> 4 ordered corners on the ground in map.

    rect_px is (x0, y0, x1, y1), any corner order. Returns a dict with the
    ordered polygon and its min-area oriented rectangle sides in map; raises
    ZoneSelectionError on invalid selections (size outside [1, 6] m, ray
    misses, no plane). NB: the camera looks down at 0.83 rad, so the ground
    is heavily foreshortened: 100 screen pixels are only ~0.3 m of ground.
    """
    x0, y0, x1, y1 = (float(v) for v in rect_px)
    if x0 > x1:
        x0, x1 = x1, x0
    if y0 > y1:
        y0, y1 = y1, y0
    corners_px = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    if plane is None:
        plane = estimate_zone_ground_plane(depth, intrinsics, map_to_camera)
    origin = np.asarray(map_to_camera, dtype=np.float64)[:3, 3]
    polygon = []
    for px, py in corners_px:
        direction = pixel_ray_to_map(px, py, intrinsics, map_to_camera)
        point = ray_plane_intersection(origin, direction, plane)
        if point is None:
            raise ZoneSelectionError(
                f"le coin pixel ({px:.0f}, {py:.0f}) ne touche pas le sol ; "
                f"tracez la zone plus bas dans l'image (plus proche du robot)")
        polygon.append(point)
    polygon = np.asarray(polygon)
    side_min, side_max = oriented_rect_sides(polygon)
    if side_min < min_size_m:
        raise ZoneSelectionError(
            f"zone too narrow on the ground: side {side_min:.2f} m, "
            f"minimum {min_size_m:.1f} m; draw a larger rectangle on screen "
            f"(at this distance, half the image is needed)")
    if side_max > max_size_m:
        raise ZoneSelectionError(
            f"zone too large on the ground: side {side_max:.2f} m, "
            f"maximum {max_size_m:.1f} m; draw a smaller rectangle")
    return {
        "polygon": polygon,
        "size_xy_m": [float(side_min), float(side_max)],
        "plane": (np.asarray(plane[0]).tolist(), float(plane[1])),
    }


def point_of_interest_map(x, y, depth, intrinsics, map_to_camera, plane=None):
    """Optional point of interest: ground hit preferred, depth fallback."""
    if plane is None:
        plane = estimate_zone_ground_plane(depth, intrinsics, map_to_camera)
    origin = np.asarray(map_to_camera, dtype=np.float64)[:3, 3]
    direction = pixel_ray_to_map(x, y, intrinsics, map_to_camera)
    point = ray_plane_intersection(origin, direction, plane)
    if point is not None:
        return point, "ground_plane"
    raise ZoneSelectionError(
        f"point of interest pixel ({x:.0f},{y:.0f}) does not hit the ground")
