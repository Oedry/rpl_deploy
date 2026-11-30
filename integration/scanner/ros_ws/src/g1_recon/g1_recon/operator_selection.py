"""Pure operator-selection geometry helpers.

These functions turn a clicked pixel plus the depth, intrinsics and TF of
THE displayed image into a 3D point in `map`, estimate a ground plane and
build the selection cylinder. No ROS imports: unit-testable headless.
"""
import math

import numpy as np


class SelectionError(ValueError):
    """Raised for invalid operator clicks (no depth, out of frame...)."""


def median_depth(depth, x, y, window=7):
    """Median depth over a window; None if fewer than 7 valid samples.

    depth is a float32 image in metres; invalid pixels are NaN or <= 0.
    """
    depth = np.asarray(depth, dtype=np.float64)
    height, width = depth.shape
    half = window // 2
    px, py = int(x), int(y)
    if not (0 <= px < width and 0 <= py < height):
        raise SelectionError(f"pixel ({px},{py}) outside the image")
    x0, x1 = max(0, px - half), min(width, px + half + 1)
    y0, y1 = max(0, py - half), min(height, py + half + 1)
    patch = depth[y0:y1, x0:x1].reshape(-1)
    valid = patch[np.isfinite(patch) & (patch > 0.0)]
    if len(valid) < 7:
        return None
    return float(np.median(valid))


# Measured 2026-11-27 (EXPORT-FIX P1): a click whose median window mixes
# object and background (silhouette) or lands on bare floor projected the
# target up to 0.79 m away from the object; the object scan then orbited a
# phantom point and the reconstruction failed or produced garbage.
DEPTH_SPREAD_MAX_M = 0.05   # object face noise sigma=0.0025*z^2 ~ few mm
BARE_FLOOR_MAX_Z_M = 0.02   # clicked surface at floor level = bare floor


def robust_click_depth(depth, x, y, window=7):
    """Depth for an object click, rejecting ambiguous or bare-floor clicks.

    Returns the median depth of the window, or raises SelectionError when:
    - fewer than 7 valid samples (no surface);
    - the valid depths in the window span more than DEPTH_SPREAD_MAX_M
      (foreground/background mix on a silhouette);
    - the sampled surface sits at floor level (z <= BARE_FLOOR_MAX_Z_M in
      camera-height-corrected terms is decided by the caller; here the raw
      depth spread only). The floor check itself lives in
      `reject_bare_floor_click` once the point is projected in map.
    """
    depth = np.asarray(depth, dtype=np.float64)
    height, width = depth.shape
    half = window // 2
    px, py = int(x), int(y)
    if not (0 <= px < width and 0 <= py < height):
        raise SelectionError(f"pixel ({px},{py}) outside the image")
    x0, x1 = max(0, px - half), min(width, px + half + 1)
    y0, y1 = max(0, py - half), min(height, py + half + 1)
    patch = depth[y0:y1, x0:x1].reshape(-1)
    valid = patch[np.isfinite(patch) & (patch > 0.0)]
    if len(valid) < 7:
        return None
    median = float(np.median(valid))
    spread = float(valid.max() - valid.min())
    if spread > DEPTH_SPREAD_MAX_M:
        raise SelectionError(
            f"profondeur ambiguë au clic (étendue {spread*1000:.0f} mm dans "
            "la fenêtre) : cliquez au centre de l'objet, pas sur son bord")
    return median


def reject_bare_floor_click(point_xyz_m):
    """Refuse an object click whose surface is at floor level.

    Measured failure mode (2026-11-27): the operator click projected onto
    the bare floor (z = 2e-07 m) 0.79 m from the object; the scan orbited
    the empty point and the reconstruction failed. An object scan needs an
    OBJECT: its top surface must stand above the floor.
    """
    if float(point_xyz_m[2]) <= BARE_FLOOR_MAX_Z_M:
        raise SelectionError(
            f"le clic est sur le sol nu (z = {float(point_xyz_m[2])*1000:.0f}"
            " mm) : cliquez sur l'objet, pas sur le sol")


def pixel_to_map(x, y, depth_m, intrinsics, map_to_camera):
    """3D point in map from a pixel, its z-depth and map->camera matrix.

    `intrinsics` is (fx, fy, cx, cy) from CameraInfo K; `map_to_camera`
    is a 4x4 matrix taking camera optical-frame points to map.
    The conventions match the TSDF reconstruction: pixel rays
    [(u-cx)/fx, (v-cy)/fy, 1] scaled by the plane z-depth.
    """
    if depth_m is None:
        raise SelectionError("click has no valid depth")
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    map_to_camera = np.asarray(map_to_camera, dtype=np.float64)
    direction = np.array([
        (float(x) - intrinsics[2]) / intrinsics[0],
        (float(y) - intrinsics[3]) / intrinsics[1],
        1.0,
    ])
    camera_point = float(depth_m) * direction
    point = map_to_camera[:3, :3] @ camera_point + map_to_camera[:3, 3]
    return point


def estimate_ground_plane(points, distance_threshold=0.006, iterations=200,
                          seed=0):
    """RANSAC on the largest near-horizontal plane; returns (normal, d).

    The normal faces +z. Returns None when fewer than 50 valid points or
    when no plane has a mostly-horizontal normal.
    """
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 50:
        return None
    rng = np.random.RandomState(seed)
    best = None
    best_count = 0
    for _ in range(iterations):
        sample = points[rng.randint(0, len(points), size=3)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            continue
        normal = normal / norm
        if abs(normal[2]) < 0.8:
            continue
        if normal[2] < 0.0:
            normal = -normal
        d = -float(normal @ sample[0])
        distances = np.abs(points @ normal + d)
        count = int((distances <= distance_threshold).sum())
        if count > best_count:
            best_count = count
            best = (normal, d)
    if best is None or best_count < max(50, len(points) // 10):
        return None
    return best


def selection_cylinder_keep(points, center_xy, radius, ground_z=None,
                            min_height_above_ground_m=0.6):
    """Boolean mask of points inside the operator selection cylinder.

    The cylinder spans `min_height_above_ground_m` above the ground plane
    (down to the ground itself) and reaches z=inf; ground_z=None keeps all
    heights.
    """
    points = np.asarray(points, dtype=np.float64)
    radial = np.hypot(
        points[:, 0] - float(center_xy[0]),
        points[:, 1] - float(center_xy[1]),
    )
    keep = radial <= float(radius)
    if ground_z is not None:
        keep &= points[:, 2] <= float(ground_z) + float(
            min_height_above_ground_m
        )
    return keep
