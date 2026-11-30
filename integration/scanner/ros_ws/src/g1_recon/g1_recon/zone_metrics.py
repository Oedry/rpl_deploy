"""Mission 9, step 3: zone-level evaluation against the scene ground truth.

Ground truth is used ONLY here, for evaluation. All distances are
GT-sample -> mesh SURFACE via raycasting (never nearest vertex).
"""
import math

import numpy as np
import open3d as o3d
import yaml


def _mesh_surface_distances(points, mesh):
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    query = o3d.core.Tensor(np.asarray(points, dtype=np.float32))
    return scene.compute_distance(query).numpy()


def _sample_box(center, dims, samples, rng):
    half = np.asarray(dims) / 2.0
    faces = np.asarray([0, 1, 2])
    areas = np.array([dims[1] * dims[2], dims[0] * dims[2], dims[0] * dims[1]])
    weights = areas / areas.sum()
    face_counts = rng.multinomial(samples, weights)
    points = []
    for axis in range(3):
        n = int(face_counts[axis])
        if n == 0:
            continue
        others = faces[faces != axis]
        uv = rng.uniform(-1.0, 1.0, size=(n, 2)) * half[others]
        side = rng.choice((-1.0, 1.0), size=(n, 1))
        block = np.zeros((n, 3))
        block[:, others] = uv
        block[:, axis] = half[axis] * side[:, 0]
        points.append(block)
    if not points:
        return np.zeros((0, 3))
    points = np.concatenate(points)
    points += np.asarray(center)
    return points


def _sample_cylinder_ogive(obj, samples, rng):
    radius = float(obj["radius_m"])
    height = float(obj["height_m"])
    ogive_r, ogive_h = (float(v) for v in obj["ogive_semi_axes_m"])
    x, y = obj["position_xy_m"]
    # Lateral surface ~ 2*pi*r*h; ogive ~ 4*pi/3*a*b*c -> half of it sticks
    # out of the cylinder top (the lower half overlaps the cylinder).
    lat_area = 2 * math.pi * radius * height
    ogive_area = 0.5 * (4 * math.pi * ogive_r * ogive_r * ogive_h)
    n_lat = int(samples * lat_area / (lat_area + ogive_area))
    n_ogive = samples - n_lat
    theta = rng.uniform(0.0, 2 * math.pi, size=n_lat)
    z = rng.uniform(0.0, height, size=n_lat)
    lateral = np.stack([
        x + radius * np.cos(theta),
        y + radius * np.sin(theta),
        z,
    ], axis=1)
    # Ogive: upper half ellipsoid, parametrised by direction.
    direction = rng.normal(size=(n_ogive, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    direction = np.abs(direction)  # upper half
    ogive = np.stack([
        x + ogive_r * direction[:, 0],
        y + ogive_r * direction[:, 1],
        height + ogive_h * direction[:, 2],
    ], axis=1)
    return np.concatenate([lateral, ogive])


def sample_zone_ground_truth(gt, samples=40000, seed=0):
    """GT surface points of the whole zone: ground inside the zone polygon
    bounds plus every declared object. Ground carries 50 % of the samples."""
    rng = np.random.default_rng(seed)
    zone = gt["zone"]
    ground = np.stack([
        rng.uniform(zone["x_min"], zone["x_max"], size=samples // 2),
        rng.uniform(zone["y_min"], zone["y_max"], size=samples // 2),
        np.zeros(samples // 2),
    ], axis=1)
    objects = gt["objects"]
    object_points = []
    for name, obj in objects.items():
        if name == "wall":
            center = obj["position_xyz_m"]
            # Wall sits on the ground: sample only the part above z=0.
            full = _sample_box(
                center, obj["dimensions_xyz_m"], samples // (2 * 5), rng)
            object_points.append(full[full[:, 2] >= 0.0])
            continue
        if obj["type"] == "box":
            center = list(obj["position_xy_m"]) + [
                obj["dimensions_xyz_m"][2] / 2.0]
            object_points.append(_sample_box(
                center, obj["dimensions_xyz_m"], samples // (2 * 5), rng))
        elif obj["type"] == "cylinder_with_ogive":
            object_points.append(_sample_cylinder_ogive(
                obj, samples // (2 * 5), rng))
    return ground, np.concatenate(object_points) if object_points \
        else np.zeros((0, 3))


def zone_surface_metrics(mesh, gt_path, samples=40000, seed=0):
    """p95 and completeness of GT (ground included) to mesh surface."""
    gt = yaml.safe_load(open(gt_path).read())
    ground, objects = sample_zone_ground_truth(gt, samples=samples, seed=seed)
    all_points = np.concatenate([ground, objects])
    distances_mm = _mesh_surface_distances(all_points, mesh) * 1000.0
    return {
        "p95_surface_mm": float(np.percentile(distances_mm, 95)),
        "median_surface_mm": float(np.median(distances_mm)),
        "completeness_15mm": float((distances_mm <= 15.0).mean()),
    }


def _cluster_dims(mesh, obj, ground_z=0.0):
    """Axis-aligned extents of mesh vertices inside the inflated GT AABB.

    The z lower bound is clamped just above the ground plane so the ground
    plate vertices never join the object cluster.
    """
    vertices = np.asarray(mesh.vertices)
    center = list(obj["position_xy_m"]) + [obj["dimensions_xyz_m"][2] / 2.0]
    dims = np.asarray(obj["dimensions_xyz_m"])
    margin = 0.05
    low = np.asarray(center) - dims / 2.0 - margin
    high = np.asarray(center) + dims / 2.0 + margin
    low[2] = max(low[2], ground_z + 0.005)
    inside = np.all((vertices >= low) & (vertices <= high), axis=1)
    selected = vertices[inside]
    if len(selected) < 50:
        return None
    extents = selected.max(axis=0) - selected.min(axis=0)
    # Zone objects sit on the ground: the z extent is measured from the
    # ground plane (their bottom face is fused with the ground in the mesh).
    extents[2] = float(selected[:, 2].max()) - ground_z
    centroid = selected.mean(axis=0)
    return extents, centroid, len(selected)


def zone_reference_errors(mesh, gt_path, max_dimension_error_mm=10.0,
                          max_distance_error_pct=2.0):
    """Dimension errors per reference crate and centre-distance errors."""
    gt = yaml.safe_load(open(gt_path).read())
    objects = gt["objects"]
    results = {"objects": {}, "distances": {}}
    centroids = {}
    for name in ("caisse_1", "caisse_2", "caisse_3"):
        obj = objects.get(name)
        if obj is None:
            continue
        out = _cluster_dims(mesh, obj)
        if out is None:
            results["objects"][name] = {"error": "too few mesh vertices"}
            continue
        extents, centroid, count = out
        dims = np.asarray(obj["dimensions_xyz_m"])
        results["objects"][name] = {
            "dimension_errors_mm": [
                round(float((extents[i] - dims[i]) * 1000.0), 2)
                for i in range(3)
            ],
            "vertices": int(count),
        }
        centroids[name] = centroid
    for pair, expected in gt.get("reference_distances_m", {}).items():
        a, b = pair.split("-")
        if a in centroids and b in centroids:
            measured = float(np.linalg.norm(centroids[a] - centroids[b]))
            results["distances"][pair] = {
                "expected_m": float(expected),
                "measured_m": round(measured, 4),
                "error_pct": round(
                    abs(measured - float(expected)) / float(expected) * 100.0,
                    2),
            }
    return results


def evaluate_zone(mesh, gt_path, samples=40000, seed=0):
    metrics = zone_surface_metrics(mesh, gt_path, samples=samples, seed=seed)
    metrics["reference_errors"] = zone_reference_errors(mesh, gt_path)
    return metrics
