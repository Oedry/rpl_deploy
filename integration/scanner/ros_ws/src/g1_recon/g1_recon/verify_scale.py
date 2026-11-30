#!/usr/bin/env python3
from g1_recon.g1_paths import G1_SCANNER_ROOT  # intégration rpl_deploy (M5b)
import argparse
import math
from pathlib import Path

import numpy as np
import open3d as o3d
import yaml

SURFACE_P95_THRESHOLD_MM = 6.0
COMPLETENESS_TOLERANCE_M = 0.005


def sample_box_surface(center, dimensions, samples=20000, seed=0,
                       include_bottom=False):
    """Seeded samples on the box faces, counts proportional to face area
    (the overall score is then a fraction of the sampled surface).

    The bottom face is excluded by default: a box resting on the floor can
    never show it to the camera, so it is not part of the externally
    visible ground truth (mission 6 definition); include_bottom=True
    restores all 6 faces. For a convex box this is exactly the surface an
    mj_ray sweep can hit; the mj_ray variant stays in
    scripts/complex_object_metrics.py for arbitrary shapes.
    """
    rng = np.random.default_rng(seed)
    center = np.asarray(center, dtype=np.float64)
    half = np.asarray(dimensions, dtype=np.float64) * 0.5
    if samples < 6 or np.any(half <= 0):
        raise ValueError("need samples >= 6 and positive dimensions")
    face_names = ["bottom", "front_y-", "back_y+", "left_x-", "right_x+", "top"]
    face_areas = np.array([
        dimensions[0] * dimensions[1],
        dimensions[0] * dimensions[2],
        dimensions[0] * dimensions[2],
        dimensions[1] * dimensions[2],
        dimensions[1] * dimensions[2],
        dimensions[0] * dimensions[1],
    ])
    if not include_bottom:
        keep = [i for i, name in enumerate(face_names) if name != "bottom"]
        face_names = [face_names[i] for i in keep]
        face_areas = face_areas[keep]
    counts = np.floor(face_areas / face_areas.sum() * samples).astype(int)
    for i in np.argsort(face_areas, kind="stable")[: samples - counts.sum()]:
        counts[i] += 1
    points = []
    labels = []
    for index, name in enumerate(face_names):
        u = rng.uniform(-1.0, 1.0, size=(int(counts[index]), 3))
        if name == "bottom":
            u[:, 2] = -1.0
        elif name == "top":
            u[:, 2] = 1.0
        elif name == "front_y-":
            u[:, 1] = -1.0
        elif name == "back_y+":
            u[:, 1] = 1.0
        elif name == "left_x-":
            u[:, 0] = -1.0
        else:
            u[:, 0] = 1.0
        points.append(center + u * half)
        labels.append(np.full(int(counts[index]), index, dtype=np.int32))
    return (np.concatenate(points), np.concatenate(labels), face_names)


def evaluate_completeness(mesh, ground_truth_path, tolerance_m=COMPLETENESS_TOLERANCE_M,
                          samples=20000, seed=0):
    """Fraction of ground-truth surface samples with a mesh vertex within
    tolerance (same GT-to-mesh logic as scripts/complex_object_metrics.py),
    overall and per box face. completeness_5mm is the mandated metric;
    completeness_2mm and per-face p95 are reported because the 5 mm
    tolerance does not separate a rough "flake" mesh from a clean one
    (measured on the G0 baseline: 0.98 at 5 mm but 0.72 at 2 mm)."""
    ground_truth = yaml.safe_load(Path(ground_truth_path).read_text())
    obj = ground_truth["object"]
    points, face_index, face_names = sample_box_surface(
        obj["position_xyz_m"], obj["dimensions_xyz_m"], samples=samples, seed=seed)
    tree = o3d.geometry.KDTreeFlann(mesh)
    distances = np.empty(len(points))
    for i, point in enumerate(points):
        _, _, d2 = tree.search_knn_vector_3d(point, 1)
        distances[i] = math.sqrt(d2[0]) if d2 else np.inf
    hit = distances < tolerance_m
    result = {
        "tolerance_m": tolerance_m,
        "gt_samples": int(len(points)),
        "completeness_5mm": round(float(hit.mean()), 4),
        "completeness_2mm": round(float((distances < 0.002).mean()), 4),
        "per_face": {
            name: round(float(hit[face_index == i].mean()), 4)
            for i, name in enumerate(face_names)
        },
        "per_face_p95_mm": {
            name: round(float(np.percentile(distances[face_index == i], 95) * 1000), 2)
            for i, name in enumerate(face_names)
        },
    }
    print(f"completeness_5mm={result['completeness_5mm']}")
    print(f"completeness_2mm={result['completeness_2mm']}")
    for name, value in result["per_face"].items():
        print(f"completeness_face_{name}={value}")
    return result


def point_to_box_surface_distances(points, center, dimensions):
    points = np.asarray(points, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64)
    half_size = np.asarray(dimensions, dtype=np.float64) * 0.5
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError("mesh vertices must be a non-empty Nx3 array")
    if np.any(half_size <= 0):
        raise ValueError("box dimensions must be positive")

    local = np.abs(points - center)
    outside = np.maximum(local - half_size, 0.0)
    distances = np.linalg.norm(outside, axis=1)
    inside = np.all(outside == 0.0, axis=1)
    distances[inside] = np.min(half_size - local[inside], axis=1)
    return distances


def evaluate_surface_accuracy(mesh, ground_truth_path):
    ground_truth = yaml.safe_load(ground_truth_path.read_text())
    obj = ground_truth["object"]
    distances_mm = point_to_box_surface_distances(
        np.asarray(mesh.vertices),
        obj["position_xyz_m"],
        obj["dimensions_xyz_m"],
    ) * 1000.0
    p95_mm = float(np.percentile(distances_mm, 95))
    result = {
        "p95_mm": p95_mm,
        "median_mm": float(np.median(distances_mm)),
        "max_mm": float(np.max(distances_mm)),
        "threshold_mm": SURFACE_P95_THRESHOLD_MM,
        "passed": p95_mm <= SURFACE_P95_THRESHOLD_MM,
    }
    print(f"analytic_surface_p95_mm={result['p95_mm']:.3f}")
    print(f"analytic_surface_median_mm={result['median_mm']:.3f}")
    print(f"analytic_surface_max_mm={result['max_mm']:.3f}")
    print(f"analytic_surface_p95_threshold_mm={SURFACE_P95_THRESHOLD_MM:.3f}")
    print(
        "analytic_surface_p95_verification="
        + ("PASS" if result["passed"] else "FAIL")
    )
    return result


def _mesh_surface_distances(points, mesh):
    """Distance of each query point to the mesh SURFACE (triangles), not to
    the nearest vertex: a dense flake cloud must not pass a completeness
    check done on vertices alone (G1b, measured on the 2026-11-22 mesh)."""
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return scene.compute_distance(
        o3d.core.Tensor(np.asarray(points, dtype=np.float32))
    ).numpy()


def evaluate_visual_metrics(mesh, ground_truth_path, samples=30000, seed=0):
    """Metrics that see what the eye sees (G1b): surface-based completeness,
    per-face planarity, holes and density. All GT-to-mesh distances go to the
    mesh TRIANGLE surface via raycasting, never to the nearest vertex."""
    ground_truth = yaml.safe_load(Path(ground_truth_path).read_text())
    obj = ground_truth["object"]
    center = obj["position_xyz_m"]
    dims = np.asarray(obj["dimensions_xyz_m"], dtype=np.float64)
    points, face_index, face_names = sample_box_surface(
        center, dims, samples=samples, seed=seed)
    gt_surface_mm = _mesh_surface_distances(points, mesh) * 1000.0
    visible_area_mm2 = float(
        dims[0] * dims[1] + 2 * dims[0] * dims[2] + 2 * dims[1] * dims[2]
    ) * 1e6

    per_face = {}
    for i, name in enumerate(face_names):
        d = gt_surface_mm[face_index == i]
        per_face[name] = {
            "completeness_5mm": round(float((d < 5.0).mean()), 4),
            "completeness_2mm": round(float((d < 2.0).mean()), 4),
            "rms_mm": round(float(np.sqrt((d ** 2).mean())), 2),
            "p95_mm": round(float(np.percentile(d, 95)), 2),
        }
    vertices = np.asarray(mesh.vertices)
    vertex_outlier_mm = point_to_box_surface_distances(
        vertices, center, dims) * 1000.0
    triangles = np.asarray(mesh.triangles)
    edges = np.sort(np.concatenate([
        triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]],
    ]), axis=1)
    _, edge_counts = np.unique(edges, axis=0, return_counts=True)
    _, cluster_sizes = np.unique(
        np.asarray(mesh.cluster_connected_triangles()[0]), return_counts=True)
    result = {
        "surface_completeness_5mm": round(float((gt_surface_mm < 5.0).mean()), 4),
        "surface_completeness_2mm": round(float((gt_surface_mm < 2.0).mean()), 4),
        "surface_p95_mm": round(float(np.percentile(gt_surface_mm, 95)), 2),
        "hole_area_fraction_5mm": round(float((gt_surface_mm > 5.0).mean()), 4),
        "per_face": per_face,
        "border_edges": int((edge_counts == 1).sum()),
        "connected_components": int(len(cluster_sizes)),
        "triangles_per_mm2": round(float(len(triangles) / visible_area_mm2), 4),
        "vertex_outliers_5mm": round(float((vertex_outlier_mm > 5.0).mean()), 4),
    }
    print(f"surface_completeness_5mm={result['surface_completeness_5mm']}")
    print(f"surface_completeness_2mm={result['surface_completeness_2mm']}")
    print(f"surface_p95_mm={result['surface_p95_mm']}")
    print(f"hole_area_fraction_5mm={result['hole_area_fraction_5mm']}")
    print(f"border_edges={result['border_edges']}")
    print(f"connected_components={result['connected_components']}")
    print(f"triangles_per_mm2={result['triangles_per_mm2']}")
    print(f"vertex_outliers_5mm={result['vertex_outliers_5mm']}")
    for name, face in result["per_face"].items():
        print(
            f"visual_face_{name}: 5mm={face['completeness_5mm']} "
            f"2mm={face['completeness_2mm']} rms={face['rms_mm']}mm "
            f"p95={face['p95_mm']}mm"
        )
    return result


def verify_scale(mesh, ground_truth_path, threshold_mm=5.0):
    ground_truth = yaml.safe_load(ground_truth_path.read_text())
    expected = np.array(
        ground_truth["object"]["dimensions_xyz_m"],
        dtype=np.float64,
    )
    obb = mesh.get_oriented_bounding_box()
    obb_extents = np.sort(np.asarray(obb.extent))[::-1]
    aabb = mesh.get_axis_aligned_bounding_box()
    aabb_extents = np.sort(
        np.asarray(aabb.max_bound) - np.asarray(aabb.min_bound)
    )[::-1]
    # V3: for a rotational target (scene cylinder) the OBB is degenerate
    # (any yaw is equally "oriented", the PCA box tilts and overestimates:
    # measured d14 167x136x131 vs AABB 131x131x161 on the same mesh); the
    # scene primitives are axis-aligned by construction, so the map-frame
    # AABB is the canonical measure there. Legacy box scenes keep the OBB.
    scene_target = None
    if ground_truth.get("scene"):
        scene_target = next(
            (o for o in ground_truth["scene"]["objects"].values()
             if o.get("role") == "target"),
            None,
        )
    if scene_target and "radius_m" in scene_target:
        measured = aabb_extents
    else:
        measured = obb_extents
    expected_sorted = np.sort(expected)[::-1]
    errors_m = measured - expected_sorted
    errors_mm = errors_m * 1000.0
    passed = bool(np.all(np.abs(errors_mm) <= threshold_mm))
    points = np.asarray(mesh.vertices)
    centered = points - points.mean(axis=0)
    eigenvalues, eigenvectors = np.linalg.eigh(
        centered.T @ centered / len(centered)
    )
    axes = eigenvectors[:, np.argsort(eigenvalues)[::-1]]
    projected = centered @ axes
    robust = np.sort(
        np.percentile(projected, 99.7, axis=0)
        - np.percentile(projected, 0.3, axis=0)
    )[::-1]
    aabb = np.sort(points.max(axis=0) - points.min(axis=0))[::-1]
    print(
        "robust_pca_percentile_dims_mm="
        f"{robust[0] * 1000:.3f},{robust[1] * 1000:.3f},{robust[2] * 1000:.3f}"
    )
    print(
        "robust_aabb_dims_mm="
        f"{aabb[0] * 1000:.3f},{aabb[1] * 1000:.3f},{aabb[2] * 1000:.3f}"
    )
    print(
        "axis_errors_mm="
        f"{errors_mm[0]:.3f},{errors_mm[1]:.3f},{errors_mm[2]:.3f}"
    )
    print(
        "measured_xyz_sorted_mm="
        f"{measured[0] * 1000:.3f},{measured[1] * 1000:.3f},{measured[2] * 1000:.3f}"
    )
    print(
        "obb_extents_mm="
        f"{obb_extents[0] * 1000:.3f},{obb_extents[1] * 1000:.3f},"
        f"{obb_extents[2] * 1000:.3f}"
    )
    print(
        "aabb_extents_mm="
        f"{aabb_extents[0] * 1000:.3f},{aabb_extents[1] * 1000:.3f},"
        f"{aabb_extents[2] * 1000:.3f}"
    )
    print(
        "expected_xyz_sorted_mm="
        f"{expected_sorted[0] * 1000:.3f},{expected_sorted[1] * 1000:.3f},{expected_sorted[2] * 1000:.3f}"
    )
    print(f"threshold_mm={threshold_mm:.3f}")
    print("scale_verification=" + ("PASS" if passed else "FAIL"))
    return passed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mesh")
    parser.add_argument("ground_truth")
    parser.add_argument("--surface-p95", action="store_true")
    args = parser.parse_args()
    mesh = o3d.io.read_triangle_mesh(args.mesh)
    if mesh.is_empty():
        raise SystemExit(f"mesh is empty: {args.mesh}")
    if args.surface_p95:
        result = evaluate_surface_accuracy(mesh, Path(args.ground_truth))
        if not result["passed"]:
            raise SystemExit(1)
        return
    cfg = yaml.safe_load(Path(f"{G1_SCANNER_ROOT}/config/recon.yaml").read_text())
    threshold_mm = float(cfg["reconstruction"]["scale_error_threshold_mm"])
    if not verify_scale(mesh, Path(args.ground_truth), threshold_mm):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
