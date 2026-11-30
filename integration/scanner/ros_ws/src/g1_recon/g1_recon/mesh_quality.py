"""Mesh quality metrics (geometry, topology, fidelity, composite Q).

Core of scripts/mesh_quality.py (thin CLI wrapper); imported by the V2
export step to write geometry/mesh_metrics.json. The composite formula is
frozen (see docs/LIVE.md, EXPORT-FIX 2026-11-27): weights fixed before
scoring the calibration meshes, never tuned per mesh.
"""
import numpy as np
import open3d as o3d

SAMPLES_PER_SIDE = 20000


def _boundary_and_nonmanifold(mesh):
    triangles = np.asarray(mesh.triangles)
    tri_edges = np.concatenate([
        triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    tri_edges.sort(axis=1)
    unique, counts = np.unique(tri_edges, axis=0, return_counts=True)
    boundary = unique[counts == 1]
    nonmanifold = unique[counts > 2]
    # boundary edge length
    vertices = np.asarray(mesh.vertices)
    if len(boundary):
        lengths = np.linalg.norm(
            vertices[boundary[:, 0]] - vertices[boundary[:, 1]], axis=1)
        return len(boundary), float(lengths.sum()), len(nonmanifold)
    return 0, 0.0, len(nonmanifold)


def geometry_topology(mesh):
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    bb = mesh.get_axis_aligned_bounding_box()
    dims = sorted((bb.max_bound - bb.min_bound).tolist(), reverse=True)
    # triangle areas
    if len(triangles):
        p0, p1, p2 = (vertices[triangles[:, i]] for i in range(3))
        cross = np.cross(p1 - p0, p2 - p0)
        tri_areas = 0.5 * np.linalg.norm(cross, axis=1)
        total_area = float(tri_areas.sum())
        degenerate = int((tri_areas < 1e-12).sum())
    else:
        total_area, degenerate = 0.0, 0
    n_comp = 0
    largest_ratio = 1.0
    if len(triangles):
        labels, _, _ = mesh.cluster_connected_triangles()
        labels = np.asarray(labels)
        if len(labels):
            sizes = np.bincount(labels)
            n_comp = int((sizes > 0).sum())
            comp_area = np.bincount(
                labels, weights=tri_areas, minlength=len(sizes))
            largest_ratio = float(
                comp_area.max() / comp_area.sum()) if comp_area.sum() else 1.0
    n_boundary, boundary_len, n_nonmanifold = _boundary_and_nonmanifold(mesh)
    return {
        "vertices": int(len(vertices)),
        "triangles": int(len(triangles)),
        "bbox_min": [round(float(x), 4) for x in bb.min_bound],
        "bbox_max": [round(float(x), 4) for x in bb.max_bound],
        "dims_sorted_m": [round(d, 4) for d in dims],
        "area_m2": round(total_area, 4),
        "components": n_comp,
        "largest_component_area_ratio": round(largest_ratio, 4),
        "flake_area_ratio": round(1.0 - largest_ratio, 4),
        "boundary_edges": n_boundary,
        "boundary_edges_total_len_m": round(boundary_len, 3),
        "open_edge_len_per_area": round(
            boundary_len / total_area, 3) if total_area else None,
        "nonmanifold_edges": n_nonmanifold,
        "degenerate_triangles": degenerate,
        "watertight": bool(mesh.is_watertight()) if len(triangles) else False,
    }


def _gt_box_mesh(dims, center):
    box = o3d.geometry.TriangleMesh.create_box(*dims)
    box.translate(np.asarray(center) - np.asarray(dims) / 2.0)
    return box


def _face_of(point, dims, center, tol=1e-6):
    """Which of the 6 GT box faces a sample point lies on."""
    half = np.asarray(dims) / 2.0
    local = point - np.asarray(center)
    for axis in range(3):
        if abs(local[axis] + half[axis]) < tol:
            return f"side_{'xyz'[axis]}_neg"
        if abs(local[axis] - half[axis]) < tol:
            return f"side_{'xyz'[axis]}_pos"
    return "other"


def fidelity(mesh, gt_dims, gt_center):
    scene = o3d.t.geometry.RaycastingScene()
    gt = _gt_box_mesh(gt_dims, gt_center)
    gt_mesh_t = o3d.t.geometry.TriangleMesh.from_legacy(gt)
    scene.add_triangles(gt_mesh_t)
    recon_t = o3d.t.geometry.TriangleMesh.from_legacy(mesh)

    gt_pts = np.asarray(gt.sample_points_uniformly(
        SAMPLES_PER_SIDE).points)
    # completeness: GT surface -> recon (unknown = 10 mm cap)
    recon_scene = o3d.t.geometry.RaycastingScene()
    recon_scene.add_triangles(recon_t)
    d_gt = recon_scene.compute_distance(
        o3d.core.Tensor(gt_pts.astype(np.float32))).numpy() * 1000.0
    completeness = {f"{t}mm": round(float((d_gt <= t).mean()), 4)
                    for t in (2, 5, 10)}

    # per-face completeness at 5 mm
    faces = {}
    for point, dist in zip(gt_pts, d_gt):
        face = _face_of(point, gt_dims, gt_center)
        faces.setdefault(face, []).append(dist <= 5.0)
    per_face = {face: round(float(np.mean(v)), 3)
                for face, v in sorted(faces.items()) if len(v) > 100}

    # accuracy: recon surface -> GT (flakes included, flagged separately)
    recon_pts = np.asarray(mesh.sample_points_uniformly(
        SAMPLES_PER_SIDE).points)
    d_recon = scene.compute_distance(
        o3d.core.Tensor(recon_pts.astype(np.float32))).numpy() * 1000.0

    # dimension error on sorted extents (recon bbox may include parasites;
    # robust variant: 1-99 percentile of sampled surface points)
    lo, hi = np.percentile(recon_pts, [1, 99], axis=0)
    dims = sorted((hi - lo).tolist(), reverse=True)
    expected = sorted(float(d) for d in gt_dims)[::-1]
    dim_err = float(np.max(np.abs(np.array(dims) - np.array(expected))
                           / np.array(expected)) * 100.0)

    return {
        "accuracy_P50_mm": round(float(np.percentile(d_recon, 50)), 2),
        "accuracy_P95_mm": round(float(np.percentile(d_recon, 95)), 2),
        "accuracy_P99_mm": round(float(np.percentile(d_recon, 99)), 2),
        "completeness": completeness,
        "completeness_5mm_per_face": per_face,
        "top_face_coverage_5mm": per_face.get("side_z_pos"),
        "vertical_faces_coverage_5mm": round(float(np.mean(
            [v for face, v in per_face.items()
             if face.startswith("side_x") or face.startswith("side_y")])), 3),
        "dimension_error_pct": round(dim_err, 2),
    }


def composite(geom, fid):
    if fid is None:
        return None
    compl5 = fid["completeness"]["5mm"]
    p95 = fid["accuracy_P95_mm"]
    dim = fid["dimension_error_pct"]
    flake = geom["flake_area_ratio"]
    open_ratio = geom["open_edge_len_per_area"]
    open_ratio = 1.0 if open_ratio is None else open_ratio
    return round(100.0 * (
        0.30 * compl5
        + 0.25 * float(np.exp(-p95 / 10.0))
        + 0.20 * float(np.exp(-dim / 5.0))
        + 0.15 * (1.0 - flake)
        + 0.10 * float(np.exp(-open_ratio / 0.10))
    ), 1)


