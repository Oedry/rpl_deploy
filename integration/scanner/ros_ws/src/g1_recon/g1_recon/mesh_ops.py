"""Mesh/color helpers shared by the reconstruction pipelines (G1 SCAN V2).

- subset_mesh: crop a TriangleMesh by vertex mask WITHOUT losing vertex
  colors (root cause measured 2026-11-27: the zone crops rebuilt the mesh
  with vertices+triangles only, so every zone download was white);
- rgb_from_image_msg: encoding-safe conversion of a sensor_msgs/Image;
- mesh_color_stats: color quality report (color_metrics.json).
"""
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import open3d as o3d


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp_path = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(handle, "w") as stream:
            json.dump(payload, stream, indent=2, default=str)
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def subset_mesh(mesh, keep_vertex):
    """Keep the triangles whose 3 vertices satisfy keep_vertex.

    Vertices, triangles, vertex colors and normals are all subset
    consistently; the result is a NEW mesh (the input is untouched).
    """
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    keep_vertex = np.asarray(keep_vertex, dtype=bool)
    keep_triangle = keep_vertex[triangles].all(axis=1)
    kept_index = np.nonzero(keep_vertex)[0]
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[kept_index] = np.arange(len(kept_index))
    cropped = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices[kept_index]),
        o3d.utility.Vector3iVector(remap[triangles[keep_triangle]]),
    )
    if mesh.has_vertex_colors():
        colors = np.asarray(mesh.vertex_colors)
        cropped.vertex_colors = o3d.utility.Vector3dVector(
            colors[kept_index])
    if mesh.has_vertex_normals():
        normals = np.asarray(mesh.vertex_normals)
        cropped.vertex_normals = o3d.utility.Vector3dVector(
            normals[kept_index])
    if len(cropped.triangles) == 0:
        cropped.compute_vertex_normals()
    return cropped


def boundary_loops(mesh):
    """Boundary edges of a triangle mesh, grouped into ordered loops.

    Returns a list of loops, each an ordered list of vertex indices.
    Non-simple clusters (a boundary vertex with != 2 boundary edges) are
    returned unordered and marked via a second list (skipped by callers
    that triangulate).
    """
    from collections import defaultdict
    triangles = np.asarray(mesh.triangles)
    edge_tris = defaultdict(list)
    for ti, (a, b, c) in enumerate(triangles):
        for e in ((a, b), (b, c), (c, a)):
            edge_tris[tuple(sorted(e))].append(ti)
    edges = [e for e, tris in edge_tris.items() if len(tris) == 1]
    degree = defaultdict(int)
    adjacency = defaultdict(list)
    for a, b in edges:
        degree[a] += 1
        degree[b] += 1
        adjacency[a].append(b)
        adjacency[b].append(a)
    loops = []
    seen = set()
    for start in list(adjacency):
        if start in seen or degree[start] != 2:
            continue
        loop = [start]
        previous, current = None, start
        while True:
            candidates = [n for n in adjacency[current] if n != previous]
            nxt = candidates[0] if candidates else None
            if nxt is None or nxt == start:
                break
            if nxt in loop or degree[nxt] != 2:
                loop = None
                break
            loop.append(nxt)
            previous, current = current, nxt
            if len(loop) > len(adjacency):
                loop = None
                break
        if loop and len(loop) >= 3 and start in adjacency[loop[-1]]:
            loops.append(loop)
            seen.update(loop)
    return loops


def fill_small_holes(mesh, max_edges=16, max_perimeter_m=0.05):
    """Triangulate SMALL boundary loops with the EXISTING vertices only.

    A hole is filled only if it has <= max_edges boundary edges, a
    perimeter <= max_perimeter_m, and its loop is planar within 2 mm.
    No new vertices, no colors invented: the filled surface is
    INTERPOLATED between observed vertices, never observed data, and the
    returned report says so explicitly ("interpolated_not_observed").

    Returns (filled_mesh, report); the input mesh is not modified.
    """
    mesh = o3d.geometry.TriangleMesh(mesh)
    loops = boundary_loops(mesh)
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    mesh.compute_triangle_normals()
    tri_normals = np.asarray(mesh.triangle_normals)
    colors = np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() \
        else None

    edge_tris = {}
    from collections import defaultdict
    edge_tris = defaultdict(list)
    for ti, (a, b, c) in enumerate(triangles):
        for e in ((a, b), (b, c), (c, a)):
            edge_tris[tuple(sorted(e))].append(ti)

    new_tris = []
    filled = []
    skipped = {"too_large": 0, "non_planar": 0}
    # existing edge -> face count, to never create a non-manifold edge
    # (a "hole" adjacent to a slit or another loop along the same vertices)
    edge_faces = defaultdict(int)
    for (a, b, c) in triangles:
        for e in ((a, b), (b, c), (c, a)):
            edge_faces[tuple(sorted(e))] += 1
    existing_tris = {tuple(sorted((int(a), int(b), int(c))))
                     for a, b, c in triangles}
    for loop in loops:
        perimeter = sum(
            float(np.linalg.norm(vertices[loop[i]] -
                                 vertices[loop[(i + 1) % len(loop)]]))
            for i in range(len(loop)))
        if len(loop) > max_edges or perimeter > max_perimeter_m:
            skipped["too_large"] += 1
            continue
        P = vertices[loop]
        # planarity: distance of loop points to their best-fit plane
        centroid = P.mean(axis=0)
        _, _, vh = np.linalg.svd(P - centroid)
        normal = vh[2]
        if float(np.abs((P - centroid) @ normal).max()) > 0.002:
            skipped["non_planar"] += 1
            continue
        # orientation: match the adjacent triangles' normals (mean of the
        # normals of triangles touching this loop)
        loop_edges = [tuple(sorted((loop[i], loop[(i + 1) % len(loop)])))
                      for i in range(len(loop))]
        adjacent_normals = [tri_normals[t] for e in loop_edges
                            for t in edge_tris.get(e, [])]
        ref = np.mean(adjacent_normals, axis=0)
        added_here = 0
        for i in range(1, len(loop) - 1):
            a, b, c = loop[0], loop[i], loop[i + 1]
            tri = [a, b, c]
            n_new = np.cross(vertices[b] - vertices[a],
                             vertices[c] - vertices[a])
            norm = np.linalg.norm(n_new)
            if norm < 1e-12:
                continue
            if float(n_new @ ref) < 0:
                tri = [a, c, b]
            key = tuple(sorted((int(a), int(b), int(c))))
            if key in existing_tris:
                continue  # would duplicate an existing triangle
            # only add if none of its edges would exceed 2 faces
            tri_edges = [tuple(sorted((tri[0], tri[1]))),
                         tuple(sorted((tri[1], tri[2]))),
                         tuple(sorted((tri[2], tri[0])))]
            if any(edge_faces[e] >= 2 for e in tri_edges):
                continue  # would create a non-manifold edge
            for e in tri_edges:
                edge_faces[e] += 1
            existing_tris.add(key)
            new_tris.append(tri)
            added_here += 1
        if added_here == len(loop) - 2:
            # every fan triangle of this loop was added: hole is closed
            filled.append({
            "centroid_xyz_m": [round(float(v), 4) for v in centroid],
            "boundary_edges": len(loop),
            "perimeter_m": round(perimeter, 4),
        })

    report = {
        "interpolated_not_observed": True,
        "method": "fan triangulation of small planar boundary loops with "
                  "existing vertices; no new vertices, no invented colors",
        "limits": {"max_edges": max_edges,
                   "max_perimeter_m": max_perimeter_m,
                   "max_non_planarity_m": 0.002},
        "holes_filled": len(filled),
        "holes_skipped": skipped,
        "filled": filled[:200],
        "triangles_added": len(new_tris),
    }
    if new_tris:
        bigger = o3d.geometry.TriangleMesh(mesh)
        bigger.triangles = o3d.utility.Vector3iVector(
            np.vstack([triangles, np.asarray(new_tris, dtype=np.int32)]))
        if colors is not None:
            bigger.vertex_colors = o3d.utility.Vector3dVector(colors)
        bigger.compute_triangle_normals()
        return bigger, report
    return mesh, report


SUPPORTED_ENCODINGS = {    "rgb8": lambda array: array,
    "rgba8": lambda array: array[..., :3],
    "bgr8": lambda array: array[..., ::-1],
    "bgra8": lambda array: array[..., :3, ::-1],
}


def rgb_from_image_msg(msg):
    """uint8 HxWx3 RGB array from a sensor_msgs/Image, encoding-safe.

    Raises RuntimeError on unsupported encodings instead of silently
    misreading channels (a bgr8 image read as rgb8 would swap red/blue).
    """
    convert = SUPPORTED_ENCODINGS.get(msg.encoding)
    if convert is None:
        raise RuntimeError(
            f"encoding couleur non supporté: {msg.encoding} "
            "(supportés: " + ", ".join(sorted(SUPPORTED_ENCODINGS)) + ")")
    channels = msg.step // max(1, msg.width)
    array = np.frombuffer(msg.data, dtype=np.uint8).reshape(
        msg.height, msg.width, channels)
    return np.ascontiguousarray(convert(array))


def mesh_color_stats(mesh):
    """Color quality report for one mesh (fractions in [0, 1])."""
    if not mesh.has_vertex_colors():
        return {"has_vertex_colors": False, "vertices": len(mesh.vertices)}
    colors = np.asarray(mesh.vertex_colors)
    if len(colors) == 0:
        return {"has_vertex_colors": False, "vertices": 0}
    return {
        "has_vertex_colors": True,
        "vertices": int(len(colors)),
        "mean_rgb": [round(float(v), 4) for v in colors.mean(axis=0)],
        "std_rgb": [round(float(v), 4) for v in colors.std(axis=0)],
        "colored_ratio": round(
            float((colors.max(axis=1) > 0.02).mean()), 4),
        "non_white_ratio": round(
            float((colors.max(axis=1) < 0.98).mean()), 4),
        "black_ratio": round(float((colors.max(axis=1) <= 0.02).mean()), 4),
    }


def support_triangle_mask(vertices, triangles, support_boxes):
    """V3: True for triangles whose centroid lies INSIDE a support
    primitive AABB (scene ground truth role "support"). The target rests
    ON the support, so its triangles sit above the box and are never
    matched; the contact ring may read either way and is reported."""
    vertices = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(triangles)
    if len(triangles) == 0 or not support_boxes:
        return np.zeros(len(triangles), dtype=bool)
    centroids = vertices[triangles].mean(axis=1)
    inside = np.zeros(len(triangles), dtype=bool)
    for box in support_boxes:
        sx, sy, sz = (float(v) for v in box["center"])
        hx, hy, hz = (float(v) for v in box["half_extents"])
        inside |= (
            (np.abs(centroids[:, 0] - sx) <= hx)
            & (np.abs(centroids[:, 1] - sy) <= hy)
            & (np.abs(centroids[:, 2] - sz) <= hz)
        )
    return inside


def support_boxes_from_scene(scene_gt):
    """AABBs of every role-"support" object of a V3 scene ground truth
    (box: exact dims; cylinder: enclosing box, documented conservative)."""
    boxes = []
    if not scene_gt:
        return boxes
    for obj in scene_gt.get("objects", {}).values():
        if obj.get("role") != "support":
            continue
        x, y = obj["position_xy_m"]
        z = obj["position_xyz_m"][2]
        if "radius_m" in obj:
            radius = float(obj["radius_m"])
            height = float(obj["height_m"])
            half = (radius, radius, height / 2.0)
        else:
            dims = obj["dimensions_xyz_m"]
            half = (float(dims[0]) / 2.0, float(dims[1]) / 2.0,
                    float(dims[2]) / 2.0)
        boxes.append({"center": [x, y, z], "half_extents": list(half)})
    return boxes


def subset_mesh_triangles(mesh, keep_triangle):
    """Keep exactly the triangles with keep_triangle=True (triangle-level
    cut, unlike subset_mesh whose vertex mask keeps any triangle whose 3
    vertices are kept). Vertices, colors and normals follow via
    remove_unreferenced_vertices; returns a NEW mesh."""
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    keep_triangle = np.asarray(keep_triangle, dtype=bool)
    cropped = o3d.geometry.TriangleMesh()
    cropped.vertices = o3d.utility.Vector3dVector(vertices)
    cropped.triangles = o3d.utility.Vector3iVector(triangles[keep_triangle])
    if mesh.has_vertex_colors():
        cropped.vertex_colors = mesh.vertex_colors
    if mesh.has_vertex_normals():
        cropped.vertex_normals = mesh.vertex_normals
    cropped.remove_unreferenced_vertices()
    cropped.compute_vertex_normals()
    return cropped
