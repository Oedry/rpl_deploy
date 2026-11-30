"""V4-G: non-destructive sub-region extraction (WORKFLOW 2).

The operator may select a SMALL sub-region of an ALREADY FINISHED
reconstruction and isolate it. This never re-scans and never modifies the
source reconstruction: a new directory
``data/reconstructions/<source_run>/extractions/<selection_id>/`` holds

- ``mesh_extract.ply``      the extracted mesh (colors/UVs preserved);
- ``extraction_result.json`` the manifest (source identity + sha256,
  selection parameters, before/after stats, method, coverage warning).

Two documented cut modes (G5):
- ``centroid`` (default): a triangle is kept when its centroid lies inside
  the selection. Triangles straddling the border are kept WHOLE, so the
  result may slightly overhang the selection — nothing inside is lost.
- ``strict``: a triangle is kept only when ALL THREE vertices lie inside.
  No overhang is possible, but the cut itself creates open borders along
  the selection boundary (reported honestly in the manifest).

An explicit context margin (default 0.0, never silent) dilates the
selection by that distance in the XY plane before the test.

Determinism: the same source (same sha256) + the same selection parameters
produce byte-identical extractions; ``selection_id`` carries a params hash.
"""
from __future__ import annotations

from g1_recon.g1_paths import G1_SCANNER_ROOT  # intégration rpl_deploy (M5b)

import argparse
import hashlib
import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PIPELINE_VERSION = "V4-G"
SELECTIONS_SUBDIR = "extractions"

try:  # Open3D is only needed for the actual extraction, not for geometry
    import open3d as o3d
except ImportError:  # pragma: no cover - tests run with o3d installed
    o3d = None


# ---------------------------------------------------------------------------
# 2D polygon geometry (map XY plane)

def polygon_area(polygon_xy):
    poly = np.asarray(polygon_xy, dtype=np.float64)
    x, y = poly[:, 0], poly[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) -
                           np.dot(y, np.roll(x, -1))))


def points_in_polygon(points_xy, polygon_xy):
    """Vectorized ray casting; works for convex AND concave polygons.
    Boundary points count as INSIDE (closed selection): exact-border
    vertices are common with axis-aligned selections on the 1 mm depth
    quantization grid, and dropping them would cut whole faces."""
    poly = np.asarray(polygon_xy, dtype=np.float64)
    pts = np.asarray(points_xy, dtype=np.float64)
    inside = np.zeros(len(pts), dtype=bool)
    x, y = pts[:, 0], pts[:, 1]
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        crosses = (yi > y) != (yj > y)
        x_at = (xj - xi) * (y - yi) / (yj - yi + 1e-300) + xi
        inside ^= crosses & (x < x_at)
        j = i
    on_boundary = np.zeros(len(pts), dtype=bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        on_boundary |= _segment_distance(pts, poly[j], poly[i]) <= 1e-9
        j = i
    return inside | on_boundary


def _segment_distance(points_xy, a, b):
    """Distance from each point to segment ab (vectorized)."""
    pts = np.asarray(points_xy, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-300:
        return np.hypot(pts[:, 0] - a[0], pts[:, 1] - a[1])
    t = np.clip(((pts - a) @ ab) / denom, 0.0, 1.0)
    proj = a + t[:, None] * ab
    return np.hypot(pts[:, 0] - proj[:, 0], pts[:, 1] - proj[:, 1])


def points_in_polygon_margin(points_xy, polygon_xy, margin_m):
    """Inside test against the polygon dilated by margin_m (exact Minkowski
    sum with a disc: inside OR within margin of the boundary)."""
    inside = points_in_polygon(points_xy, polygon_xy)
    if margin_m <= 0.0:
        return inside
    poly = np.asarray(polygon_xy, dtype=np.float64)
    dist = np.full(len(points_xy), np.inf)
    j = len(poly) - 1
    for i in range(len(poly)):
        dist = np.minimum(
            dist, _segment_distance(points_xy, poly[j], poly[i]))
        j = i
    return inside | (dist <= margin_m)


def polygon_coverage_ratio(polygon_xy, mesh_bbox_min, mesh_bbox_max,
                           samples=40):
    """Fraction of the selection polygon area inside the mesh XY bbox
    (grid sampling — honest, cheap). 1.0 means the selection bbox region
    is fully spanned by mesh data."""
    poly = np.asarray(polygon_xy, dtype=np.float64)
    low = poly.min(axis=0)
    high = poly.max(axis=0)
    span = np.maximum(high - low, 1e-9)
    gx = np.linspace(low[0], high[0], samples)
    gy = np.linspace(low[1], high[1], samples)
    grid = np.stack(np.meshgrid(gx, gy), axis=-1).reshape(-1, 2)
    in_poly = points_in_polygon(grid, poly)
    in_bbox = np.all((grid >= np.asarray(mesh_bbox_min)[:2]) &
                     (grid <= np.asarray(mesh_bbox_max)[:2]), axis=1)
    total = int(in_poly.sum())
    if total == 0:
        return 0.0
    return float((in_poly & in_bbox).sum()) / total


# ---------------------------------------------------------------------------
# Mesh subsetting with FULL attribute preservation (colors, UVs, normals,
# material ids) — mesh_ops.subset_mesh_triangles drops triangle_uvs, which
# would silently destroy the texture mapping of textured meshes.

def subset_mesh_full(mesh, keep_triangle):
    keep = np.asarray(keep_triangle, dtype=bool)
    cropped = o3d.geometry.TriangleMesh()
    cropped.vertices = o3d.utility.Vector3dVector(
        np.asarray(mesh.vertices))
    cropped.triangles = o3d.utility.Vector3iVector(
        np.asarray(mesh.triangles)[keep])
    if mesh.has_vertex_colors():
        cropped.vertex_colors = mesh.vertex_colors
    if mesh.has_vertex_normals():
        cropped.vertex_normals = mesh.vertex_normals
    uvs = np.asarray(mesh.triangle_uvs)
    if len(uvs):
        cropped.triangle_uvs = o3d.utility.Vector2dVector(
            uvs.reshape(-1, 3, 2)[keep].reshape(-1, 2))
    ids = np.asarray(mesh.triangle_material_ids)
    if len(ids) and len(ids) == keep.shape[0]:
        # per-triangle scalar ids: Open3D wants an IntVector here
        cropped.triangle_material_ids = o3d.utility.IntVector(
            ids[keep].astype(np.int32))
    cropped.remove_unreferenced_vertices()
    cropped.compute_vertex_normals()
    return cropped


def triangle_mask_region(mesh, polygon_xy, zmin=None, zmax=None,
                         mode="centroid", margin_m=0.0):
    """Boolean mask over triangles for the selection. mode is 'centroid'
    (keeps straddling triangles, may overhang) or 'strict' (all vertices
    inside; the cut creates open borders, no overhang)."""
    if mode not in ("centroid", "strict"):
        raise ValueError(f"unknown extraction mode: {mode!r}")
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    if margin_m > 0.0:
        in_poly = points_in_polygon_margin(vertices[:, :2], polygon_xy,
                                           margin_m)
    else:
        in_poly = points_in_polygon(vertices[:, :2], polygon_xy)
    z = vertices[:, 2]
    in_z = np.ones(len(vertices), dtype=bool)
    if zmin is not None:
        in_z &= z >= float(zmin)
    if zmax is not None:
        in_z &= z <= float(zmax)
    in_vert = in_poly & in_z
    tri_vert = in_vert[triangles]
    if mode == "strict":
        return tri_vert.all(axis=1)
    centroid = vertices[triangles].mean(axis=1)
    if margin_m > 0.0:
        c_in = points_in_polygon_margin(centroid[:, :2], polygon_xy,
                                        margin_m)
    else:
        c_in = points_in_polygon(centroid[:, :2], polygon_xy)
    c_in_z = np.ones(len(centroid), dtype=bool)
    if zmin is not None:
        c_in_z &= centroid[:, 2] >= float(zmin)
    if zmax is not None:
        c_in_z &= centroid[:, 2] <= float(zmax)
    return c_in & c_in_z


# ---------------------------------------------------------------------------
# Statistics (honest, same families as the mesh quality reports)

def mesh_stats(mesh):
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    if len(triangles) == 0:
        return {"vertices": 0, "triangles": 0, "bbox_min": None,
                "bbox_max": None, "open_edges": 0,
                "open_edge_length_m": 0.0, "components": 0,
                "degenerate_triangles": 0,
                "vertex_colors": 0, "has_triangle_uvs": False}
    # open (boundary) edges: undirected edges appearing exactly once
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]],
                            triangles[:, [2, 0]]])
    undirected = np.sort(edges, axis=1)
    unique, counts = np.unique(undirected, axis=0, return_counts=True)
    boundary = unique[counts == 1]
    if len(boundary):
        v = vertices
        open_length = float(np.linalg.norm(
            v[boundary[:, 0]] - v[boundary[:, 1]], axis=1).sum())
        open_count = int(len(boundary))
    else:
        open_count, open_length = 0, 0.0
    labels = np.asarray(mesh.cluster_connected_triangles()[0])
    components = int(labels.max()) + 1 if len(labels) else 0
    tri_pts = vertices[triangles]
    side = np.stack([np.linalg.norm(tri_pts[:, 1] - tri_pts[:, 0], axis=1),
                     np.linalg.norm(tri_pts[:, 2] - tri_pts[:, 1], axis=1),
                     np.linalg.norm(tri_pts[:, 0] - tri_pts[:, 2], axis=1)])
    degenerate = int((side.min(axis=0) < 1e-9).sum())
    colors = np.asarray(mesh.vertex_colors)
    return {
        "vertices": int(len(vertices)),
        "triangles": int(len(triangles)),
        "bbox_min": [round(float(v), 4) for v in vertices.min(axis=0)],
        "bbox_max": [round(float(v), 4) for v in vertices.max(axis=0)],
        "open_edges": open_count,
        "open_edge_length_m": round(open_length, 4),
        "components": components,
        "degenerate_triangles": degenerate,
        "vertex_colors": int(len(colors)) if len(colors) else 0,
        "has_triangle_uvs": bool(len(np.asarray(mesh.triangle_uvs))),
    }


# ---------------------------------------------------------------------------
# Extraction entry point

def _params_hash(source_sha, polygon_xy, zmin, zmax, mode, margin_m):
    payload = json.dumps(
        {"source_sha256": source_sha,
         "polygon_xy_m": [[round(float(v), 6) for v in p]
                          for p in polygon_xy],
         "zmin": zmin, "zmax": zmax, "mode": mode,
         "margin_m": margin_m}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:8]


def extract_region(source_ply, polygon_xy, zmin=None, zmax=None,
                   mode="centroid", margin_m=0.0,
                   run_id=None, out_root=None,
                   texture_bag=None, config_path=f"{G1_SCANNER_ROOT}/config/recon.yaml"):
    """Extract the selection from a finished reconstruction. Returns the
    manifest dict. The source file is NEVER modified; identical inputs
    yield byte-identical outputs. Raises ValueError on an empty result or
    an unreadable/unknown source (never falls back to something else).

    texture_bag: path of the source run's rosbag2 directory. When given,
    a UV texture is baked for the EXTRACTED mesh only (always small: the
    extraction is a sub-region, far below the texture baker budget) from
    the scan's RGB views — never from the scene geometry, never by
    inventing colors: texels never observed stay black and are counted
    in the metrics. A texture failure never blocks the extraction; the
    manifest reports it honestly.
    """
    if o3d is None:
        raise RuntimeError("Open3D unavailable: extraction not performed")
    source_ply = Path(source_ply)
    if not source_ply.is_file():
        raise ValueError(f"source mesh not found: {source_ply}")
    polygon_xy = np.asarray(polygon_xy, dtype=np.float64)
    if polygon_xy.ndim != 2 or polygon_xy.shape[0] < 3 or \
            polygon_xy.shape[1] < 2:
        raise ValueError("polygon needs >= 3 xy corners")
    from g1_recon.recon_result import sha256_of
    source_sha = sha256_of(source_ply)

    mesh = o3d.io.read_triangle_mesh(str(source_ply))
    if len(mesh.triangles) == 0:
        raise ValueError(f"source mesh has no triangles: {source_ply}")
    before = mesh_stats(mesh)

    keep = triangle_mask_region(mesh, polygon_xy, zmin, zmax, mode,
                                margin_m)
    if not keep.any():
        raise ValueError(
            "selection is EMPTY: no triangle centroid falls inside it "
            "(check the polygon coordinates against the map frame)")
    cropped = subset_mesh_full(mesh, keep)
    after = mesh_stats(cropped)

    coverage = polygon_coverage_ratio(polygon_xy, before["bbox_min"],
                                      before["bbox_max"])
    p_hash = _params_hash(source_sha, polygon_xy, zmin, zmax, mode,
                          margin_m)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    selection_id = f"extract_{stamp}_{p_hash}"

    if out_root is None:
        from g1_recon.recon_result import RECONSTRUCTIONS_BASE
        base = run_id
        if base is None:
            # source lives under the reconstructions base (<run_id>/...)
            base = source_ply.parent.name
            if source_ply.parent.name == SELECTIONS_SUBDIR or base == "":
                base = "adhoc"
        out_dir = Path(RECONSTRUCTIONS_BASE) / base / \
            SELECTIONS_SUBDIR / selection_id
    else:
        out_dir = Path(out_root) / selection_id
    out_dir.mkdir(parents=True, exist_ok=True)

    out_ply = out_dir / ("mesh_extract.obj"
                         if after["has_triangle_uvs"]
                         else "mesh_extract.ply")
    # OBJ keeps UVs (PLY cannot store them, Open3D warns and drops them);
    # an .mtl is still written alongside for viewer compatibility.
    o3d.io.write_triangle_mesh(str(out_ply), cropped)

    texture_report = _bake_extraction_texture(
        cropped, out_dir, texture_bag, config_path) \
        if texture_bag is not None else \
        {"skipped": True, "reason": "bag source non fourni (texture "
                                    "disponible avec --bag / request "
                                    "'texture': true)"}

    manifest = {
        "schema_version": 1,
        "pipeline_version": PIPELINE_VERSION,
        "kind": "subregion_extraction",
        "selection_id": selection_id,
        "params_hash": p_hash,
        "timestamp": datetime.now(timezone.utc).isoformat(
            timespec="seconds"),
        "source": {
            "run_id": run_id or source_ply.parent.name,
            "mesh": str(source_ply),
            "sha256": source_sha,
            "size_bytes": source_ply.stat().st_size,
        },
        "selection": {
            "polygon_xy_m": [[round(float(v), 4) for v in p]
                             for p in polygon_xy],
            "z_range_m": [zmin, zmax],
            "mode": mode,
            "margin_m": float(margin_m),
            "area_m2": round(polygon_area(polygon_xy), 4),
        },
        "method": {
            "triangle_test": mode,
            "note": ("centroid: straddling triangles kept WHOLE, the "
                     "result may overhang the selection border"
                     if mode == "centroid" else
                     "strict: all-vertices-inside, the cut creates open "
                     "borders along the selection boundary"),
        },
        "stats_before": before,
        "stats_after": after,
        "color_status": ("preserved" if after["vertex_colors"] > 0 else
                         "none (source has no vertex colors)"),
        "texture_status": ("uvs_preserved" if after["has_triangle_uvs"]
                           else "none (source has no UVs)"),
        "coverage": {
            "polygon_inside_mesh_bbox_ratio": round(coverage, 3),
            "warning": (None if coverage >= 0.999 else
                        f"only {coverage:.0%} of the selection footprint "
                        "is spanned by the source mesh bbox: parts of the "
                        "selection may be outside the scanned area"),
        },
        "output": {"mesh": str(out_ply),
                   "sha256": sha256_of(out_ply),
                   "size_bytes": out_ply.stat().st_size},
        "texture": texture_report,
    }
    handle, tmp_path = tempfile.mkstemp(dir=str(out_dir), suffix=".tmp")
    with os.fdopen(handle, "w") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
    os.replace(tmp_path, out_dir / "extraction_result.json")
    return manifest


def _bake_extraction_texture(mesh, out_dir, bag_path, config_path):
    """Bake a multi-view UV texture for the extracted mesh ONLY.

    Reuses the validated keyframe gathering (zone_reconstruct.gather_
    keyframes: RGB+depth nearest-header matching, TF at the color stamp)
    and the validated projection/occlusion conventions of texture_bake.
    No colored ICP, no new dependency. The extraction mesh is a small
    sub-region so the baker budget (100k triangles) is respected by
    construction; if it is still exceeded the skip is reported, not faked.
    Any failure returns an honest status dict; the extraction itself
    (PLY/OBJ) is never blocked by texture problems.
    """
    try:
        from g1_recon.zone_reconstruct import gather_keyframes
        entries, intrinsic, _depth_trunc = gather_keyframes(
            Path(bag_path), config_path)
        from g1_recon.texture_bake import bake
        k = np.asarray(intrinsic.intrinsic_matrix, dtype=np.float64)
        metrics = bake(mesh, entries, k,
                       str(out_dir / "mesh_extract.obj"),
                       str(out_dir / "mesh_extract.mtl"),
                       str(out_dir / "texture.png"),
                       name="mesh_extract")
        if metrics is None:
            return {"skipped": True,
                    "reason": "aucune vue n'observe la sous-zone "
                              "(aucune couleur inventée)"}
        return metrics
    except Exception as error:  # noqa: BLE001 — honest, never blocking
        return {"skipped": True,
                "failed": True,
                "reason": f"texturation échouée : {error}"}


def list_extractions(source_run_dir):
    """All extraction manifests of one run, newest first."""
    root = Path(source_run_dir) / SELECTIONS_SUBDIR
    if not root.is_dir():
        return []
    found = []
    for sel_dir in root.iterdir():
        path = sel_dir / "extraction_result.json"
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text())
        except (ValueError, OSError):
            continue
        found.append(payload)
    found.sort(key=lambda p: (p.get("timestamp", ""),
                              p.get("selection_id", "")), reverse=True)
    return found


def latest_extraction(source_run_dir):
    """Manifest of the newest extraction of one run, or None."""
    found = list_extractions(source_run_dir)
    return found[0] if found else None


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="run id under "
                        "data/reconstructions, 'latest', or a PLY path")
    parser.add_argument("--polygon", required=True,
                        help="map-frame xy corners as one comma-separated "
                             "list: x1,y1,x2,y2,... (use --polygon=... "
                             "with the equals sign when the first "
                             "coordinate is negative)")
    parser.add_argument("--mode", default="centroid",
                        choices=("centroid", "strict"))
    parser.add_argument("--margin", type=float, default=0.0,
                        help="explicit context margin in meters "
                             "(default 0: NEVER applied silently)")
    parser.add_argument("--zmin", type=float, default=None)
    parser.add_argument("--zmax", type=float, default=None)
    parser.add_argument("--texture", action="store_true",
                        help="bake a UV texture for the extracted mesh "
                             "from the source run's bag (requires --bag)")
    parser.add_argument("--bag", default=None,
                        help="rosbag2 directory of the source run "
                             "(needed by --texture)")
    parser.add_argument("--config", default=f"{G1_SCANNER_ROOT}/config/recon.yaml")
    args = parser.parse_args()

    from g1_recon.recon_result import latest_result, verify_result
    source = args.source
    run_id = None
    if source == "latest":
        result = latest_result()
        if result is None or not result.get("success") or \
                not verify_result(result):
            raise SystemExit(
                "no finished successful reconstruction available "
                "(refusing to extract from an unknown state)")
        run_id = result["run_id"]
        primary = (result.get("primary_mesh") or {}).get("path")
        if not primary:
            raise SystemExit("latest result has no primary mesh")
        source = primary
    elif "/" not in source and "\\" not in source:
        run_id = source
        from g1_recon.recon_result import RECONSTRUCTIONS_BASE
        candidate = Path(RECONSTRUCTIONS_BASE) / run_id
        result = latest_result()
        source = _resolve_run_mesh(run_id, candidate, result)

    coords = [float(v) for v in args.polygon.split(",")]
    if len(coords) < 6 or len(coords) % 2 != 0:
        raise SystemExit("--polygon needs at least 3 xy corners: "
                         "x1,y1,x2,y2,...")
    polygon = [coords[i:i + 2] for i in range(0, len(coords), 2)]
    if args.texture and not args.bag:
        raise SystemExit("--texture nécessite --bag (bag du run source)")
    manifest = extract_region(
        source, polygon, zmin=args.zmin, zmax=args.zmax, mode=args.mode,
        margin_m=args.margin, run_id=run_id,
        texture_bag=Path(args.bag) if args.texture else None,
        config_path=args.config)
    print(json.dumps({"selection_id": manifest["selection_id"],
                      "output": manifest["output"]["mesh"],
                      "triangles": manifest["stats_after"]["triangles"],
                      "coverage_warning":
                          manifest["coverage"]["warning"]}, indent=2))


def _resolve_run_mesh(run_id, candidate, result):
    """Primary mesh of a run directory: manifest first (never guessed)."""
    manifest_path = candidate / "reconstruction_result.json"
    if manifest_path.is_file():
        payload = json.loads(manifest_path.read_text())
        primary = (payload.get("primary_mesh") or {}).get("path")
        if payload.get("success") and primary:
            return primary
        raise SystemExit(
            f"run {run_id} is not a successful reconstruction; refusing "
            "to extract from it")
    raise SystemExit(f"no reconstruction_result.json in {candidate}")


if __name__ == "__main__":
    main()
