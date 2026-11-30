"""V4-G sub-region extraction: non-destructive crop of a finished
reconstruction, full attribute preservation (colors AND UVs), honest
manifest, determinism, explicit failures (never a silent fallback).
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from g1_recon.mesh_extract import (
    extract_region,
    latest_extraction,
    mesh_stats,
    points_in_polygon,
    points_in_polygon_margin,
    polygon_coverage_ratio,
    subset_mesh_full,
    triangle_mask_region,
)

try:
    import open3d as o3d
except ImportError:  # pragma: no cover
    o3d = None

pytestmark = pytest.mark.skipif(o3d is None, reason="Open3D unavailable")


def _make_scene_mesh():
    """A red box (0.4 x 0.4 x 0.2 centered at origin) plus a separate blue
    cube (0.1 side) at (0.4, 0.4, 0): two components, vertex colors, and
    UVs (triangle_uvs on every triangle)."""
    def box(center, half, color):
        m = o3d.geometry.TriangleMesh.create_box(
            width=2 * half, height=2 * half, depth=2 * half)
        m.translate((center[0] - half, center[1] - half, center[2] - half))
        m.paint_uniform_color(color)
        return m

    big = box((0.0, 0.0, 0.1), 0.2, (0.8, 0.1, 0.1))
    small = box((0.4, 0.4, 0.05), 0.05, (0.1, 0.1, 0.8))
    mesh = big + small
    mesh.compute_vertex_normals()
    n_tri = len(mesh.triangles)
    mesh.triangle_uvs = o3d.utility.Vector2dVector(
        np.tile(np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]), (n_tri, 1)))
    return mesh


@pytest.fixture()
def scene_ply(tmp_path):
    mesh = _make_scene_mesh()
    path = tmp_path / "source.ply"
    o3d.io.write_triangle_mesh(str(path), mesh)
    return path


def test_points_in_polygon_convex_and_concave():
    square = [(0, 0), (1, 0), (1, 1), (0, 1)]
    # boundary points count as INSIDE (closed selection)
    assert points_in_polygon([(0.5, 0.5), (0.0, 0.5), (-0.001, 0.5)],
                             square).tolist() == [True, True, False]
    # L-shaped (concave) polygon: the notch must be OUT
    ell = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]
    assert points_in_polygon([(0.5, 0.5), (1.5, 1.5)], ell).tolist() == \
        [True, False]
    # margin: (0.9, 0.5) is inside the square; (-0.05, 0.5) only with margin
    assert not points_in_polygon([(-0.05, 0.5)], square)[0]
    assert points_in_polygon_margin([(-0.05, 0.5)], square, 0.1)[0]
    assert not points_in_polygon_margin([(-0.2, 0.5)], square, 0.1)[0]


def test_centroid_mode_keeps_straddling_triangles(scene_ply):
    import open3d as o3d
    mesh = o3d.io.read_triangle_mesh(str(scene_ply))
    # cut the big box in half along x=0: triangles straddling the plane
    mask = triangle_mask_region(mesh, [(-0.2, -0.2), (0.0, -0.2),
                                       (0.0, 0.2), (-0.2, 0.2)])
    verts = np.asarray(mesh.vertices)[np.asarray(mesh.triangles)[mask]]
    # centroid mode: whole straddling triangles kept -> vertices beyond x=0
    assert (verts[:, 0] > 1e-6).any()


def test_strict_mode_never_overhangs(scene_ply):
    import open3d as o3d
    mesh = o3d.io.read_triangle_mesh(str(scene_ply))
    poly = [(-0.2, -0.2), (0.0, -0.2), (0.0, 0.2), (-0.2, 0.2)]
    mask = triangle_mask_region(mesh, poly, mode="strict")
    verts = np.asarray(mesh.vertices)[
        np.asarray(mesh.triangles)[mask]].reshape(-1, 3)
    assert (verts[:, 0] <= 1e-9).all()
    # and the strict cut leaves an open border (reported, not hidden)
    cropped = subset_mesh_full(mesh, mask)
    assert mesh_stats(cropped)["open_edges"] > 0


def test_z_range_selection():
    import open3d as o3d
    mesh = _make_scene_mesh()
    # keep only z <= 0.1 (bottom half of the big box + the small cube);
    # strict so straddling triangles cannot keep vertices above the cut
    mask = triangle_mask_region(mesh, [(-5, -5), (5, -5), (5, 5), (-5, 5)],
                                zmax=0.1, mode="strict")
    verts = np.asarray(mesh.vertices)[
        np.asarray(mesh.triangles)[mask]].reshape(-1, 3)
    assert verts[:, 2].max() <= 0.1 + 1e-9
    assert verts[:, 2].max() > 0.05  # actually cut something


def test_uv_preserved_in_memory_and_obj_roundtrip(tmp_path):
    import open3d as o3d
    mesh = _make_scene_mesh()
    n_tri = len(mesh.triangles)
    mask = np.zeros(n_tri, dtype=bool)
    mask[::2] = True  # keep every other triangle
    cropped = subset_mesh_full(mesh, mask)
    uvs = np.asarray(cropped.triangle_uvs).reshape(-1, 3, 2)
    src_uvs = np.asarray(mesh.triangle_uvs).reshape(-1, 3, 2)
    assert uvs.shape[0] == mask.sum()
    assert np.allclose(uvs, src_uvs[mask])

    # OBJ round-trip keeps the UVs (PLY cannot: Open3D drops them there)
    obj = tmp_path / "textured.obj"
    assert o3d.io.write_triangle_mesh(str(obj), mesh)
    reloaded = o3d.io.read_triangle_mesh(str(obj))
    assert len(np.asarray(reloaded.triangle_uvs)) == 3 * n_tri
    manifest = extract_region(
        obj, [(-0.3, -0.3), (0.3, -0.3), (0.3, 0.3), (-0.3, 0.3)],
        out_root=tmp_path)
    assert manifest["output"]["mesh"].endswith(".obj")  # UVs -> OBJ output
    assert manifest["texture_status"] == "uvs_preserved"


def test_extract_preserves_colors_uvs_geometry(scene_ply, tmp_path):
    import open3d as o3d
    poly = [(-0.3, -0.3), (0.3, -0.3), (0.3, 0.3), (-0.3, 0.3)]
    manifest = extract_region(scene_ply, poly, out_root=tmp_path)
    out = manifest["output"]["mesh"]
    src = o3d.io.read_triangle_mesh(str(scene_ply))
    got = o3d.io.read_triangle_mesh(str(out))
    # the selection covers the big box only (the small cube is at 0.4,0.4)
    n_expect = int(triangle_mask_region(src, poly).sum())
    assert len(got.triangles) == n_expect == 12
    # colors follow the kept vertices (big box was painted red)
    assert got.has_vertex_colors() and src.has_vertex_colors()
    # PLY stores colors as uint8: 8-bit quantization (~0.004) is expected
    assert np.allclose(np.asarray(got.vertex_colors),
                       (0.8, 0.1, 0.1), atol=0.005)
    # geometry: same bounding box footprint as the selected region
    got_v = np.asarray(got.vertices)
    assert got_v[:, 0].min() == pytest.approx(-0.2, abs=1e-6)
    assert got_v[:, 0].max() == pytest.approx(0.2, abs=1e-6)


def test_extract_two_components_only_target(scene_ply, tmp_path):
    import open3d as o3d
    manifest = extract_region(
        scene_ply, [(-0.3, -0.3), (0.3, -0.3), (0.3, 0.3), (-0.3, 0.3)],
        out_root=tmp_path)
    got = o3d.io.read_triangle_mesh(str(manifest["output"]["mesh"]))
    stats = mesh_stats(got)
    assert stats["components"] == 1  # the small cube at (0.4, 0.4) is OUT
    assert stats["vertices"] < 100   # the 0.6 m box, not the whole scene


def test_extract_non_destructive_and_reproducible(scene_ply, tmp_path):
    poly = [(0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)]
    sha_before = hashlib.sha256(scene_ply.read_bytes()).hexdigest()
    m1 = extract_region(scene_ply, poly, out_root=tmp_path / "a")
    m2 = extract_region(scene_ply, poly, out_root=tmp_path / "b")
    sha_after = hashlib.sha256(scene_ply.read_bytes()).hexdigest()
    assert sha_before == sha_after  # source untouched
    # identical inputs -> identical outputs (params hash + PLY bytes)
    assert m1["params_hash"] == m2["params_hash"]
    assert Path(m1["output"]["mesh"]).read_bytes() == \
        Path(m2["output"]["mesh"]).read_bytes()


def test_manifest_records_source_identity(scene_ply, tmp_path):
    manifest = extract_region(
        scene_ply, [(-0.1, -0.1), (0.4, -0.1), (0.4, 0.4), (-0.1, 0.4)],
        run_id="zone_test", out_root=tmp_path)
    assert manifest["kind"] == "subregion_extraction"
    assert manifest["source"]["run_id"] == "zone_test"
    assert manifest["source"]["sha256"] == hashlib.sha256(
        scene_ply.read_bytes()).hexdigest()
    assert manifest["selection"]["mode"] == "centroid"
    assert manifest["selection"]["margin_m"] == 0.0
    assert manifest["method"]["note"]  # the overhang/cut caveat is stated
    assert manifest["stats_before"]["triangles"] > \
        manifest["stats_after"]["triangles"] or \
        manifest["stats_after"]["triangles"] > 0
    # selection fully inside the source mesh bbox -> no coverage warning
    assert manifest["coverage"]["warning"] is None
    # manifest written next to the mesh, atomically, valid JSON
    sel_dir = Path(manifest["output"]["mesh"]).parent
    data = json.loads((sel_dir / "extraction_result.json").read_text())
    assert data["selection_id"] == manifest["selection_id"]


def test_coverage_warning_when_selection_exceeds_mesh(scene_ply, tmp_path):
    poly = [(-3.0, -3.0), (3.0, -3.0), (3.0, 3.0), (-3.0, 3.0)]
    manifest = extract_region(scene_ply, poly, out_root=tmp_path)
    assert manifest["coverage"]["warning"] is not None
    assert manifest["coverage"]["polygon_inside_mesh_bbox_ratio"] < 0.5


def test_empty_selection_fails_loudly(scene_ply, tmp_path):
    with pytest.raises(ValueError, match="EMPTY"):
        extract_region(scene_ply, [(10.0, 10.0), (11.0, 10.0),
                                   (11.0, 11.0), (10.0, 11.0)],
                       out_root=tmp_path)


def test_unknown_source_fails_loudly(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        extract_region(tmp_path / "missing.ply",
                       [(0, 0), (1, 0), (1, 1)], out_root=tmp_path)


def test_bad_polygon_rejected(scene_ply, tmp_path):
    with pytest.raises(ValueError):
        extract_region(scene_ply, [(0.0, 0.0)], out_root=tmp_path)


def test_latest_extraction_returns_newest(tmp_path):
    assert latest_extraction(tmp_path / "run_a") is None
    poly = [(-0.3, -0.3), (0.3, -0.3), (0.3, 0.3), (-0.3, 0.3)]
    extract_region(_make_ply(tmp_path), poly, run_id="run_a",
                   out_root=tmp_path / "run_a" / "extractions")
    found = latest_extraction(tmp_path / "run_a")
    assert found is not None
    assert found["source"]["run_id"] == "run_a"
    assert Path(found["output"]["mesh"]).is_file()


def _make_ply(tmp_path):
    path = tmp_path / "source.ply"
    o3d.io.write_triangle_mesh(str(path), _make_scene_mesh())
    return path


# ---------------------------------------------------------------------------
# A3: texture of an extraction — honest status, never invented colors

def test_texture_without_bag_is_honestly_skipped(scene_ply, tmp_path):
    manifest = extract_region(
        scene_ply, [[-0.15, -0.15], [0.15, -0.15], [0.15, 0.15],
                    [-0.15, 0.15]],
        out_root=tmp_path)
    assert manifest["texture"]["skipped"] is True
    assert "bag" in manifest["texture"]["reason"]


def test_texture_failure_never_blocks_extraction(scene_ply, tmp_path):
    # nonexistent bag: gather fails, the extraction is still delivered
    # and the manifest reports the failure honestly.
    manifest = extract_region(
        scene_ply, [[-0.15, -0.15], [0.15, -0.15], [0.15, 0.15],
                    [-0.15, 0.15]],
        out_root=tmp_path, texture_bag=tmp_path / "no_such_bag")
    assert Path(manifest["output"]["mesh"]).is_file()
    assert manifest["output"]["sha256"]
    assert manifest["texture"]["skipped"] is True
    assert manifest["texture"]["failed"] is True
    assert "texturation échouée" in manifest["texture"]["reason"]
