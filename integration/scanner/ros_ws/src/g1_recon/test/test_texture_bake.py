"""Tests of texture_bake: UV validity, MTL, geometry preservation, occlusion.

Run in the container (needs open3d). The baker must never modify the mesh
geometry and must skip honestly above MAX_TRIANGLES.
"""
from pathlib import Path

import numpy as np
import open3d as o3d
import pytest
from PIL import Image

from g1_recon import texture_bake
from g1_recon.texture_bake import bake


def _flat_quad_mesh():
    """Two triangles forming a 0.2 x 0.2 m horizontal square at z=0.04."""
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector([
        [0.0, 0.0, 0.04], [0.2, 0.0, 0.04], [0.2, 0.2, 0.04],
        [0.0, 0.2, 0.04],
    ])
    mesh.triangles = o3d.utility.Vector3iVector(
        np.array([[0, 1, 2], [0, 2, 3]]))
    mesh.compute_vertex_normals()
    return mesh


def _view_looking_down(rgb_value=200):
    """One camera 1 m above the square, map->camera 4x4, K, depth."""
    map_to_camera = np.eye(4)
    map_to_camera[:3, :3] = np.array([
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
    ])  # camera looks along +z_cam = -z_map (down)
    map_to_camera[:3, 3] = [0.1, 0.1, 1.04]  # 1 m above square center
    k = np.array([[300.0, 0.0, 160.0],
                  [0.0, 300.0, 120.0],
                  [0.0, 0.0, 1.0]])
    rgb = np.full((240, 320, 3), rgb_value, dtype=np.uint8)
    depth = np.full((240, 320), 1.0, dtype=np.float64)
    return (rgb, depth, map_to_camera), k


def _read_obj(path):
    vertices, uvs, faces = [], [], []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            vertices.append([float(p) for p in parts[1:4]])
        elif parts[0] == "vt":
            uvs.append([float(p) for p in parts[1:3]])
        elif parts[0] == "f":
            faces.append([p.split("/") for p in parts[1:4]])
    return vertices, uvs, faces


def test_bake_produces_valid_obj_mtl_png(tmp_path):
    mesh = _flat_quad_mesh()
    (rgb, depth, m2c), k = _view_looking_down()
    obj = tmp_path / "mesh_textured.obj"
    metrics = bake(mesh, [(rgb, depth, m2c)], k,
                   str(obj), str(tmp_path / "mesh_textured.mtl"),
                   str(tmp_path / "texture.png"))
    assert metrics is not None and not metrics.get("skipped")
    assert obj.is_file()
    assert (tmp_path / "mesh_textured.mtl").is_file()
    assert (tmp_path / "texture.png").is_file()
    # geometry preserved exactly
    vertices, uvs, faces = _read_obj(obj)
    assert np.allclose(vertices, np.asarray(mesh.vertices), atol=1e-6)
    assert len(faces) == 2
    assert len(uvs) == 6
    for uv in uvs:
        assert 0.0 <= uv[0] <= 1.0 and 0.0 <= uv[1] <= 1.0
    for face in faces:
        for v_idx, vt_idx in face:
            assert 1 <= int(v_idx) <= 4 and 1 <= int(vt_idx) <= 6
    mtl = (tmp_path / "mesh_textured.mtl").read_text()
    assert "map_Kd texture.png" in mtl
    texture = np.asarray(Image.open(tmp_path / "texture.png"))
    assert texture.shape == (texture_bake.ATLAS_MAX,
                             texture_bake.ATLAS_MAX, 3)
    assert metrics["triangles_painted"] == 2
    assert metrics["texels_valid_ratio_on_painted"] > 0.9


def test_bake_texture_pixels_come_from_view(tmp_path):
    mesh = _flat_quad_mesh()
    (rgb, depth, m2c), k = _view_looking_down(rgb_value=200)
    bake(mesh, [(rgb, depth, m2c)], k, str(tmp_path / "m.obj"),
         str(tmp_path / "m.mtl"), str(tmp_path / "t.png"))
    texture = np.asarray(Image.open(tmp_path / "t.png"))
    painted = texture[texture.max(axis=2) > 0]
    assert len(painted) > 0
    # mean of painted texels must be near the view's uniform color
    assert abs(painted.mean() - 200) < 15


def test_bake_skips_honestly_above_max_triangles(tmp_path):
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=0.2, resolution=200)
    mesh.compute_vertex_normals()
    (rgb, depth, m2c), k = _view_looking_down()
    metrics = bake(mesh, [(rgb, depth, m2c)], k,
                   str(tmp_path / "m.obj"), str(tmp_path / "m.mtl"),
                   str(tmp_path / "t.png"))
    assert metrics is not None and metrics["skipped"]
    assert not (tmp_path / "m.obj").exists()


def test_bake_no_view_returns_none(tmp_path):
    mesh = _flat_quad_mesh()
    result = bake(mesh, [], np.eye(3), str(tmp_path / "m.obj"),
                  str(tmp_path / "m.mtl"), str(tmp_path / "t.png"))
    assert result is None


def test_bake_occluded_view_not_projected(tmp_path):
    """Depth showing a wall at 0.5 m: the depth-consistency check must
    reject every texel of the occluded surface (never faked)."""
    mesh = _flat_quad_mesh()
    (rgb, depth, m2c), k = _view_looking_down()
    depth_occluder = np.full((240, 320), 0.5, dtype=np.float64)
    metrics = bake(mesh, [(rgb, depth_occluder, m2c)], k,
                   str(tmp_path / "m.obj"), str(tmp_path / "m.mtl"),
                   str(tmp_path / "t.png"))
    if metrics is not None:
        assert metrics.get("skipped") or metrics["triangles_painted"] == 0
