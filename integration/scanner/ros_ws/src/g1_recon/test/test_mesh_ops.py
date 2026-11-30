"""Tests of mesh_ops: color-preserving crop, encoding-safe RGB, stats.

Root cause covered here (G1V2 Phase 3): the old zone crops rebuilt
TriangleMesh(vertices, triangles) without vertex colors, so every zone
download was white. subset_mesh must preserve colors.
"""
import numpy as np
import open3d as o3d
import pytest

from g1_recon.mesh_ops import (
    mesh_color_stats,
    rgb_from_image_msg,
    subset_mesh,
)


class FakeImageMsg:
    """Minimal sensor_msgs/Image stand-alone (no rclpy needed)."""

    def __init__(self, array, encoding, step=None):
        self.height, self.width = array.shape[:2]
        self.encoding = encoding
        self.step = step if step is not None else array.nbytes // self.height
        self.data = array.tobytes()


def _box_mesh():
    mesh = o3d.geometry.TriangleMesh.create_box(1.0, 1.0, 1.0)
    colors = np.linspace(0, 1, len(mesh.vertices))[:, None] * \
        np.array([[1.0, 0.5, 0.25]])
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    mesh.compute_vertex_normals()
    return mesh


def test_subset_mesh_preserves_colors():
    mesh = _box_mesh()
    vertices = np.asarray(mesh.vertices)
    keep = vertices[:, 0] <= 0.5  # keep half the box
    sub = subset_mesh(mesh, keep)
    assert len(sub.vertices) > 0 and len(sub.triangles) > 0
    assert sub.has_vertex_colors()
    old = np.asarray(mesh.vertex_colors)[np.nonzero(keep)[0]]
    assert np.allclose(np.asarray(sub.vertex_colors), old)


def test_subset_mesh_remap_is_correct():
    mesh = _box_mesh()
    keep = np.zeros(len(mesh.vertices), dtype=bool)
    keep[[0, 1, 2]] = True
    sub = subset_mesh(mesh, keep)
    assert len(sub.vertices) == 3
    assert np.allclose(np.asarray(sub.vertices),
                       np.asarray(mesh.vertices)[:3])


def test_subset_mesh_input_untouched():
    mesh = _box_mesh()
    before = np.asarray(mesh.vertices).copy()
    subset_mesh(mesh, np.asarray(mesh.vertices)[:, 0] <= 0.5)
    assert np.allclose(np.asarray(mesh.vertices), before)
    assert len(mesh.triangles) == 12


def test_subset_mesh_empty_result():
    mesh = _box_mesh()
    sub = subset_mesh(mesh, np.zeros(len(mesh.vertices), dtype=bool))
    assert len(sub.triangles) == 0


def test_rgb_from_image_msg_rgb8():
    array = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
    msg = FakeImageMsg(array, "rgb8")
    assert np.array_equal(rgb_from_image_msg(msg), array)


def test_rgb_from_image_msg_bgr8_swaps():
    array = np.zeros((1, 2, 3), dtype=np.uint8)
    array[0, 0] = [1, 2, 3]  # b, g, r
    out = rgb_from_image_msg(FakeImageMsg(array, "bgr8"))
    assert out[0, 0].tolist() == [3, 2, 1]  # r, g, b


def test_rgb_from_image_msg_rgba8_drops_alpha():
    array = np.zeros((1, 2, 4), dtype=np.uint8)
    array[0, 1] = [10, 20, 30, 255]
    out = rgb_from_image_msg(FakeImageMsg(array, "rgba8"))
    assert out.shape == (1, 2, 3)
    assert out[0, 1].tolist() == [10, 20, 30]


def test_rgb_from_image_msg_unknown_encoding_raises():
    array = np.zeros((2, 2, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="yuv422"):
        rgb_from_image_msg(FakeImageMsg(array, "yuv422"))


def test_mesh_color_stats():
    mesh = _box_mesh()
    stats = mesh_color_stats(mesh)
    assert stats["has_vertex_colors"]
    assert stats["vertices"] == len(mesh.vertices)
    assert 0.0 <= stats["colored_ratio"] <= 1.0
    assert stats["mean_rgb"] == pytest.approx([0.5, 0.25, 0.125], abs=0.01)


def test_mesh_color_stats_no_colors():
    mesh = o3d.geometry.TriangleMesh.create_box(1, 1, 1)
    stats = mesh_color_stats(mesh)
    assert stats["has_vertex_colors"] is False

# ---- G1V2 HOLES: local, identified hole filling (never fake data) ----

def _grid_with_holes(cells):
    """0.2 x 0.2 m planar grid (20x20 cells = 800 triangles) with the two
    triangles of each given grid cell removed: one removed cell is a
    4-edge hole of 4 cm perimeter, i.e. a realistic small TSDF hole."""
    n = 20
    step = 0.2 / n
    vertices, triangles = [], []
    for j in range(n + 1):
        for i in range(n + 1):
            vertices.append([i * step, j * step, 0.0])
    def vid(i, j):
        return j * (n + 1) + i
    for j in range(n):
        for i in range(n):
            a, b = vid(i, j), vid(i + 1, j)
            c, d = vid(i, j + 1), vid(i + 1, j + 1)
            triangles.append([a, b, d])
            triangles.append([a, d, c])
    triangles = np.asarray(triangles)
    drop = []
    for (i, j) in cells:
        drop.append((j * n + i) * 2)      # triangle [a, b, d]
        drop.append((j * n + i) * 2 + 1)  # triangle [a, d, c]
    drop = np.asarray(sorted(set(drop)))
    keep = np.setdiff1d(np.arange(len(triangles)), drop)
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices),
        o3d.utility.Vector3iVector(triangles[keep]))
    colors = np.ones((len(vertices), 3)) * [0.7, 0.1, 0.1]
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    mesh.compute_vertex_normals()
    return mesh


def test_fill_small_holes_fills_and_reports():
    from g1_recon.mesh_ops import fill_small_holes
    holed = _grid_with_holes([(10, 10), (13, 12)])
    filled, report = fill_small_holes(holed)
    assert report["interpolated_not_observed"] is True
    assert report["holes_filled"] >= 1
    assert report["triangles_added"] == report["holes_filled"] * 2 or \
        report["triangles_added"] >= report["holes_filled"]
    # no new vertices, colors untouched
    assert len(filled.vertices) == len(holed.vertices)
    assert np.allclose(np.asarray(filled.vertex_colors),
                       np.asarray(holed.vertex_colors))
    # filled holes are flat on the z=0 plane
    for hole in report["filled"]:
        assert abs(hole["centroid_xyz_m"][2]) < 0.002


def test_fill_small_holes_after_fill_no_small_open_edges():
    from g1_recon.mesh_ops import fill_small_holes
    from g1_recon.mesh_ops import boundary_loops
    holed = _grid_with_holes([(10, 10), (13, 12)])
    filled, report = fill_small_holes(holed)
    assert report["holes_filled"] >= 1
    remaining = boundary_loops(filled)
    assert len(remaining) == 1  # only the outer square contour


def test_fill_small_holes_skips_large_holes():
    from g1_recon.mesh_ops import fill_small_holes
    holed = _grid_with_holes([(i, j) for i in range(5, 15) for j in range(5, 15)])  # 0.1 m blob
    _, report = fill_small_holes(holed, max_edges=16,
                                 max_perimeter_m=0.05)
    assert report["holes_filled"] == 0
    assert report["holes_skipped"]["too_large"] >= 1


def test_fill_small_holes_does_not_modify_input():
    from g1_recon.mesh_ops import fill_small_holes
    holed = _grid_with_holes([(10, 10), (13, 12)])
    before_tris = len(holed.triangles)
    before_verts = len(holed.vertices)
    fill_small_holes(holed)
    assert len(holed.triangles) == before_tris
    assert len(holed.vertices) == before_verts


def test_fill_small_holes_clean_mesh_unchanged():
    from g1_recon.mesh_ops import fill_small_holes
    mesh = _box_mesh()
    _, report = fill_small_holes(mesh)
    assert report["holes_filled"] == 0

