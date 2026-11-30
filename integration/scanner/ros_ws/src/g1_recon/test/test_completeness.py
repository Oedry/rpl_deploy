"""G1 completeness metric: full box scores high, truncated box low."""
from pathlib import Path

import numpy as np
import open3d as o3d
import yaml

from g1_recon.verify_scale import (
    COMPLETENESS_TOLERANCE_M,
    evaluate_completeness,
    sample_box_surface,
)


def _ground_truth_file(tmp_path):
    payload = {
        "object": {
            "position_xyz_m": [0.0, 0.0, 0.04],
            "dimensions_xyz_m": [0.2, 0.12, 0.08],
        }
    }
    path = tmp_path / "ground_truth.yaml"
    path.write_text(yaml.safe_dump(payload))
    return path


def _dense_box_mesh(tmp_path, keep_top=True):
    mesh = o3d.geometry.TriangleMesh.create_box(0.2, 0.12, 0.08)
    mesh.translate((-0.1, -0.06, 0.0))
    # edge length after k midpoint subdivisions = 0.2 / 2**k; need < 5 mm
    # (the metric measures distance to the nearest MESH VERTEX)
    for _ in range(6):
        mesh = mesh.subdivide_midpoint()
    if not keep_top:
        vertices = np.asarray(mesh.vertices)
        triangles = np.asarray(mesh.triangles)
        keep = vertices[triangles].reshape(-1, 3)[:, 2] < 0.079
        triangles = triangles[keep.reshape(-1, 3).all(axis=1)]
        mesh.triangles = o3d.utility.Vector3iVector(triangles)
        mesh.remove_unreferenced_vertices()
    path = str(tmp_path / ("box_full.ply" if keep_top else "box_cut.ply"))
    o3d.io.write_triangle_mesh(path, mesh)
    return o3d.io.read_triangle_mesh(path)


def test_full_box_completeness_high(tmp_path):
    truth = _ground_truth_file(tmp_path)
    mesh = _dense_box_mesh(tmp_path, keep_top=True)
    result = evaluate_completeness(mesh, truth)
    assert result["completeness_5mm"] >= 0.95
    assert all(v >= 0.90 for v in result["per_face"].values())


def test_truncated_box_completeness_low(tmp_path):
    truth = _ground_truth_file(tmp_path)
    mesh = _dense_box_mesh(tmp_path, keep_top=False)
    result = evaluate_completeness(mesh, truth)
    # top face has no mesh of its own -> only border-band GT samples stay
    # within 5 mm of the walls' upper-edge vertices (measured 0.124)
    assert result["per_face"]["top"] <= 0.30
    assert result["completeness_5mm"] < 0.90
    assert result["tolerance_m"] == COMPLETENESS_TOLERANCE_M


def test_sample_box_surface_labels():
    points, labels, names = sample_box_surface(
        (0.0, 0.0, 0.04), (0.2, 0.12, 0.08), samples=600, seed=0)
    assert len(points) == 600 and len(labels) == 600
    # bottom excluded by default (never externally visible), 5 faces,
    # counts proportional to face area
    assert names == ["front_y-", "back_y+", "left_x-", "right_x+", "top"]
    counts = {name: int((labels == i).sum()) for i, name in enumerate(names)}
    assert counts["top"] > counts["front_y-"] > counts["left_x-"]
    assert sum(counts.values()) == 600
    points_all, labels_all, names_all = sample_box_surface(
        (0.0, 0.0, 0.04), (0.2, 0.12, 0.08), samples=600, seed=0,
        include_bottom=True)
    assert len(names_all) == 6 and "bottom" in names_all
    assert len(points_all) == 600
    # every point lies on the box surface
    local = np.abs(points - np.array([0.0, 0.0, 0.04]))
    on_surface = np.any(
        np.abs(local - np.array([0.1, 0.06, 0.04])) < 1e-9, axis=1)
    assert on_surface.all()
