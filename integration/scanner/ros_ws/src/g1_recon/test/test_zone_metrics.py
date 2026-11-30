"""Mission 9, step 3: zone metrics against a perfect synthetic mesh."""

import numpy as np
import open3d as o3d
import pytest
import yaml

from g1_recon.zone_reconstruct import sdf_trunc_for
from g1_recon.zone_metrics import evaluate_zone


def _perfect_mesh(tmp_path):
    """Mesh exactly matching the GT: ground plate, wall, three crates."""
    gt = {
        "zone": {"x_min": -2.0, "x_max": 2.0, "y_min": -2.0, "y_max": 2.0},
        "objects": {
            "caisse_1": {"type": "box", "position_xy_m": [-1.2, 0.6],
                         "dimensions_xyz_m": [0.4, 0.3, 0.25]},
            "caisse_2": {"type": "box", "position_xy_m": [0.9, 0.9],
                         "dimensions_xyz_m": [0.5, 0.5, 0.3]},
            "caisse_3": {"type": "box", "position_xy_m": [1.1, -0.8],
                         "dimensions_xyz_m": [0.3, 0.3, 0.5]},
            "wall": {"type": "box", "position_xyz_m": [0.0, 1.95, 0.6],
                     "dimensions_xyz_m": [2.0, 0.1, 1.2]},
        },
        "reference_distances_m": {"caisse_1-caisse_2": 2.1213,
                                  "caisse_1-caisse_3": 2.6926,
                                  "caisse_2-caisse_3": 1.7117},
    }
    gt_path = tmp_path / "gt.yaml"
    gt_path.write_text(yaml.safe_dump(gt))

    mesh = o3d.geometry.TriangleMesh()
    ground = o3d.geometry.TriangleMesh.create_box(4.0, 4.0, 0.002)
    ground.translate((-2.0, -2.0, -0.002))
    mesh += ground
    for name, obj in gt["objects"].items():
        dims = np.asarray(obj["dimensions_xyz_m"])
        if name == "wall":
            center = np.asarray(obj["position_xyz_m"])
        else:
            center = np.asarray(list(obj["position_xy_m"]) + [dims[2] / 2.0])
        box = o3d.geometry.TriangleMesh.create_box(
            dims[0], dims[1], dims[2])
        box.translate((center - dims / 2.0) - np.array([0, 0, 0]))
        box = box.subdivide_midpoint(2)  # densify vertices, geometry unchanged
        mesh += box
    mesh.compute_vertex_normals()
    return mesh, gt_path


def test_sdf_trunc_floor():
    assert sdf_trunc_for(0.003) == 0.012
    assert sdf_trunc_for(0.01) == 0.03


def test_perfect_zone_metrics_are_near_zero(tmp_path):
    mesh, gt_path = _perfect_mesh(tmp_path)
    metrics = evaluate_zone(mesh, gt_path, samples=20000, seed=0)
    assert metrics["p95_surface_mm"] <= 1.0, metrics["p95_surface_mm"]
    assert metrics["completeness_15mm"] >= 0.99
    for name, obj in metrics["reference_errors"]["objects"].items():
        assert obj["dimension_errors_mm"] is not None
        assert max(abs(v) for v in obj["dimension_errors_mm"]) <= 1.0, \
            (name, obj)
    for pair, value in metrics["reference_errors"]["distances"].items():
        assert value["error_pct"] <= 0.5, (pair, value)


def test_perturbed_zone_metrics_detect_error(tmp_path):
    mesh, gt_path = _perfect_mesh(tmp_path)
    vertices = np.asarray(mesh.vertices)
    vertices[:, 2] += 0.05  # 5 cm vertical shift of everything
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    metrics = evaluate_zone(mesh, gt_path, samples=20000, seed=0)
    assert metrics["p95_surface_mm"] >= 40.0


# --- V4.1: empty POI must not crash zone_reconstruct -----------------------

def test_refine_center_with_empty_poi():
    """UI writes poi_xy_m: [] when no POI was clicked; this used to crash
    with IndexError (failed_zone_20261128_101224)."""
    from g1_recon.zone_reconstruct import _refine_center
    polygon = np.asarray([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]])
    assert _refine_center(None, polygon) == (1.0, 1.0)
    assert _refine_center([], polygon) == (1.0, 1.0)


def test_refine_center_with_poi():
    from g1_recon.zone_reconstruct import _refine_center
    polygon = np.asarray([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]])
    assert _refine_center([0.3, 0.7], polygon) == (0.3, 0.7)
