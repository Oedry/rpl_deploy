import numpy as np

from g1_recon.verify_scale import point_to_box_surface_distances


def test_point_to_box_surface_distance_inside_face_and_corner():
    points = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.003, 0.0, 0.0],
        [1.003, 1.004, 0.0],
    ])
    distances = point_to_box_surface_distances(
        points,
        center=(0.0, 0.0, 0.0),
        dimensions=(2.0, 2.0, 2.0),
    )

    np.testing.assert_allclose(distances, [1.0, 0.0, 0.003, 0.005], atol=1e-12)


def _box_truth(tmp_path):
    import yaml

    truth = {"object": {
        "position_xyz_m": [0.0, 0.0, 0.04],
        "dimensions_xyz_m": [0.2, 0.12, 0.08],
    }}
    path = tmp_path / "ground_truth.yaml"
    path.write_text(yaml.safe_dump(truth))
    return path


def _clean_box_mesh():
    import open3d as o3d

    mesh = o3d.geometry.TriangleMesh.create_box(0.2, 0.12, 0.08)
    mesh.translate((-0.1, -0.06, 0.0))
    mesh.compute_vertex_normals()
    return mesh


def test_visual_metrics_surface_completeness_separates_punctured_mesh(tmp_path):
    """A mesh with 40% of its triangles removed must score far lower on
    surface-based completeness than the clean box (the old vertex-based
    metric could be satisfied by a dense flake cloud)."""
    import open3d as o3d

    from g1_recon.verify_scale import evaluate_visual_metrics

    truth = _box_truth(tmp_path)
    clean = _clean_box_mesh()
    rng = np.random.default_rng(0)
    punctured = o3d.geometry.TriangleMesh(clean)
    triangles = np.asarray(punctured.triangles)
    keep = rng.random(len(triangles)) >= 0.4
    punctured.triangles = o3d.utility.Vector3iVector(triangles[keep])
    punctured.remove_unreferenced_vertices()

    clean_metrics = evaluate_visual_metrics(clean, truth, samples=6000)
    punctured_metrics = evaluate_visual_metrics(punctured, truth, samples=6000)
    assert clean_metrics["surface_completeness_5mm"] >= 0.95
    assert punctured_metrics["surface_completeness_5mm"] < 0.90
    assert punctured_metrics["surface_completeness_5mm"] < \
        clean_metrics["surface_completeness_5mm"] - 0.1
    assert punctured_metrics["border_edges"] > clean_metrics["border_edges"]
    assert clean_metrics["hole_area_fraction_5mm"] < \
        punctured_metrics["hole_area_fraction_5mm"]


def test_visual_metrics_planarity_clean_vs_noisy(tmp_path):
    """Vertices displaced by 6 mm along the face normals must raise the
    per-face RMS above the clean box RMS."""
    import open3d as o3d

    from g1_recon.verify_scale import evaluate_visual_metrics

    truth = _box_truth(tmp_path)
    clean = _clean_box_mesh()
    noisy = o3d.geometry.TriangleMesh(clean)
    rng = np.random.default_rng(1)
    vertices = np.asarray(noisy.vertices).copy()
    # move the top face up and the bottom face down by 6 mm: the GT top face
    # (z = 0.08) is then 6 mm from the mesh surface
    vertices[:, 2] += np.where(vertices[:, 2] > 0.04, 0.006, -0.006)
    noisy.vertices = o3d.utility.Vector3dVector(vertices)

    clean_metrics = evaluate_visual_metrics(clean, truth, samples=6000)
    noisy_metrics = evaluate_visual_metrics(noisy, truth, samples=6000)
    clean_top = clean_metrics["per_face"]["top"]
    noisy_top = noisy_metrics["per_face"]["top"]
    assert noisy_top["rms_mm"] > clean_top["rms_mm"] + 3.0
    assert clean_top["rms_mm"] < 1.0
