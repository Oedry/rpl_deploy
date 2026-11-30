"""V5.2 reconstruction quality: scene composition + exports honesty tests.

Deterministic, lightweight (no bag reading, no TSDF integration).
"""
from pathlib import Path

import numpy as np
import open3d as o3d
import pytest
import yaml

from g1_recon.v4_scenes import _obj_min_z, build_v4_scene, LIBRARY_DIR
from g1_recon.zone_reconstruct import resolve_detail_poi
from g1_recon.v2_exports import v2_exports


def test_obj_min_z_bottom_anchored_mug():
    # 025_mug local bbox starts at ~-0.0005: bottom-anchored, NOT centered.
    zmin = _obj_min_z(LIBRARY_DIR / "025_mug" / "visual.obj")
    assert abs(zmin - (-0.000532)) < 1e-3


def test_f9_mug_rests_on_pedestal(tmp_path):
    """V5.2 regression: the mug used to float ~4 cm above the pedestal
    (placed at top + height/2 as if the mesh were centered)."""
    xml_path, gt_path = build_v4_scene("f9_realiste_socle")
    import xml.etree.ElementTree as ET
    root = ET.parse(str(xml_path)).getroot()
    mug_geom = None
    pedestal_geom = None
    for geom in root.iter("geom"):
        if geom.get("name") == "v4_025_mug":
            mug_geom = geom
        if geom.get("name") == "v4_pedestal":
            pedestal_geom = geom
    assert mug_geom is not None and pedestal_geom is not None
    ped_top = float(np.array(pedestal_geom.get("pos").split(),
                             dtype=float)[2]) + 0.35 / 2.0
    mug_pos = np.array(mug_geom.get("pos").split(), dtype=float)
    local_z_min = _obj_min_z(LIBRARY_DIR / "025_mug" / "visual.obj")
    mug_bottom = mug_pos[2] + local_z_min
    assert abs(mug_bottom - ped_top) < 1e-3

    gt = yaml.safe_load(gt_path.read_text())
    tgt = gt["objects"][gt["target"]["name"]]
    assert abs(tgt["position_xyz_m"][2] - mug_pos[2]) < 1e-3


def test_object_entry_keeps_mesh_target():
    """V5.2 regression: a library-mesh target (GT type 'mesh') used to be
    dropped by _object_entry, so /selection/propose returned 400
    "aucune géométrie connue" on f9_realiste_socle."""
    from g1_recon.environment_map import _object_entry
    entry = _object_entry("025_mug", {
        "role": "target", "type": "mesh",
        "position_xy_m": [0.0, 0.0],
        "position_xyz_m": [0.0, 0.0, 0.3907],
        "dimensions_xyz_m": [0.117, 0.0931, 0.0813],
    })
    assert entry is not None
    assert entry["role"] == "target"
    assert entry["footprint_xy_m"] == [0.117, 0.0931]
    from g1_recon.environment_map import footprint_radius
    assert footprint_radius(entry) > 0.05


def test_resolve_detail_poi():
    # explicit CLI center wins
    assert resolve_detail_poi([1.0, 2.0], (0.5, -0.5)) == [0.5, -0.5]
    # no CLI center: recorded POI passes through (including empty list)
    assert resolve_detail_poi([1.0, 2.0], None) == [1.0, 2.0]
    assert resolve_detail_poi([], None) is None  # V5.3: absence explicite
    assert resolve_detail_poi(None, None) is None


def test_v2_exports_honest_annotations(tmp_path):
    """mesh_raw == mesh_clean == mesh_vertex_color must be EXPLAINED in the
    metrics, not left as a suspicious identical SHA-256."""
    mesh = o3d.geometry.TriangleMesh.create_box(0.1, 0.1, 0.1)
    mesh.paint_uniform_color([0.5, 0.5, 0.5])
    clean = tmp_path / "zone_context.ply"
    o3d.io.write_triangle_mesh(str(clean), mesh)
    (tmp_path / "geometry").mkdir(exist_ok=True)
    intrinsic = o3d.camera.PinholeCameraIntrinsic(640, 480, 609.0, 609.0,
                                                  319.5, 239.5)
    v2_exports(tmp_path, mesh, mesh, [], intrinsic, {},
               clean_filename="zone_context.ply", bake_texture=False)
    import json as _json
    mm = _json.loads(
        (tmp_path / "geometry" / "mesh_metrics.json").read_text())
    assert mm["raw_equals_clean"] is True
    assert mm["raw_equals_clean_reason"]
    cm = _json.loads(
        (tmp_path / "color" / "color_metrics.json").read_text())
    assert cm["vertex_color_is_copy"] is True
    assert cm["vertex_color_source"] == "zone_context.ply"
    tm = _json.loads(
        (tmp_path / "texture" / "texture_metrics.json").read_text())
    assert tm["skipped"] is True
    assert tm["reason"].startswith("texture baking disabled")
