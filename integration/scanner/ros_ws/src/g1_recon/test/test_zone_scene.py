"""Mission 9, step 1: zone scene generation (pure tests, no heavy run)."""

import numpy as np
import pytest
import yaml

from g1_recon import zone_scene


def _load_model(tmp_path, seed, variant):
    import mujoco

    xml_path, gt_path = zone_scene.build_zone_scene(
        seed, variant, out_dir=tmp_path / f"zone_{variant}_{seed}"
    )
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    return model, xml_path, gt_path


def _geom_by_name(model, name):
    import mujoco

    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert gid >= 0, f"missing geom {name}"
    return gid


def test_zone_scene_a_loads_with_expected_objects(tmp_path):
    import mujoco

    model, xml_path, gt_path = _load_model(tmp_path, 29, "A")
    for name in ("floor", "zone_fut_cyl", "zone_fut_ogive",
                 "zone_caisse_1", "zone_caisse_2", "zone_caisse_3",
                 "zone_wall"):
        _geom_by_name(model, name)
    assert xml_path.exists() and gt_path.exists()

    gt = yaml.safe_load(gt_path.read_text())
    assert gt["variant"] == "A"
    caisse_gt = gt["objects"]["caisse_1"]["dimensions_xyz_m"]
    gid = _geom_by_name(model, "zone_caisse_1")
    np.testing.assert_allclose(np.array(model.geom_size[gid]) * 2.0,
                               np.array(caisse_gt), atol=1e-9)

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for pair in ("zone_caisse_1", "zone_caisse_2", "zone_caisse_3"):
        gid = _geom_by_name(model, pair)
        dist = mujoco.mj_geomDistance(
            model, data, _geom_by_name(model, "floor"), gid, 2.0, None)
        assert dist >= -1e-6, f"{pair} intersects the floor"


def test_zone_scene_a_objects_are_spaced(tmp_path):
    gaps = zone_scene.zone_layout_gaps(29, "A")
    for pair, gap in gaps.items():
        assert gap >= 0.05, f"{pair} too close in variant A: {gap}"


def test_zone_scene_b_has_touching_and_masked_objects(tmp_path):
    gaps = zone_scene.zone_layout_gaps(29, "B")
    assert gaps["caisse_1-caisse_2"] <= 0.01, "B must contain touching objects"
    assert gaps["fut-caisse_3"] <= 0.06, "B must contain a masked object"


def test_zone_scene_gt_determinism(tmp_path):
    _, _, gt_a1 = _load_model(tmp_path, 29, "A")
    _, _, gt_a2 = _load_model(tmp_path, 29, "A")
    assert yaml.safe_load(gt_a1.read_text()) == yaml.safe_load(gt_a2.read_text())
    _, _, gt_b = _load_model(tmp_path, 47, "A")
    assert yaml.safe_load(gt_a1.read_text())["objects"] != \
        yaml.safe_load(gt_b.read_text())["objects"]


def test_zone_scene_objects_inside_zone(tmp_path):
    for variant in ("A", "B"):
        _, _, gt_path = _load_model(tmp_path, 11, variant)
        gt = yaml.safe_load(gt_path.read_text())
        zone = gt["zone"]
        for name, obj in gt["objects"].items():
            if name == "wall":
                continue
            x, y = obj["position_xy_m"]
            assert zone["x_min"] < x < zone["x_max"], (name, x)
            assert zone["y_min"] < y < zone["y_max"], (name, y)
