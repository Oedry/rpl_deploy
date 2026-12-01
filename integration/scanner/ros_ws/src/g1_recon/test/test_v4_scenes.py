"""V4 scenes F1-F5 + F9: composition, MuJoCo loading, ground-truth roles,
and the navigation plumbing (0.42 m margin untouched).

The walker scene is never modified: each scene is composed at runtime from
BASE_SCENE + extra geoms, written under data/v4_scenes/<name>/ with a
ground_truth.yaml carrying roles (target/support/obstacle) and
expectations for the reconstruction reports.
"""

import math

import pytest
import yaml

from g1_recon.v3_nav import nav_obstacles, scene_ground_truth
from g1_recon.v4_scenes import EXPECTATIONS, SCENES, build_v4_scene


@pytest.mark.parametrize("name", sorted(SCENES))
def test_v4_scene_builds_and_loads_in_mujoco(name, tmp_path):
    import mujoco

    xml_path, gt_path = build_v4_scene(name, out_dir=tmp_path / name)
    assert xml_path.is_file() and gt_path.is_file()
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    gt = yaml.safe_load(gt_path.read_text())
    # expectations declared, carried into the GT for the recon reports
    assert gt["scene"]["expectations"] == EXPECTATIONS[name]
    roles = {n: o["role"] for n, o in gt["objects"].items()}
    assert "target" in roles.values()
    assert gt["target"]["name"] in gt["objects"]
    assert gt["target"]["bounding_radius_m"] > 0
    # every GT object must exist as a named geom in the composed scene
    for obj_name in gt["objects"]:
        geom = f"v4_{obj_name}"
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM,
                                 geom) >= 0, f"{geom} missing in {name}"


@pytest.mark.parametrize("name", sorted(SCENES))
def test_v4_scene_composition_deterministic(name, tmp_path):
    xml_a, gt_a = build_v4_scene(name, out_dir=tmp_path / "a")
    xml_b, gt_b = build_v4_scene(name, out_dir=tmp_path / "b")
    assert xml_a.read_bytes() == xml_b.read_bytes()
    assert gt_a.read_bytes() == gt_b.read_bytes()


def test_f1_target_stands_on_floor_no_support():
    _, gt_path = build_v4_scene("f1_sol")
    gt = yaml.safe_load(gt_path.read_text())
    roles = set(o["role"] for o in gt["objects"].values())
    assert roles == {"target"}
    tgt = gt["objects"]["cible"]
    bottom = tgt["position_xyz_m"][2] - tgt["dimensions_xyz_m"][2] / 2
    assert bottom == pytest.approx(0.0, abs=1e-6)
    assert "floor" in gt["target"]["unobservable"] or \
        gt["target"]["unobservable"].startswith("none declared")


@pytest.mark.parametrize("name", ["f2_socle", "f3_socle_obstacle_lateral",
                                  "f4_obstacles_multiples",
                                  "f6_masque_partiel", "f8_encombre",
                                  "f9_realiste_socle", "f10_mixte"])
def test_v4_target_rests_on_pedestal(name):
    _, gt_path = build_v4_scene(name)
    gt = yaml.safe_load(gt_path.read_text())
    sup = gt["objects"]["pedestal"]
    sup_top = sup["position_xyz_m"][2] + sup["dimensions_xyz_m"][2] / 2
    tgt = gt["objects"][gt["target"]["name"]]
    if tgt.get("type") == "mesh":
        # V5.2: a library mesh is placed at its OBJ origin, which is NOT
        # necessarily the bbox center (025_mug is bottom-anchored). The real
        # bottom is pos_z + local_min_z (this test previously assumed a
        # centered mesh and passed while the mug floated ~4 cm above the
        # pedestal in f9).
        from g1_recon.v4_scenes import LIBRARY_DIR, _obj_min_z
        local_z_min = _obj_min_z(LIBRARY_DIR / tgt["library_id"] / "visual.obj")
        tgt_bottom = tgt["position_xyz_m"][2] + local_z_min
    else:
        tgt_bottom = tgt["position_xyz_m"][2] - tgt["dimensions_xyz_m"][2] / 2
    # 1e-4: _gt_object rounds positions to 4 decimals (mesh bbox centers)
    assert tgt_bottom == pytest.approx(sup_top, abs=1e-4)
    assert "never visible" in gt["target"]["unobservable"]


@pytest.mark.parametrize("name", ["f3_socle_obstacle_lateral",
                                  "f4_obstacles_multiples",
                                  "f5_tailles_variees",
                                  "f6_masque_partiel", "f8_encombre",
                                  "f10_mixte"])
def test_v4_obstacles_clear_of_target_keepout(name):
    """No obstacle may overlap the target bounding circle: the objects are
    physically separate (the robot must never touch or displace anything).
    The shared robot-radius + safety-margin clearance applies
    to the robot base and is enforced by avoid_point/_sector_route, tested
    in test_v3_scenes.py."""
    _, gt_path = build_v4_scene(name)
    gt = yaml.safe_load(gt_path.read_text())
    cx, cy = gt["target"]["center_xyz_m"][:2]
    r = float(gt["target"]["bounding_radius_m"])
    for obj in gt["objects"].values():
        if obj["role"] != "obstacle":
            continue
        x, y = obj["position_xy_m"]
        if "radius_m" in obj:
            obs_r = float(obj["radius_m"])
        else:
            dims = obj["dimensions_xyz_m"]
            obs_r = max(dims[0], dims[1]) / 2.0
        assert math.hypot(x - cx, y - cy) >= r + obs_r - 1e-9


def test_nav_obstacles_from_v4_gt_excludes_target_stack(monkeypatch):
    """scan_manager reads the scene GT through G1_SCENE_XML; target and
    support must never enter the navigation obstacle list (they follow the
    object keep-out convention), obstacles must."""
    import mujoco  # noqa: F401  (scene must load: env sanity)

    _, gt_path = build_v4_scene("f4_obstacles_multiples")
    monkeypatch.setenv("G1_SCENE_XML", str(gt_path.parent / "scene.xml"))
    gt = scene_ground_truth(gt_debug=True)
    assert gt is not None
    assert gt["scene"]["name"] == "f4_obstacles_multiples"

    nav = nav_obstacles((0.0, 0.0), 0.12, gt_debug=True)
    names = set()
    for obj_name, obj in gt["objects"].items():
        if obj["role"] in ("target", "support"):
            assert obj["position_xy_m"] not in [(x, y) for x, y, _ in nav]
        else:
            names.add(obj_name)
    assert len(nav) == len(names) == 4

    # f2: only target + support -> no navigation obstacle at all
    _, gt2 = build_v4_scene("f2_socle")
    monkeypatch.setenv("G1_SCENE_XML", str(gt2.parent / "scene.xml"))
    assert nav_obstacles((0.0, 0.0), 0.12, gt_debug=True) == []


def test_f9_library_target_carries_metadata():
    _, gt_path = build_v4_scene("f9_realiste_socle")
    gt = yaml.safe_load(gt_path.read_text())
    tgt_obj = gt["objects"][gt["target"]["name"]]
    assert tgt_obj["role"] == "target"
    assert tgt_obj["library_id"] == "025_mug"
    assert "license" in tgt_obj
    dims = tgt_obj["dimensions_xyz_m"]
    assert all(d > 0 for d in dims) and max(dims) < 0.5  # meters, mug-sized
    visual = gt_path.parent.parent.parent.parent / \
        "assets/object_library/025_mug/visual.obj"
    assert visual.is_file()


def test_unknown_v4_scene_rejected():
    with pytest.raises(ValueError):
        build_v4_scene("f99_inconnu")
