"""V4: tests du registre central des environnements (scene_registry).

Le registre est la source de vérité du sélecteur de scène : identifiants
seuls acceptés (jamais de chemin du navigateur), scènes réellement
utilisables uniquement, résolution env > sélection > défaut.
"""
import json
import os
from pathlib import Path

import pytest

from g1_recon import scene_registry as sr


@pytest.fixture(autouse=True)
def isolated_selection(tmp_path, monkeypatch):
    """Jamais d'écriture dans la vraie sélection de session pendant les tests."""
    monkeypatch.setenv(
        "G1_SCENE_SELECTION", str(tmp_path / "scene_selection.json"))
    monkeypatch.delenv("G1_SCENE_XML", raising=False)


def test_registry_contains_expected_scenes():
    ids = {entry["id"] for entry in sr.available_scenes()}
    assert {"box_simple", "f1_sol", "f2_socle",
            "f3_socle_obstacle_lateral", "n1_socle"} <= ids


def test_g1_scanner_offers_only_rico():
    scenes = sr.selectable_scenes()
    assert len(scenes) == 1
    assert scenes[0]["id"] == "rico"
    assert scenes[0]["name"] == "RICO"
    assert Path(scenes[0]["xml"]).resolve() == sr.RICO_SCENE_XML.resolve()
    assert Path(scenes[0]["xml"]).name == "rico_scene_g1_43dof_static.xml"
    assert Path(scenes[0]["xml"]).is_file()
    assert sr.scene_by_id("rico") == scenes[0]
    assert sr.id_for_xml(scenes[0]["xml"]) == "rico"


def test_registry_entries_are_complete():
    for entry in sr.available_scenes():
        assert entry["name"] and entry["description"]
        assert entry["difficulty"] in (1, 2, 3)
        assert isinstance(entry["elements"], list)
        assert Path(entry["xml"]).is_file()
        assert entry["preview"] is None or Path(entry["preview"]).is_file()


def test_every_scene_loads_in_mujoco_with_camera():
    mujoco = pytest.importorskip("mujoco")
    for entry in sr.available_scenes():
        model = mujoco.MjModel.from_xml_path(entry["xml"])
        camera_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_CAMERA, "d435i_rgb_camera")
        assert camera_id >= 0, f"{entry['id']}: caméra absente"
        assert mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT,
            "floating_base_joint") >= 0, f"{entry['id']}: base absente"


def test_unknown_scene_id_is_not_a_path():
    assert sr.scene_by_id("models/g1_pipeline_test.xml") is None
    assert sr.scene_by_id("../../etc/passwd") is None
    assert sr.scene_by_id("") is None
    with pytest.raises(KeyError):
        sr.scene_xml_for_id("id_inexistant")
    with pytest.raises(KeyError):
        sr.save_scene_selection("id_inexistant")


def test_selection_roundtrip_and_clear(tmp_path):
    sr.save_scene_selection("f1_sol")
    assert sr.load_scene_selection() == "f1_sol"
    assert json.loads(
        Path(os.environ["G1_SCENE_SELECTION"]).read_text())["scene_id"] \
        == "f1_sol"
    sr.clear_scene_selection_if(None)
    assert sr.load_scene_selection() is None
    assert not Path(os.environ["G1_SCENE_SELECTION"]).exists()


def test_resolution_order_env_wins(monkeypatch):
    sr.save_scene_selection("f1_sol")
    monkeypatch.setenv("G1_SCENE_XML", str(sr.DEFAULT_SCENE_XML))
    xml, source = sr.current_scene_xml()
    assert source == "env"
    assert xml == str(sr.DEFAULT_SCENE_XML)


def test_resolution_selection_then_default():
    assert sr.current_scene_xml() == (sr.DEFAULT_SCENE_XML, "default")
    sr.save_scene_selection("f1_sol")
    xml, source = sr.current_scene_xml()
    assert source == "selection"
    assert Path(xml).parent.name == "f1_sol"


def test_stale_selection_falls_back_to_default(tmp_path):
    Path(os.environ["G1_SCENE_SELECTION"]).write_text(
        json.dumps({"scene_id": "scene_supprimee"}))
    xml, source = sr.current_scene_xml()
    assert source == "default"


def test_id_for_xml_roundtrip():
    for entry in sr.available_scenes():
        assert sr.id_for_xml(entry["xml"]) == entry["id"]
    assert sr.id_for_xml("/chemin/hors/registre.xml") is None


def test_composed_scenes_rebuilt_deterministically(tmp_path):
    """f7 (V4) et n3 (V3) absents du disque au départ des lots : le
    registre doit les recomposer à l'identique plutôt que les cacher."""
    for scene_id in ("f7_irregulier", "n3_encombre"):
        entry = sr.scene_by_id(scene_id)
        assert entry is not None, f"{scene_id} doit être recomposée"
        assert Path(entry["xml"]).is_file()
        # recomposition déterministe : le XML régénéré est identique
        content = Path(entry["xml"]).read_text()
        if scene_id.startswith("f"):
            from g1_recon.v4_scenes import build_v4_scene as rebuild
        else:
            from g1_recon.v3_scenes import build_v3_scene as rebuild
        out_dir = tmp_path / scene_id
        rebuilt, _gt = rebuild(scene_id, out_dir=out_dir)
        assert Path(rebuilt).read_text() == content
