"""V4: backend réel — changement d'environnement entre DEUX scènes.

Test de bout en bout du chargement : le backend MuJoCo réel charge la
scène par défaut, puis recharge f1_sol et n1_socle via la même voie que
le service /g1_pipeline/switch_scene ; chaque scène chargée rend une
image complète (publish_frame) et les modèles diffèrent réellement.
"""
import os

os.environ["ROS_DOMAIN_ID"] = "88"
os.environ.setdefault("MUJOCO_GL", "egl")  # mujoco lit MUJOCO_GL à l'import

import mujoco  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("mujoco")

import rclpy  # noqa: E402
from rclpy.executors import ExternalShutdownException  # noqa: E402
from rclpy.signals import SignalHandlerOptions  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402

from g1_recon import scene_registry  # noqa: E402
from g1_recon.pipeline_backend import PipelineBackend  # noqa: E402


@pytest.fixture()
def backend():
    rclpy.try_shutdown()
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = PipelineBackend()
    yield node
    node.color_renderer.close()
    node.depth_renderer.close()
    try:
        node.destroy_node()
    except Exception:
        pass
    rclpy.try_shutdown()


@pytest.fixture(autouse=True)
def isolated_selection(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "G1_SCENE_SELECTION", str(tmp_path / "scene_selection.json"))
    monkeypatch.delenv("G1_SCENE_XML", raising=False)


def _switch(node):
    response = Trigger.Response()
    node.on_switch_scene(Trigger.Request(), response)
    return response


def test_backend_loads_two_different_environments(backend):
    # démarrage : scène par défaut (aucune sélection)
    assert backend.scene_source == "default"
    xml_default = backend.scene_xml
    model_default = backend.model

    # scène 1 : f1_sol (cible au sol)
    scene_registry.save_scene_selection("f1_sol")
    response = _switch(backend)
    assert response.success, response.message
    assert backend.scene_xml != xml_default
    assert backend.scene_xml.endswith("f1_sol/scene.xml")

    def geom_names(model):
        return {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i)
                for i in range(model.ngeom)}
    assert "v4_cible" in geom_names(backend.model)
    assert "v4_cible" not in geom_names(model_default)
    backend._publish_frame()  # la scène f1 rend réellement une image

    # scène 2 : n1_socle (cylindre sur socle + cube) — DEUXIÈME environnement
    scene_registry.save_scene_selection("n1_socle")
    response = _switch(backend)
    assert response.success, response.message
    assert backend.scene_xml.endswith("n1_socle/scene.xml")
    assert backend.scene_xml != xml_default
    backend._publish_frame()  # la scène n1 rend réellement une image

    # intrinsèques recalculées et caméra valide après chaque chargement
    assert backend.fx > 0 and backend.camera_id >= 0


def test_backend_refuses_switch_when_locked(monkeypatch, backend):
    monkeypatch.setenv("G1_SCENE_XML", str(scene_registry.DEFAULT_SCENE_XML))
    response = _switch(backend)
    assert not response.success
    assert "G1_SCENE_XML" in response.message


def test_backend_refuses_switch_while_frozen(backend):
    backend.walker_frozen = True
    scene_registry.save_scene_selection("f1_sol")
    response = _switch(backend)
    assert not response.success
    assert "figée" in response.message
    backend.walker_frozen = False


def test_backend_refuses_switch_while_moving(backend, monkeypatch):
    import time as _time
    backend.last_cmd_wall_time = _time.monotonic()  # commande toute récente
    scene_registry.save_scene_selection("f1_sol")
    response = _switch(backend)
    assert not response.success
    assert "mouvement" in response.message
    # après le timeout de commande, le changement redevient possible
    backend.last_cmd_wall_time -= (
        float(backend.backend_cfg["walker"]["command_timeout_s"]) + 1.0)
    response = _switch(backend)
    assert response.success, response.message


def test_backend_failure_keeps_current_scene(backend, monkeypatch):
    xml_before = backend.scene_xml
    scene_registry.save_scene_selection("f1_sol")
    # XML valide dans le registre mais rendu illisible au dernier moment :
    # le backend doit garder l'état courant et remonter l'erreur.
    real_load = backend._load_scene

    def broken_load(_scene_xml):
        raise RuntimeError("planture simulée")

    monkeypatch.setattr(backend, "_load_scene", broken_load)
    response = _switch(backend)
    monkeypatch.setattr(backend, "_load_scene", real_load)
    assert not response.success
    assert "planture simulée" in response.message
    assert backend.scene_xml == xml_before
    backend._publish_frame()  # la scène initiale rend toujours
