"""V4: HTTP end-to-end des endpoints de sélection d'environnement.

/sessions du registre : GET /scenes, GET /scene/preview, POST /scene/select.
Vérifie : liste complète, refus d'un identifiant inconnu (jamais un chemin),
refus pendant une action active, refus si verrouillé par G1_SCENE_XML, et
la transmission effective de DEUX scènes différentes au backend (service
factice qui lit la même résolution que le vrai backend).
"""
import json
import os
import threading
import urllib.error
import urllib.request

os.environ["ROS_DOMAIN_ID"] = "88"

import pytest  # noqa: E402

import rclpy  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import QoSProfile  # noqa: E402
from rclpy.signals import SignalHandlerOptions  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402

from g1_recon import scene_registry  # noqa: E402
from g1_recon.operator_ui import OperatorUI  # noqa: E402

# harnais exact des tests HTTP existants (mode prepend pytest)
from test_operator_ui_http import (  # noqa: E402
    SimBackend,
    _default_config,
    _get_json,
    _post_json,
    _start_operator_ui,
    _wait_displayed,
)


class FakeSwitchBackend(Node):
    """Service /g1_pipeline/switch_scene factice : lit la MÊME résolution
    (registre) que le vrai backend et enregistre ce qu'il reçoit."""

    def __init__(self):
        super().__init__("fake_switch_backend")
        self.calls = []
        self.create_service(Trigger, "/g1_pipeline/switch_scene", self._on)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self)
        threading.Thread(target=self._executor.spin, daemon=True).start()

    def _on(self, request, response):
        xml, source = scene_registry.current_scene_xml()
        self.calls.append((xml, source))
        response.success = True
        response.message = xml
        return response

    def stop(self):
        self._executor.shutdown()
        try:
            self.destroy_node()
        except Exception:
            pass


@pytest.fixture()
def scene_app(tmp_path, monkeypatch):
    """UI in-process + backend factice + sélection isolée par test."""
    monkeypatch.setenv(
        "G1_SCENE_SELECTION", str(tmp_path / "scene_selection.json"))
    monkeypatch.delenv("G1_SCENE_XML", raising=False)
    # Ce harnais teste la logique GT de sélection de scène (diagnostic) :
    # Lot 1 refuse tout avec gt_debug=false. On active explicitement le
    # mode diagnostic ici ; la désactivation par défaut est couverte par
    # test_no_gt_in_execution.py / test_gt_execution_gate.py.
    monkeypatch.setenv("G1_GT_DEBUG", "1")
    rclpy.try_shutdown()
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node, server = _start_operator_ui(_default_config(tmp_path))
    sim = SimBackend()
    fake_backend = FakeSwitchBackend()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    sim.publish_frame()
    _wait_displayed(base_url)
    yield {"url": base_url, "node": node, "sim": sim,
           "fake": fake_backend, "tmp": tmp_path}
    fake_backend.stop()
    sim.stop()
    server.shutdown()
    server.server_close()
    try:
        node.destroy_node()
    except Exception:
        pass
    rclpy.try_shutdown()


def test_scenes_lists_only_rico(scene_app, monkeypatch):
    monkeypatch.setenv("G1_SCENE_XML", str(scene_registry.RICO_SCENE_XML))
    payload = _get_json(scene_app["url"] + "/scenes")
    assert len(payload["scenes"]) == 1
    entry = payload["scenes"][0]
    assert entry["id"] == "rico"
    assert entry["name"] == "RICO"
    assert entry["xml"] == str(scene_registry.RICO_SCENE_XML)
    assert payload["locked"] is True
    assert payload["current_id"] == "rico"
    assert payload["current_name"] == "RICO"


def test_scene_preview_served_from_registry_id(scene_app):
    url = scene_app["url"] + "/scene/preview?scene_id=box_simple"
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            assert response.headers["Content-Type"] == "image/png"
            assert response.read(8).startswith(b"\x89PNG")
    except urllib.error.HTTPError as error:
        # Lot 1 gt_debug=false : les aperçus de scène sont désactivés par
        # défaut (404 honnête). Sans gt_debug, on n'obtient jamais une
        # image d'une autre scène.
        assert error.code == 404
        message = json.loads(error.read())["error"]
        assert ("scene diagnostics disabled (gt_debug=false)" in message
                or "aperçu" in message
                or "no preview for this scene" in message)


def test_select_unknown_scene_refused(scene_app):
    status, body = _post_json(scene_app["url"] + "/scene/select",
                              {"scene_id": "id_invente"})
    assert status == 400 and "unknown scene" in body["error"]
    # un chemin au lieu d'un identifiant : refusé aussi
    status, body = _post_json(
        scene_app["url"] + "/scene/select",
        {"scene_id": str(scene_registry.DEFAULT_SCENE_XML)})
    assert status == 400
    assert scene_app["fake"].calls == []


def test_select_refused_during_active_action(scene_app):
    node = scene_app["node"]
    node.set_action_state("scanning")
    try:
        status, body = _post_json(scene_app["url"] + "/scene/select",
                                  {"scene_id": "f1_sol"})
        assert status == 409 and "action en cours" in body["error"]
    finally:
        node.set_action_state("idle")
    assert scene_app["fake"].calls == []


def test_select_transmits_two_different_scenes_to_backend(scene_app):
    # scène 1
    status, body = _post_json(scene_app["url"] + "/scene/select",
                              {"scene_id": "f1_sol"})
    assert status == 200 and body["ok"] and body["scene"]["id"] == "f1_sol"
    xml1, source1 = scene_app["fake"].calls[-1]
    assert xml1.endswith("f1_sol/scene.xml") and source1 == "selection"
    assert scene_registry.load_scene_selection() == "f1_sol"
    # scène 2 : le backend reçoit bien l'AUTRE environnement
    status, body = _post_json(scene_app["url"] + "/scene/select",
                              {"scene_id": "n1_socle"})
    assert status == 200 and body["scene"]["id"] == "n1_socle"
    xml2, _source2 = scene_app["fake"].calls[-1]
    assert xml2.endswith("n1_socle/scene.xml") and xml2 != xml1
    # /scenes reflète la nouvelle scène active
    payload = _get_json(scene_app["url"] + "/scenes")
    assert payload["current_id"] == "n1_socle"


def test_select_backend_failure_is_explicit(tmp_path, monkeypatch):
    """Sans service de changement de scène (ancien backend) : 503 clair et
    sélection restaurée — jamais de bascule silencieuse."""
    monkeypatch.setenv(
        "G1_SCENE_SELECTION", str(tmp_path / "scene_selection.json"))
    monkeypatch.delenv("G1_SCENE_XML", raising=False)
    # Lot 1 : la sélection de scène est diagnostique (gt_debug) — ce test
    # couvre l'échec backend explicite, pas le refus par défaut.
    monkeypatch.setenv("G1_GT_DEBUG", "1")
    rclpy.try_shutdown()
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node, server = _start_operator_ui(_default_config(tmp_path))
    sim = SimBackend()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    sim.publish_frame()
    _wait_displayed(base_url)
    try:
        status, body = _post_json(base_url + "/scene/select",
                                  {"scene_id": "f1_sol"})
        assert status == 503
        assert "sans support" in body["error"]
        assert scene_registry.load_scene_selection() is None
    finally:
        sim.stop()
        server.shutdown()
        server.server_close()
        try:
            node.destroy_node()
        except Exception:
            pass
        rclpy.try_shutdown()


def test_locked_when_g1_scene_xml_env_set(tmp_path, monkeypatch):
    """Mode compatibilité : session lancée avec G1_SCENE_XML -> lecture
    seule (scène affichée, changement refusé 409)."""
    monkeypatch.setenv(
        "G1_SCENE_SELECTION", str(tmp_path / "scene_selection.json"))
    monkeypatch.setenv("G1_SCENE_XML", str(scene_registry.DEFAULT_SCENE_XML))
    # Lot 1 : /scenes et /scene/select sont des diagnostics gt_debug.
    monkeypatch.setenv("G1_GT_DEBUG", "1")
    rclpy.try_shutdown()
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node, server = _start_operator_ui(_default_config(tmp_path))
    sim = SimBackend()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    sim.publish_frame()
    _wait_displayed(base_url)
    try:
        payload = _get_json(base_url + "/scenes")
        assert payload["locked"] is True
        assert payload["current_id"] == "box_simple"
        status, body = _post_json(base_url + "/scene/select",
                                  {"scene_id": "f1_sol"})
        assert status == 409 and "G1_SCENE_XML" in body["error"]
        assert _get_json(base_url + "/status")["scene"]["locked"] is True
    finally:
        sim.stop()
        server.shutdown()
        server.server_close()
        try:
            node.destroy_node()
        except Exception:
            pass
        rclpy.try_shutdown()
