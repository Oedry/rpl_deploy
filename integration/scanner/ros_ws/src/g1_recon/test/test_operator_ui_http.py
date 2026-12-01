"""Tests bout en bout HTTP de operator_ui (UI-FIX2).

Un vrai contexte rclpy + un mini-backend simulé (CameraInfo, couleur,
profondeur plane, TF) et les requêtes EXACTES que la page envoie
(GET /status puis POST /zone avec stamp_ns). Attrape le mode de panne
"publisher's context is invalid" (UI orpheline dont le contexte rclpy a été
tué par un SIGTERM pendant que serve_forever tournait) que les tests
unitaires hors ROS ne pouvaient pas voir.

Scénarios :
- enchaîner 3 zones valides, une zone trop petite, puis une zone valide ;
- contexte invalidé en cours de session -> erreur française claire + UNE
  reconnexion propre qui rétablit le service (échoue avant le correctif) ;
- SIGTERM/SIGINT tuent vraiment le processus UI (plus d'orphelin sur 8090).
"""
import copy
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import yaml

# Domaine DDS isolé : les tests ne doivent pas parler à la session opérateur
# qui tourne éventuellement à côté (domaine 0).
os.environ["ROS_DOMAIN_ID"] = "88"

import rclpy  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import QoSProfile  # noqa: E402
from rclpy.signals import SignalHandlerOptions  # noqa: E402

from geometry_msgs.msg import (  # noqa: E402
    PolygonStamped, PointStamped, TransformStamped, Twist,
)
from rosgraph_msgs.msg import Clock  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402

from g1_recon import operator_ui as ui_module  # noqa: E402
from g1_recon.operator_ui import OperatorUI  # noqa: E402

FX = FY = 616.0
CX = CY = 320.0
WIDTH, HEIGHT = 640, 480
CAMERA_HEIGHT_M = 2.0
FRAME_STAMP_NS = 1_000_000_000_000  # 1000 s
# rect plein image -> ~1.75 x 1.30 m au sol ; petit rect -> ~0.20 m (refusé)
VALID_RECT = [50, 40, 590, 440]
SMALL_RECT = [290, 210, 350, 270]


def _depth_plane_image():
    """Nadir camera at CAMERA_HEIGHT_M over the z=0 ground plane."""
    return np.full((HEIGHT, WIDTH), CAMERA_HEIGHT_M, dtype=np.float32)


def _optical_tf_map_to_camera():
    """4x4 map->camera_color_optical_frame for a nadir camera (Z down).

    Optical X = map X, optical Y = map -Y, optical Z = map -Z: rotation by
    pi around X, translation (0, 0, CAMERA_HEIGHT_M).
    """
    m = np.eye(4)
    m[1, 1] = -1.0
    m[2, 2] = -1.0
    m[2, 3] = CAMERA_HEIGHT_M
    return m


class SimBackend:
    """Minimal backend: one buffered frame + zone probe, like the real one."""

    def __init__(self):
        self.node = Node("sim_backend_uifix2")
        self.polygons = []
        self.pois = []
        self.poly_event = threading.Event()
        qos = QoSProfile(depth=10)
        self.pub_color = self.node.create_publisher(
            Image, "/camera/color/image_raw", qos)
        self.pub_depth = self.node.create_publisher(
            Image, "/camera/depth/image_rect_raw", qos)
        self.pub_tf = self.node.create_publisher(TFMessage, "/tf", qos)
        self.pub_info = self.node.create_publisher(
            CameraInfo, "/camera/color/camera_info", qos)
        self.sub_polygon = self.node.create_subscription(
            PolygonStamped, "/zone_selection", self._on_polygon, qos)
        self.sub_poi = self.node.create_subscription(
            PointStamped, "/zone_point_of_interest", self._on_poi, qos)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()

    def _on_polygon(self, message):
        self.polygons.append(message)
        self.poly_event.set()

    def _on_poi(self, message):
        self.pois.append(message)

    def publish_frame(self):
        stamp_ns = FRAME_STAMP_NS
        sec, nanosec = stamp_ns // 10**9, stamp_ns % 10**9

        color = Image()
        color.header.stamp.sec = sec
        color.header.stamp.nanosec = nanosec
        color.header.frame_id = "camera_color_optical_frame"
        color.height, color.width = HEIGHT, WIDTH
        color.encoding = "rgb8"
        color.is_bigendian = 0
        color.step = WIDTH * 3
        color.data = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8).tobytes()

        depth = Image()
        depth.header.stamp.sec = sec
        depth.header.stamp.nanosec = nanosec
        depth.header.frame_id = "camera_color_optical_frame"
        depth.height, depth.width = HEIGHT, WIDTH
        depth.encoding = "32FC1"
        depth.is_bigendian = 0
        depth.step = WIDTH * 4
        depth.data = _depth_plane_image().tobytes()

        matrix = _optical_tf_map_to_camera()
        # Rotation pi around X: quaternion (1, 0, 0, 0).
        tf = TFMessage()
        transform = TransformStamped()
        transform.header.stamp.sec = sec
        transform.header.stamp.nanosec = nanosec
        transform.header.frame_id = "map"
        transform.child_frame_id = "camera_color_optical_frame"
        transform.transform.rotation.x = 1.0
        transform.transform.rotation.w = 0.0  # default is identity (w=1)
        transform.transform.translation.x = float(matrix[0, 3])
        transform.transform.translation.y = float(matrix[1, 3])
        transform.transform.translation.z = float(matrix[2, 3])
        tf.transforms.append(transform)

        info = CameraInfo()
        info.header.stamp.sec = sec
        info.header.stamp.nanosec = nanosec
        info.header.frame_id = "camera_color_optical_frame"
        info.height, info.width = HEIGHT, WIDTH
        info.k = [FX, 0.0, CX, 0.0, FY, CY, 0.0, 0.0, 1.0]

        self.pub_tf.publish(tf)
        self.pub_depth.publish(depth)
        self.pub_color.publish(color)
        self.pub_info.publish(info)

    def stop(self):
        self.executor.shutdown()
        try:
            self.node.destroy_node()
        except Exception:
            pass


class SimWalker:
    """Mini-walker: integrates /cmd_vel and publishes /tf (pelvis) + /clock."""

    def __init__(self, speed_scale=1.0):
        # scale 1: 20 Hz de commandes x dt 0.1 s = 2x temps réel ; assez fin
        # pour converger dans la tolérance 0,1 m du suiveur.
        self.node = Node("sim_walker_uifix2")
        self.x, self.y, self.yaw = 0.0, 0.0, 0.0
        self.speed_scale = speed_scale
        self.node.create_subscription(
            Twist, "/cmd_vel", self._on_cmd, QoSProfile(depth=5))
        self.pub_tf = self.node.create_publisher(TFMessage, "/tf", 10)
        self.pub_clock = self.node.create_publisher(Clock, "/clock", 10)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        threading.Thread(target=self.executor.spin, daemon=True).start()
        self._start = time.monotonic()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _on_cmd(self, command):
        dt = 0.1 * self.speed_scale
        self.yaw += command.angular.z * dt
        self.x += command.linear.x * math.cos(self.yaw) * dt
        self.y += command.linear.x * math.sin(self.yaw) * dt

    def _loop(self):
        while not self.stop.is_set():
            elapsed = time.monotonic() - self._start
            clock = Clock()
            clock.clock.sec = int(elapsed)
            clock.clock.nanosec = int((elapsed % 1.0) * 1e9)
            self.pub_clock.publish(clock)
            tf = TFMessage()
            transform = TransformStamped()
            transform.header.frame_id = "map"
            transform.child_frame_id = "pelvis"
            transform.transform.translation.x = self.x
            transform.transform.translation.y = self.y
            half_yaw = self.yaw / 2.0
            transform.transform.rotation.z = math.sin(half_yaw)
            transform.transform.rotation.w = math.cos(half_yaw)
            tf.transforms.append(transform)
            self.pub_tf.publish(tf)
            self.stop.wait(0.1)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2.0)
        self.executor.shutdown()
        try:
            self.node.destroy_node()
        except Exception:
            pass


def _get_json(url):
    with urllib.request.urlopen(url, timeout=10) as response:
        return json.loads(response.read())


def _post_json(url, payload):
    data = json.dumps(payload).encode()
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def _post_zone_like_page(base_url, rect, poi=(320.0, 240.0)):
    """Exactly what zoneEnd() sends: /status first, then POST /zone."""
    status = _get_json(base_url + "/status")
    assert status["displayed_stamp_ns"] == FRAME_STAMP_NS
    return _post_json(base_url + "/zone", {
        "rect": list(rect),
        "poi": [poi[0], poi[1]],
        "stamp_ns": status["displayed_stamp_ns"],
    })


_LAST_NODE = None  # accès au noeud pour les tests qui patchent le planificateur
_LAST_SERVER = None


def _start_operator_ui(config_path):
    """In-process UI: node + HTTP server + executor, like main() does."""
    global _LAST_NODE, _LAST_SERVER
    node = OperatorUI(config_path=config_path)
    _LAST_NODE = node
    from http.server import ThreadingHTTPServer
    server = ThreadingHTTPServer(
        (node.cfg["host"], 0), node.make_handler())
    _LAST_SERVER = server
    server.daemon_threads = True
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    return node, server


def _default_config(tmp_path):
    repo_config = Path(__file__).resolve().parents[4] / "config/operator_ui.yaml"
    if not repo_config.is_file():
        repo_config = Path("/workspace/config/operator_ui.yaml")
    cfg = yaml.safe_load(repo_config.read_text())
    cfg["operator_ui"]["port"] = 0  # unused here (ephemeral port per server)
    path = tmp_path / "operator_ui_test.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return str(path)


def _wait_displayed(base_url, timeout=20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _get_json(base_url + "/status")["displayed_stamp_ns"] \
                == FRAME_STAMP_NS:
            return
        time.sleep(0.1)
    raise AssertionError("frame never displayed again after (re)start")


def _wait_perception_ready(base_url, timeout=10.0):
    """Lot 1 fail-closed : /zone/validate et /selection/propose refusent
    tant que la première ingestion RGB-D n'est pas terminée. L'ingestion
    est asynchrone (thread exécuteur) : attendre frames_ingested > 0
    évite une course de harness (constaté nuit test 2026-12-01)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            perception = _get_json(base_url + "/environment/map").get(
                "perception") or {}
            if perception.get("frames_ingested", 0) > 0:
                return
        except Exception:
            pass
        time.sleep(0.1)
    raise AssertionError("perception never ingested a frame")


@pytest.fixture()
def ui_app(tmp_path, monkeypatch):
    rclpy.try_shutdown()
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    # Scène de test sans obstacle connu : obstacle_provider neutralisé pour
    # tous les tests (le provider réel lit la GT de la scène, cf. zone_follow).
    from g1_recon import zone_follow as zf_module
    monkeypatch.setattr(zf_module, "obstacle_provider", lambda: [])
    node, server = _start_operator_ui(_default_config(tmp_path))
    sim = SimBackend()
    walker = SimWalker()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    sim.publish_frame()
    _wait_displayed(base_url)
    _wait_perception_ready(base_url)
    yield base_url, sim, walker
    walker.close()
    server.shutdown()
    server.server_close()
    sim.stop()
    try:
        node.destroy_node()
    except Exception:
        pass
    rclpy.try_shutdown()


def test_zone_chain_small_refusal_then_valid(ui_app, monkeypatch):
    """3 zones valides d'affilee, une trop petite, puis une valide (É4a)."""
    base_url, sim, _walker = ui_app
    monkeypatch.setenv("G1_ZONE_STRATEGY", "reference")  # sémantique P0
    monkeypatch.setenv("G1_ZONE_FOLLOW", "0")
    for _ in range(3):
        code, body = _post_zone_like_page(base_url, VALID_RECT)
        assert code == 200, body
        assert body["ok"] is True
        assert min(body["size_xy_m"]) >= 1.0
    code, body = _post_json(base_url + "/zone", {
        "rect": SMALL_RECT, "poi": [320, 240],
        "stamp_ns": FRAME_STAMP_NS})
    assert code == 400
    assert "too narrow on the ground" in body["error"]
    assert "draw a larger rectangle" in body["error"]
    code, body = _post_zone_like_page(base_url, VALID_RECT)
    assert code == 200, body
    assert body["ok"] is True


def test_status_is_json_and_listens_only_on_loopback(ui_app):
    base_url, _sim, _walker = ui_app
    assert _LAST_SERVER.server_address[0] == "127.0.0.1"
    with urllib.request.urlopen(base_url + "/status", timeout=5) as response:
        assert response.status == 200
        assert response.headers.get_content_type() == "application/json"
        status = json.loads(response.read())
    assert status["displayed_stamp_ns"] == FRAME_STAMP_NS
    assert status["camera"]["live"] is True
    assert status["camera"]["stamp_ns"] == status["displayed_stamp_ns"]
    assert status["last_scan_result"] is None


def test_status_exposes_object_scan_outcome(ui_app):
    base_url, _sim, _walker = ui_app
    message = (
        "autonomous mission blocked: stair guardian not confirmed")
    _LAST_NODE.set_scan_outcome("abandonné", False, message)

    status = _get_json(base_url + "/status")
    assert status["last_scan_result"] == {
        "state": "abandonné",
        "success": False,
        "message": message,
    }


def test_camera_click_http_proposes_small_zone_around_measured_point(
        ui_app, monkeypatch):
    from g1_recon import operator_selection

    base_url, _sim, _walker = ui_app
    monkeypatch.setattr(
        operator_selection, "reject_bare_floor_click", lambda _point: None)
    status = _get_json(base_url + "/status")
    code, click = _post_json(base_url + "/click", {
        "x": 400, "y": 240,
        "stamp_ns": status["displayed_stamp_ns"],
        "dry_run": True,
    })
    assert code == 200 and click["dry_run"]
    code, proposal = _post_json(base_url + "/selection/propose", {
        "point_map": click["point_map"][:2],
    })
    assert code == 200 and proposal["proposed"]
    assert proposal["proposal_center_xy"] == pytest.approx(
        click["point_map"][:2], abs=1e-3)
    assert proposal["size_xy_m"] == pytest.approx([1.5, 1.5], abs=1e-3)
    assert proposal["polygon_map"]


def test_camera_tf_history_does_not_evict_image_frames(ui_app):
    base_url, _sim, _walker = ui_app
    for offset in range(40):
        transform = TransformStamped()
        stamp = FRAME_STAMP_NS + (offset + 1) * 10_000_000
        transform.header.stamp.sec = stamp // 10**9
        transform.header.stamp.nanosec = stamp % 10**9
        transform.header.frame_id = "map"
        transform.child_frame_id = "camera_color_optical_frame"
        transform.transform.rotation.w = 1.0
        _LAST_NODE.on_tf(TFMessage(transforms=[transform]))

    next_color = copy.deepcopy(_LAST_NODE._frames[FRAME_STAMP_NS]["color"])
    next_color.header.stamp.nanosec += 500_000_000
    _LAST_NODE.on_color(next_color)

    status = _get_json(base_url + "/status")
    assert status["displayed_stamp_ns"] == FRAME_STAMP_NS
    assert status["camera"]["live"] is True
    assert _LAST_NODE.latest_displayed()[0] == FRAME_STAMP_NS
    _LAST_NODE._touch_displayed(FRAME_STAMP_NS - 1)
    assert _LAST_NODE.camera_status()["stamp_ns"] == FRAME_STAMP_NS


def test_precision_scales_only_manual_http_commands(ui_app):
    base_url, _sim, _walker = ui_app
    probe = Node("operator_drive_precision_probe")
    received = []
    probe.create_subscription(
        Twist, "/cmd_vel_manual",
        lambda msg: received.append((msg.linear.x, msg.angular.z)), 10)
    executor = SingleThreadedExecutor()
    executor.add_node(probe)

    def publish_and_receive(vx, wz):
        index = len(received)
        code, body = _post_json(
            base_url + "/drive", {"vx": vx, "wz": wz})
        assert code == 200 and body.get("ok") is True
        deadline = time.monotonic() + 3.0
        while len(received) <= index and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.1)
        assert len(received) > index, "no /cmd_vel_manual message received"
        return received[index]

    try:
        deadline = time.monotonic() + 3.0
        while probe.count_publishers("/cmd_vel_manual") == 0 \
                and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.1)
        assert probe.count_publishers("/cmd_vel_manual") > 0

        assert _post_json(base_url + "/precision", {"enabled": False})[0] == 200
        normal = publish_and_receive(0.3, 0.2)
        assert math.isclose(normal[0], 0.3, abs_tol=1e-9)
        assert math.isclose(normal[1], 0.2, abs_tol=1e-9)

        code, precision = _post_json(
            base_url + "/precision", {"enabled": True})
        assert code == 200 and precision["precision"] is True
        assert math.isclose(precision["scale"], 0.3, abs_tol=1e-9)
        scaled = publish_and_receive(0.3, 0.2)
        assert math.isclose(scaled[0], 0.09, abs_tol=1e-9)
        assert math.isclose(scaled[1], 0.06, abs_tol=1e-9)

        assert _post_json(base_url + "/precision", {"enabled": False})[0] == 200
        normal_again = publish_and_receive(0.3, 0.2)
        assert math.isclose(normal_again[0], 0.3, abs_tol=1e-9)
        assert math.isclose(normal_again[1], 0.2, abs_tol=1e-9)
    finally:
        try:
            _post_json(base_url + "/precision", {"enabled": False})
        finally:
            executor.shutdown()
            probe.destroy_node()


def test_polygon_really_published_and_poi(ui_app, monkeypatch):
    """La zone acceptée sort bien sur /zone_selection + /zone_point_of_interest."""
    base_url, sim, _walker = ui_app
    monkeypatch.setenv("G1_ZONE_STRATEGY", "reference")  # sémantique P0
    monkeypatch.setenv("G1_ZONE_FOLLOW", "0")
    code, body = _post_zone_like_page(base_url, VALID_RECT)
    assert code == 200 and body["ok"] is True
    assert sim.poly_event.wait(timeout=10.0)
    polygon = sim.polygons[-1]
    assert polygon.header.frame_id == "map"
    assert len(polygon.polygon.points) == 4
    xs = [p.x for p in polygon.polygon.points]
    ys = [p.y for p in polygon.polygon.points]
    # size_xy_m = (plus petit côté, plus grand côté) du rectangle orienté.
    extents = sorted([max(xs) - min(xs), max(ys) - min(ys)])
    assert extents == pytest.approx(sorted(body["size_xy_m"]), abs=0.05)
    assert sim.pois, "POI non publié"


def test_context_invalidated_clear_error_then_recovery(ui_app, monkeypatch):
    """É4b/É4c : échoue avant le correctif (RCLError brut, jamais récupéré)."""
    base_url, sim, _walker = ui_app
    monkeypatch.setenv("G1_ZONE_STRATEGY", "reference")  # sémantique P0
    monkeypatch.setenv("G1_ZONE_FOLLOW", "0")
    code, body = _post_zone_like_page(base_url, VALID_RECT)
    assert code == 200 and body["ok"] is True

    # Même effet que le SIGTERM subi par l'UI orpheline : contexte mort,
    # mini-backend mort avec lui (tout le monde partage le contexte défaut).
    rclpy.shutdown()
    sim.stop()

    # 1er POST après la mort du contexte : reconnexion transparente (une),
    # l'ancien tampon d'images est perdu -> erreur de sélection propre,
    # JAMAIS le RCLError brut.
    code, body = _post_zone_like_page(base_url, VALID_RECT)
    dumped = json.dumps(body, ensure_ascii=False)
    assert "RCLError" not in dumped
    assert "context is invalid" not in dumped

    # Le service est rétabli : nouveau mini-backend sur le contexte frais,
    # nouvelle image affichée, la zone est acceptée et publiée pour de bon.
    sim = SimBackend()
    sim.publish_frame()
    _wait_displayed(base_url)
    code, body = _post_zone_like_page(base_url, VALID_RECT)
    assert code == 200, body
    assert body["ok"] is True
    deadline = time.monotonic() + 10.0
    while len(sim.polygons) < 1 and time.monotonic() < deadline:
        time.sleep(0.1)
    assert sim.polygons, "zone non publiée après reconnexion"

    # Reconnexion impossible : 503 clair et actionnable, jamais le RCLError
    # cru ; le service se rétablit dès que la reconnexion redevient possible.
    rclpy.shutdown()
    sim.stop()

    def _broken_reconnect(_node):
        raise RuntimeError("reconnexion refusée par le test")

    monkeypatch.setattr(ui_module, "reconnect_ui", _broken_reconnect)
    code, body = _post_zone_like_page(base_url, VALID_RECT)
    assert code == 503
    assert body["error"].startswith(
        "ROS connection lost, restart the operator session")
    assert "context is invalid" not in body["error"]
    monkeypatch.undo()
    # undo() annule AUSSI le patch obstacle_provider du fixture : on le
    # ré-applique pour la suite (zones de test sans obstacle connu).
    from g1_recon import zone_follow as zf_module
    monkeypatch.setattr(zf_module, "obstacle_provider", lambda: [])
    # Reconnexion désormais possible : selon l'état exact du contexte, la
    # requête réussit directement ou renvoie le 503 clair PUIS se reconnecte
    # (un seul essai). Dans les deux cas, jamais de RCLError brut.
    code, body = _post_zone_like_page(base_url, VALID_RECT)
    dumped = json.dumps(body, ensure_ascii=False)
    assert "RCLError" not in dumped and "context is invalid" not in dumped
    if code == 503:
        assert body["error"].startswith(
            "ROS connection lost, restart the operator session")
    # Le service est rétabli : la zone suivante est acceptée et publiée.
    # (recreated: the reconnection rebuilds the shared in-process context)
    sim = SimBackend()
    sim.publish_frame()
    _wait_displayed(base_url)
    code, body = _post_zone_like_page(base_url, VALID_RECT)
    assert code == 200 and body.get("ok") is True, body


def _ui_config_for_port(tmp_path, port):
    repo_config = Path(__file__).resolve().parents[4] / "config/operator_ui.yaml"
    if not repo_config.is_file():
        repo_config = Path("/workspace/config/operator_ui.yaml")
    cfg = yaml.safe_load(repo_config.read_text())
    cfg["operator_ui"]["port"] = port
    path = tmp_path / f"operator_ui_{port}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return str(path)


def _spawn_ui(config_path):
    """Real entry point as a subprocess, isolated DDS domain."""
    env = dict(os.environ)
    env["ROS_DOMAIN_ID"] = "88"
    # Lot 1: G1_OPERATOR_UI_PORT overrides the config port. La session
    # hôte exporte 8090 pour l'UI réelle ; un tel héritage forcerait les
    # UI de test à binder le port de l'UI live (EADDRINUSE mesuré). Les
    # tests passent explicitement le port par leur config.
    env.pop("G1_OPERATOR_UI_PORT", None)
    # EXPORT-FIX P0: no real offline reconstruction from the E2E harness
    # (the object-scan tests only record bags).
    env["G1_UI_OBJECT_RECON"] = "0"
    return subprocess.Popen(
        [sys.executable, "-c",
         "import sys; from g1_recon.operator_ui import main; main()",
         config_path],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_signal_really_terminates_ui(tmp_path, sig):
    """É4b : l'orphelin au contexte mort ne doit plus être possible.

    Avant le correctif, SIGTERM/SIGINT fermaient le contexte rclpy sans
    tuer le processus : l'UI survivait en gardant le port 8090 et chaque
    publication échouait avec "publisher's context is invalid".
    """
    port = 8191 + (0 if sig == signal.SIGTERM else 1)
    proc = _spawn_ui(_ui_config_for_port(tmp_path, port))
    try:
        deadline = time.monotonic() + 40.0
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                pytest.fail(
                    f"operator_ui mort au démarrage (code {proc.returncode}): "
                    + proc.stdout.read().decode(errors="replace")[-2000:])
            import socket
            with socket.socket() as sock:
                sock.settimeout(0.3)
                if sock.connect_ex(("127.0.0.1", port)) == 0:
                    ready = True
                    break
            time.sleep(0.2)
        assert ready, "operator_ui jamais à l'écoute"
        proc.send_signal(sig)
        assert proc.wait(timeout=5.0) is not None, (
            "processus UI encore vivant après le signal : orphelin au "
            "contexte mort (bug UI-FIX2)")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)


def test_zone_follow_end_to_end(ui_app, monkeypatch):
    """T2 : POST /zone valide -> marche, pose qui change, retour au départ.

    Le walker simulé intègre /cmd_vel et publie /tf (pelvis) + /clock — le
    contrat existant. La reconstruction (décision 3) est désactivée ici
    (G1_ZONE_FOLLOW_RECON=0) : elle n'est validée qu'après T3 (moniteur).
    """
    base_url, sim, walker = ui_app
    monkeypatch.setenv("G1_ZONE_STRATEGY", "reference")  # sémantique P0
    monkeypatch.setenv("G1_ZONE_FOLLOW_RECON", "0")

    code, body = _post_zone_like_page(base_url, VALID_RECT)
    assert code == 200, body
    assert body["ok"] is True
    assert body["follow"]["lanes"] >= 1

    # Une deuxième zone pendant le parcours est refusée clairement.
    code, body2 = _post_zone_like_page(base_url, VALID_RECT)
    assert code == 400
    assert "already in progress" in body2["error"]

    # La pose change (le robot marche) puis revient au dernier waypoint.
    start_pose = (walker.x, walker.y)
    seen_states = set()
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        zone = _get_json(base_url + "/status")["zone"]
        seen_states.add(zone["state"])
        if zone["state"] in ("terminé", "échec"):
            break
        time.sleep(0.5)
    assert zone["state"] == "terminé", (zone, seen_states)
    assert "marche" in seen_states, seen_states
    final_gap = math.hypot(walker.x - start_pose[0], walker.y - start_pose[1])
    assert final_gap < 0.5, final_gap


def test_zone_stop_is_durable(ui_app, monkeypatch):
    """V4.8 : Arrêt = annulation DURABLE du suivi de zone.

    Avant correctif, /stop publiait un simple Twist nul : le ZoneRunner
    reprenait le parcours 0,25 s plus tard (override manuel) et l'état
    finissait « terminé » alors que l'opérateur avait demandé l'arrêt.
    Contrats : /stop publie /estop=True -> le suivi passe en « échec »
    (parcours interrompu) et le robot ne bouge plus ; un Arrêt tout récent
    (< 2 s) n'est jamais annulé par le ré-armement du lancement suivant.
    """
    base_url, sim, walker = ui_app
    walker.speed_scale = 0.1  # 0,2 m/s : le parcours dure assez longtemps
    monkeypatch.setenv("G1_ZONE_STRATEGY", "reference")  # sémantique P0
    monkeypatch.setenv("G1_ZONE_FOLLOW_RECON", "0")

    code, body = _post_zone_like_page(base_url, VALID_RECT)
    assert code == 200, body
    assert body["ok"] is True

    # Le robot marche réellement.
    state = None
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        state = _get_json(base_url + "/status")["zone"]["state"]
        if state == "marche":
            break
        time.sleep(0.2)
    assert state == "marche", state
    p1 = (walker.x, walker.y)
    moved = False
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        if (walker.x, walker.y) != p1:
            moved = True
            break
        time.sleep(0.2)
    assert moved, "le robot ne bouge pas avant l'Arrêt"

    # Arrêt opérateur (/stop répond en texte brut).
    with urllib.request.urlopen(base_url + "/stop", data=b"") as response:
        assert response.status == 200

    # L'état atteint un état terminal « échec — parcours interrompu »,
    # jamais « terminé » (le stop peut arriver pendant l'anneau/retour).
    zone = None
    deadline = time.monotonic() + 40.0
    while time.monotonic() < deadline:
        zone = _get_json(base_url + "/status")["zone"]
        if zone["state"] in ("terminé", "échec"):
            break
        time.sleep(0.3)
    assert zone is not None and zone["state"] == "échec", zone
    assert "interrupted" in zone["detail"], zone

    # Le robot ne bouge plus (2 s figées, tolérance 1 cm).
    x, y = walker.x, walker.y
    time.sleep(2.0)
    assert math.hypot(walker.x - x, walker.y - y) < 0.01


def test_zone_follow_clip_refusal():
    """T2 (a) : clip impossible -> refus clair, aucune exception ROS."""
    from g1_recon.zone_follow import plan_zone_follow
    # Un obstacle de dégagement 0,77 m au centre avale la zone de test.
    with pytest.raises(ValueError, match="parcours impossible"):
        plan_zone_follow(
            [[-0.8, -0.6], [0.8, -0.6], [0.8, 0.6], [-0.8, 0.6]],
            far_plane_m=2.0,
            obstacles=[(0.0, 0.0, 0.30)])


def _wait_http_ready(proc, port, timeout_s=40.0):
    import socket
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            pytest.fail(
                f"operator_ui mort au démarrage (code {proc.returncode}): "
                + proc.stdout.read().decode(errors="replace")[-2000:])
        import socket as _socket
        with _socket.socket() as sock:
            sock.settimeout(0.3)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.2)
    pytest.fail("operator_ui pas prêt")


def test_mesh_delivery_http_end_to_end(tmp_path):
    """EXPORT-FIX P0 : /mesh/latest.ply sert le résultat de la DERNIÈRE
    reconstruction terminée avec succès, jamais un ancien box_model.ply,
    et rapporte explicitement un échec au lieu de servir l'ancien maillage.
    """
    import hashlib
    import urllib.error
    import urllib.request

    from g1_recon.recon_result import write_result

    base_dir = tmp_path / "recon"
    base_dir.mkdir()
    previous_base = os.environ.get("G1_RECONSTRUCTIONS_BASE")
    os.environ["G1_RECONSTRUCTIONS_BASE"] = str(base_dir)
    port = 8197
    proc = _spawn_ui(_ui_config_for_port(tmp_path, port))
    base_url = f"http://127.0.0.1:{port}"
    try:
        _wait_http_ready(proc, port)

        # 1) aucun manifeste -> 404 JSON explicite (pas d'ancien mesh)
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(base_url + "/mesh/latest.ply",
                                   timeout=10)
        assert excinfo.value.code == 404
        payload = json.loads(excinfo.value.read())
        assert "no reconstruction" in payload["error"]

        # 2) un run objet terminé -> servi, avec en-tête de cohérence
        run = base_dir / "20261126_185622_tf"
        run.mkdir()
        ply = run / "box_model.ply"
        ply.write_bytes(b"old-object-mesh")
        write_result(run, "object", primary_path=ply)
        with urllib.request.urlopen(base_url + "/mesh/latest.ply",
                                    timeout=10) as response:
            assert response.status == 200
            assert response.read() == b"old-object-mesh"
            assert response.headers["X-Reconstruction-Type"] == "object"
            assert response.headers["X-Sha256"] == \
                hashlib.sha256(b"old-object-mesh").hexdigest()

        # 3) reconstruction zone en échec -> 409 explicite, pas l'ancien mesh
        fail = base_dir / "failed_zone_20261126_220000"
        fail.mkdir()
        write_result(fail, "zone", success=False,
                     error="zone_reconstruct exit 1")
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(base_url + "/mesh/latest.ply",
                                   timeout=10)
        assert excinfo.value.code == 409
        payload = json.loads(excinfo.value.read())
        assert "FAILED" in payload["error"]
        assert payload["last_reconstruction"]["type"] == "zone"

        # 4) zone réussie -> c'est zone_context.ply qui est servi
        zone_run = base_dir / "zone_20261126_230000"
        zone_run.mkdir()
        context = zone_run / "zone_context.ply"
        context.write_bytes(b"zone-context-mesh")
        write_result(zone_run, "zone", primary_path=context,
                     source="ui_session")
        with urllib.request.urlopen(base_url + "/mesh/latest.ply",
                                    timeout=10) as response:
            assert response.status == 200
            assert response.read() == b"zone-context-mesh"
            assert response.headers["X-Reconstruction-Type"] == "zone"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        if previous_base is None:
            os.environ.pop("G1_RECONSTRUCTIONS_BASE", None)
        else:
            os.environ["G1_RECONSTRUCTIONS_BASE"] = previous_base


def test_artifact_and_zip_http_end_to_end(tmp_path):
    """G1V2 : /mesh/artifact?role=... et /mesh/package.zip servent UNIQUEMENT
    les artefacts vérifiés (sha256) de la dernière reconstruction réussie."""
    import hashlib
    import io
    import urllib.error
    import urllib.request
    import zipfile

    from g1_recon.recon_result import write_result

    base_dir = tmp_path / "recon"
    base_dir.mkdir()
    previous_base = os.environ.get("G1_RECONSTRUCTIONS_BASE")
    os.environ["G1_RECONSTRUCTIONS_BASE"] = str(base_dir)
    port = 8199
    proc = _spawn_ui(_ui_config_for_port(tmp_path, port))
    base_url = f"http://127.0.0.1:{port}"
    try:
        _wait_http_ready(proc, port)

        run = base_dir / "20261127_180000_tf"
        run.mkdir()
        ply = run / "box_model.ply"
        ply.write_bytes(b"object-mesh")
        color_dir = run / "color"
        color_dir.mkdir()
        colored = color_dir / "mesh_vertex_color.ply"
        colored.write_bytes(b"colored-mesh")
        write_result(run, "object", primary_path=ply, artifacts={
            "vertex_color": "color/mesh_vertex_color.ply"})

        # role manquant -> 400
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(base_url + "/mesh/artifact", timeout=10)
        assert excinfo.value.code == 400

        # artefact présent -> 200 + bon contenu + cohérence run
        with urllib.request.urlopen(
                base_url + "/mesh/artifact?role=vertex_color",
                timeout=10) as response:
            assert response.status == 200
            assert response.read() == b"colored-mesh"
            assert response.headers["X-Reconstruction-Id"] == run.name

        # rôle inconnu -> 404 explicite, jamais un autre fichier
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(
                base_url + "/mesh/artifact?role=texture_obj", timeout=10)
        assert excinfo.value.code == 404
        assert "texture_obj" in json.loads(excinfo.value.read())["error"]

        # artefact altéré (sha256 mismatch) -> 404, jamais servi
        colored.write_bytes(b"tampered")
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(
                base_url + "/mesh/artifact?role=vertex_color", timeout=10)
        assert excinfo.value.code == 404
        colored.write_bytes(b"colored-mesh")

        # package.zip : primaire + artefacts vérifiés + manifeste
        with urllib.request.urlopen(base_url + "/mesh/package.zip",
                                    timeout=10) as response:
            assert response.status == 200
            bundle = zipfile.ZipFile(io.BytesIO(response.read()))
        names = bundle.namelist()
        assert any(n.endswith("box_model.ply") for n in names)
        assert any(n.endswith("mesh_vertex_color.ply") for n in names)
        assert any(n.endswith("reconstruction_result.json") for n in names)

        # échec le plus récent -> 409 sur artefact ET zip, rien de servi
        fail = base_dir / "failed_zone_20261127_190000"
        fail.mkdir()
        write_result(fail, "zone", success=False, error="zone_reconstruct x")
        for url in ("/mesh/artifact?role=vertex_color", "/mesh/package.zip"):
            with pytest.raises(urllib.error.HTTPError) as excinfo:
                urllib.request.urlopen(base_url + url, timeout=10)
            assert excinfo.value.code == 409
            payload = json.loads(excinfo.value.read())
            assert "FAILED" in payload["error"]
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        if previous_base is None:
            os.environ.pop("G1_RECONSTRUCTIONS_BASE", None)
        else:
            os.environ["G1_RECONSTRUCTIONS_BASE"] = previous_base


def test_preview_rect_poi_checks_derived_poi_ring(ui_app, monkeypatch):
    """Lot 2 V4.7 : divergence preview/lancement sur la voie rect + POI
    pixel. Le POI dérivé (response['poi_map']) n'était vérifié (anneau +
    retour) qu'au LANCEMENT — la prévisualisation restait verte alors que
    le lancement refusait (« ne peut pas être détournée en sécurité »).
    La preview doit utiliser le même POI effectif que le lancement."""
    base_url, sim, _walker = ui_app
    monkeypatch.setenv("G1_ZONE_FOLLOW", "0")
    node = None
    code, body = _post_json(base_url + "/zone/validate", {
        "rect": list(VALID_RECT), "poi": [320, 240],
        "stamp_ns": FRAME_STAMP_NS})
    assert code == 200 and body.get("ok"), body
    poi_map = body.get("poi_map")
    assert poi_map, "le POI pixel doit être dérivé en map pour ce test"
    # obstacle placé pour qu'un waypoint d'anneau (r = 0,8 m autour du
    # POI) soit DANS le cercle de dégagement 0,77 m : anneau irréparable
    obstacle = (poi_map[0] + 1.2, poi_map[1], 0.2)
    # retrouver le noeud : via la dernière app ui créée
    import test_operator_ui_http as this
    node = this._LAST_NODE
    assert node is not None
    node._planning_obstacles = lambda: ([obstacle],
                                        "ground_truth_fallback")
    code2, body2 = _post_json(base_url + "/zone/validate", {
        "rect": list(VALID_RECT), "poi": [320, 240],
        "stamp_ns": FRAME_STAMP_NS})
    assert code2 == 200, body2
    # Lot 3 V4.7 : la preview ne montre plus un succès mensonger — un
    # parcours refusé au lancement est refusé dès la prévisualisation.
    # V4.8 (strategy="adaptive" par défaut) : le générateur adaptatif peut
    # AUSSI proposer honnêtement un scan adapté (anneau POI retiré quand
    # ses liaisons ne sont pas vérifiables, partie parcourable seulement).
    # Le contrat reste : ce que la preview montre est ce qui s'exécute.
    if body2.get("ok") is False:
        assert body2.get("code") in ("unsafe_route", "no_navigable_area"), \
            body2
        assert body2.get("message"), body2
    else:
        # scan adapté : l'anneau POI impossible est explicitement signalé
        assert body2.get("ring_dropped") or body2.get("partial"), body2
        assert body2.get("plan_id"), body2
        code3, launch = _post_json(base_url + "/zone",
                                   {"plan_id": body2["plan_id"]})
        assert code3 == 200, launch
        assert launch.get("ok") is True
        # (G1_ZONE_FOLLOW=0 ici : publication seule, pas d'armement — le
        # contrat d'exécution exacte du plan préparé est couvert par
        # test_zone_adaptive_launch.py)


def test_scene_select_resets_perception_grid(ui_app, monkeypatch):
    """Lot 3 V4.7 : un changement de scène remet la carte capteur à zéro.

    Avant correction, la grille survivait au changement : les obstacles de
    la scène précédente restaient dans la carte opérationnelle (blob
    fantôme mesuré sur f4_obstacles_multiples après un démarrage sur
    f10_mixte). L'inconnu doit redevenir inconnu.
    """
    import test_operator_ui_http as this
    base_url, _sim, _walker = ui_app
    node = this._LAST_NODE
    assert node is not None
    # Lot 1 : la sélection de scène est une fonctionnalité de diagnostic GT.
    # On active le flag sur le nœud de test pour couvrir la logique de reset
    # (la désactivation par défaut est couverte par test_gt_execution_gate).
    monkeypatch.setattr(node, "gt_debug", True)
    # carte « polluée » : cellules occupées + compteurs de l'ancienne scène
    node._perception.grid.hit[160, 160] = 9
    node._perception.grid.miss[100, 100] = 7
    node._perception.frames_seen = 42
    node._perception.frames_ingested = 12
    # registre + client de scène factices : succès backend immédiat
    from g1_recon import scene_registry as reg
    monkeypatch.setattr(reg, "current_scene_xml",
                        lambda: ("/tmp/scene_avant.xml", "test"))
    monkeypatch.setattr(reg, "scene_by_id", lambda sid: {
        "id": sid, "name": "autre", "xml": "/tmp/scene_apres.xml"})
    monkeypatch.setattr(reg, "load_scene_selection", lambda: None)
    monkeypatch.setattr(reg, "save_scene_selection", lambda sid: None)
    monkeypatch.setattr(reg, "clear_scene_selection_if", lambda prev: None)
    monkeypatch.delenv("G1_SCENE_XML", raising=False)

    class _FakeFuture:
        def done(self):
            return True

        def result(self):
            class _R:
                success = True
                message = "ok"
            return _R()

    class _FakeClient:
        def wait_for_service(self, timeout_sec):
            return True

        def call_async(self, request):
            return _FakeFuture()

    node.scene_client = _FakeClient()
    code, body = _post_json(base_url + "/scene/select",
                            {"scene_id": "autre_scene"})
    assert code == 200, body
    assert body.get("ok") is True, body
    g = node._perception.grid
    assert g.hit.sum() == 0 and g.miss.sum() == 0      # aucune cellule connue
    assert node._perception.frames_seen == 0
    assert node._perception.frames_ingested == 0
    assert node._perception.last_ingest_pose is None


def test_zone_validate_poi_reaches_stored_plan(ui_app):
    """V5.3 : runValidate() doit transmettre le POI (objet nommé ou point
    mesuré) à /zone/validate. Defaut réel du run zone_20261129_170919 :
    sans poi_map dans la requête, le plan stocké partait sans POI ->
    zone_file poi_xy_m: [] -> detail_center_source="none" ->
    reconstruction context-only silencieuse."""
    import test_operator_ui_http as this
    base_url, _sim, _walker = ui_app
    polygon = [[-0.8, -0.8], [0.8, -0.8], [0.8, 0.8], [-0.8, 0.8]]
    code, body = _post_json(base_url + "/zone/validate", {
        "polygon_map": polygon, "poi_map": [0.15, -0.12]})
    assert code == 200 and body.get("ok"), body
    assert body.get("poi_map")[:2] == [0.15, -0.12], body
    plan_id = body.get("plan_id")
    assert plan_id, body
    node = this._LAST_NODE
    assert node is not None
    with node._lock:
        stored = node._zone_plans.get(plan_id)
    assert stored is not None, "le plan validé doit être stocké"
    assert stored["poi_map"] == [0.15, -0.12], stored.get("poi_map")
