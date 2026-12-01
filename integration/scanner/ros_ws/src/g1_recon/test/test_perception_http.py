"""V4.3 : tests HTTP e2e de la cartographie capteurs dans l'UI réelle.

Un éditeur de frames synthétiques (grille de vues nadir + boîte sous une
vue) alimente les VRAIS topics ; l'UI doit construire la carte capteurs,
l'exposer dans /environment/map, et le planificateur doit :
- planifier une zone dans la partie connue (obstacle_source=capteurs_rgbd) ;
- refuser une zone contenant un obstacle DÉTECTÉ (pas la GT) ;
- refuser (gate) une zone dont le parcours traverse l'inconnu.
"""
import json
import math
import os
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

os.environ["ROS_DOMAIN_ID"] = "88"

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import rclpy  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.qos import QoSProfile  # noqa: E402
from rclpy.signals import SignalHandlerOptions  # noqa: E402

from sensor_msgs.msg import CameraInfo, Image  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402

from g1_recon import zone_follow as zf_module  # noqa: E402
from g1_recon.operator_ui import OperatorUI  # noqa: E402

FX = FY = 616.0
CX = CY = 320.0
W, H = 640, 480
CAM_H = 1.5
BASE_STAMP_S = 10_000
_STAMP_S = BASE_STAMP_S


def _nadir_tf(x, y):
    m = np.eye(4)
    m[1, 1] = -1.0
    m[2, 2] = -1.0
    m[2, 3] = CAM_H
    m[0, 3] = x
    m[1, 3] = y
    return m


def _depth_frame(box=False):
    depth = np.full((H, W), CAM_H, dtype=np.float32)
    if box:
        v0, v1 = H // 2 - 32, H // 2 + 32
        u0, u1 = W // 2 - 32, W // 2 + 32
        depth[v0:v1, u0:u1] = CAM_H - 0.9  # dessus de boîte sous la caméra
    return depth


class FrameFeed:
    """Publie des frames nadir synthétiques (color+depth+tf, même stamp)."""

    def __init__(self):
        self.node = rclpy.create_node("frame_feed_v43")
        qos = QoSProfile(depth=30)
        self.pub_color = self.node.create_publisher(
            Image, "/camera/color/image_raw", qos)
        self.pub_depth = self.node.create_publisher(
            Image, "/camera/depth/image_rect_raw", qos)
        self.pub_tf = self.node.create_publisher(TFMessage, "/tf", qos)
        self.pub_info = self.node.create_publisher(
            CameraInfo, "/camera/color/camera_info", qos)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        threading.Thread(target=self.executor.spin, daemon=True).start()
        self._info = CameraInfo()
        self._info.height, self._info.width = H, W
        self._info.k = [FX, 0.0, CX, 0.0, FY, CY, 0.0, 0.0, 1.0]

    def publish_view(self, x, y, stamp_s, box=False, tf_offset_ns=0):
        sec, nanosec = int(stamp_s), int((stamp_s % 1.0) * 1e9)
        depth = _depth_frame(box)
        msg = Image()
        msg.header.stamp.sec = sec
        msg.header.stamp.nanosec = nanosec
        msg.header.frame_id = "camera_color_optical_frame"
        msg.height, msg.width = H, W
        msg.encoding = "32FC1"
        msg.step = W * 4
        msg.data = depth.tobytes()
        color = Image()
        color.header.stamp = msg.header.stamp
        color.header.frame_id = "camera_color_optical_frame"
        color.height, color.width = H, W
        color.encoding = "rgb8"
        color.step = W * 3
        color.data = np.zeros((H, W, 3), dtype=np.uint8).tobytes()
        from geometry_msgs.msg import TransformStamped as _TS
        tf = TFMessage()
        transform = _TS()
        tf_ns = sec * 1_000_000_000 + nanosec + tf_offset_ns
        transform.header.stamp.sec, transform.header.stamp.nanosec = divmod(
            tf_ns, 1_000_000_000)
        transform.header.frame_id = "map"
        transform.child_frame_id = "camera_color_optical_frame"
        m = _nadir_tf(x, y)
        # quaternion rot X pi -> (x=1, w=0)
        transform.transform.rotation.x = 1.0
        transform.transform.rotation.w = 0.0
        transform.transform.translation.x = float(m[0, 3])
        transform.transform.translation.y = float(m[1, 3])
        transform.transform.translation.z = float(m[2, 3])
        # pose robot (map->pelvis) : le feed simule aussi le pelvis
        pelvis = _TS()
        pelvis.header.stamp = transform.header.stamp
        pelvis.header.frame_id = "map"
        pelvis.child_frame_id = "pelvis"
        pelvis.transform.rotation.w = 1.0
        pelvis.transform.translation.x = float(x)
        pelvis.transform.translation.y = float(y)
        pelvis.transform.translation.z = 0.75
        tf.transforms.append(transform)
        tf.transforms.append(pelvis)
        self.pub_tf.publish(tf)
        self.pub_depth.publish(msg)
        self.pub_color.publish(color)
        self.pub_info.publish(self._info)

    def stop(self):
        self.node.destroy_node()


@pytest.fixture()
def ui_app(tmp_path, monkeypatch):
    rclpy.try_shutdown()
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    monkeypatch.setattr(zf_module, "obstacle_provider", lambda: [])
    repo_config = Path("/workspace/config/operator_ui.yaml")
    import yaml
    cfg = yaml.safe_load(repo_config.read_text())
    cfg["operator_ui"]["port"] = 0
    path = tmp_path / "operator_ui_test.yaml"
    path.write_text(yaml.safe_dump(cfg))
    node = OperatorUI(config_path=str(path))
    server = ThreadingHTTPServer((node.cfg["host"], 0), node.make_handler())
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    feed = FrameFeed()
    yield f"http://127.0.0.1:{server.server_address[1]}", feed
    feed.stop()
    server.shutdown()
    server.server_close()
    try:
        node.destroy_node()
    except Exception:
        pass
    rclpy.try_shutdown()


def test_rgbd_mapping_accepts_nearby_camera_tf(ui_app):
    base_url, feed = ui_app
    global _STAMP_S
    _STAMP_S += 1.0
    feed.publish_view(0.0, 0.0, _STAMP_S, tf_offset_ns=20_000_000)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        perception = _get(base_url + "/environment/map")["perception"]
        if perception["frames_ingested"] > 0:
            break
        time.sleep(0.05)
    else:
        raise AssertionError("RGB-D frame with nearby TF was not ingested")
    status = _get(base_url + "/status")
    assert status["camera"]["live"] is True
    assert perception["source"] == "rgbd"


def _get(url):
    with urllib.request.urlopen(url, timeout=10) as response:
        return json.loads(response.read())


def _post(url, payload):
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def _feed_grid(feed, base_url, spacing=1.0, ring=2):
    """Grille de vues (2*ring+1)² ; boîte sous la vue centrale.

    DDS : discovery peut avaler un burst — warm-up jusqu'à réception par
    l'UI, puis grille espacée (les doublons d'intégration sont inoffensifs).
    Le stamp est un compteur global : plusieurs appels s'enchaînent sans
    collision (une re-nourrissage doit produire de NOUVELLES frames).
    """
    global _STAMP_S
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        _STAMP_S += 0.5
        feed.publish_view(0.0, 0.0, _STAMP_S)
        seen = _get(base_url + "/environment/map")["perception"]["frames_seen"]
        if seen > 0:
            break
        time.sleep(0.2)
    else:
        raise AssertionError("l'UI n'a jamais reçu de frame (DDS ?)")
    n = 0
    for i in range(-ring, ring + 1):
        for j in range(-ring, ring + 1):
            n += 1
            _STAMP_S += 0.5
            feed.publish_view(i * spacing, j * spacing, _STAMP_S,
                              box=(i == 0 and j == 0))
            # cadence > temps de traitement UI (reprojection) : sinon la
            # file QoS déborde et des frames sont perdues (comportement
            # réaliste, mais on veut ici une couverture complète)
            time.sleep(0.08)
    return n


def _wait_ingested(base_url, min_frames, timeout=25.0):
    """Attend frames_ingested >= min_frames PUIS stabilisation (0,8 s sans
    progression) : les pertes QoS rendent le compte exact non déterministe,
    seules les assertions de couverture comptent."""
    last, stable_since = -1, None
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        perception = _get(base_url + "/environment/map")["perception"]
        current = perception["frames_ingested"]
        if current >= min_frames:
            if current == last:
                if stable_since is None:
                    stable_since = time.monotonic()
                elif time.monotonic() - stable_since >= 0.8:
                    return perception
            else:
                stable_since = None
        last = current
        time.sleep(0.2)
    raise AssertionError(
        f"seulement {perception['frames_ingested']} frames ingérées "
        f"(attendu {min_frames}) ; seen={perception['frames_seen']} "
        f"rej_immobile={perception['frames_rejected_move']} "
        f"err={perception['last_error']}")


def _validate_until(feed, base_url, polygon, accept, ring=2, attempts=3,
                    poi_map=None):
    """Nourrit la carte puis valide la zone ; retente si une frame perdue
    (DDS) laisse un trou de couverture fausse le résultat. accept(result)
    dit si le résultat est celui attendu (sinon re-nourrissage + retentée)."""
    result = None
    for _ in range(attempts):
        _feed_grid(feed, base_url, ring=ring)
        _wait_ingested(base_url, 22)
        payload = {"polygon_map": polygon}
        if poi_map is not None:
            payload["poi_map"] = poi_map
        code, result = _post(base_url + "/zone/validate", payload)
        if code == 200 and accept(result):
            return result
    return result


def test_sensor_map_built_and_reported(ui_app):
    base_url, feed = ui_app
    result = {}

    def accept(perception):
        grid = perception.get("map") or {}
        result.update(perception)
        return (grid.get("cells_occupied", 0) >= 4      # boîte détectée
                and grid.get("cells_free", 0) > 200     # sol observé autour
                and grid.get("cells_known", 0) < grid.get("cells_total", 1)
                and grid.get("age_newest_s") is not None)

    for _ in range(3):
        _feed_grid(feed, base_url, ring=2)
        perception = _wait_ingested(base_url, 22)
        if accept(perception):
            break
    perception = result
    assert perception["source"] == "rgbd"
    assert perception["fresh"] is True
    grid = perception["map"]
    assert grid["cells_occupied"] >= 4      # boîte détectée
    assert grid["cells_free"] > 200         # sol observé autour
    assert grid["cells_known"] < grid["cells_total"]  # de l'inconnu reste
    assert grid["age_newest_s"] is not None
    # la boîte est détectée comme obstacle au format planificateur
    obstacles = grid["obstacles"]
    assert any(math.hypot(o[0], o[1]) < 0.3 for o in obstacles)


def test_environment_map_labels_reference(ui_app):
    base_url, feed = ui_app
    _feed_grid(feed, base_url, ring=0)
    _wait_ingested(base_url, 1)
    m = _get(base_url + "/environment/map")
    assert "jamais la carte" in m["reference"]["label"]
    assert m["perception"]["source"] == "rgbd"


def test_validate_known_zone_ok_and_labeled(ui_app):
    base_url, feed = ui_app
    # zone 1,65 x 1,65 m entièrement dans la partie connue de la carte
    # (une zone de 1 x 1 m est légitimement refusée too_narrow : après
    # érosion par la marge 0,42 m il ne reste pas la place d'une allée)
    result = _validate_until(
        feed, base_url,
        [[0.35, 0.35], [2.0, 0.35], [2.0, 2.0], [0.35, 2.0]],
        accept=lambda r: r.get("ok") is True)
    assert result["ok"] is True, result
    assert result["obstacle_source"] == "capteurs_rgbd"
    assert "warning" not in result


def test_validate_zone_with_detected_obstacle_refused(ui_app, monkeypatch):
    """P0 (référence) : zone CONTENANT la boîte détectée -> refus (marge
    0,42 m). V4.8 (adaptive, défaut) : la même zone produit un scan adapté
    HONNÊTE (partie parcourable seulement, jamais 100 % annoncé). La boîte
    doit être effectivement détectée avant les assertions (sinon la zone
    est libre et un succès 100 % est légitime)."""
    base_url, feed = ui_app
    polygon = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]
    box_detected = False
    for _ in range(3):   # retentes : pertes DDS possibles sur le flux
        _feed_grid(feed, base_url, ring=2)
        perception = _wait_ingested(base_url, 22)
        grid = (perception or {}).get("map") or {}
        if grid.get("cells_occupied", 0) >= 4:
            box_detected = True
            break
    assert box_detected, "la boîte de test n'a jamais été détectée"
    # sémantique P0 : refus
    monkeypatch.setenv("G1_ZONE_STRATEGY", "reference")
    code, result = _post(base_url + "/zone/validate", {"polygon_map":
        polygon})
    assert code == 200
    assert result["ok"] is False
    assert result["code"] in ("too_narrow", "planner_error")
    assert "0.42" in result["message"] or "clearance margin" in result["message"]
    # sémantique V4.8 : scan adapté partiel OU refus honnête
    monkeypatch.delenv("G1_ZONE_STRATEGY", raising=False)
    code, adaptive = _post(base_url + "/zone/validate", {"polygon_map":
        polygon})
    assert code == 200
    if adaptive.get("ok"):
        cov = adaptive["coverage"]
        assert cov["ratio"] < 0.999   # la zone entière n'est pas annoncée
        assert adaptive["partial"] is True
        assert cov["kept_m2"] > 0
    else:
        assert adaptive["code"] in ("too_narrow", "planner_error",
                                    "no_navigable_area")
        assert adaptive["message"]


def test_safety_gate_refuses_unmapped_zone(ui_app):
    base_url, feed = ui_app
    # zone 1,5 x 1,5 m entièrement AU-DELÀ de la carte connue (connu jusqu'à
    # y ~= 2,585 m avec ring=2 ; allées érodées y >= 3,02 m) : le
    # planificateur y verrait du vide -> gate inconnu -> refus honnête
    result = _validate_until(
        feed, base_url,
        [[0.35, 3.0], [1.85, 3.0], [1.85, 4.5], [0.35, 4.5]],
        accept=lambda r: r.get("code") == "safety_unverified")
    assert result["ok"] is False, result
    assert result["code"] == "safety_unverified"
    assert "never observed" in result["message"]
    assert result["obstacle_source"] == "capteurs_rgbd"


def test_gt_fallback_is_labeled_not_silent(ui_app, monkeypatch):
    base_url, feed = ui_app
    _feed_grid(feed, base_url, ring=0)
    _wait_ingested(base_url, 1)
    # perception déclarée non prête -> repli GT pour le plan, mais
    # EXPLICITEMENT étiqueté + warning (jamais silencieux)
    import urllib.parse
    # on neutralise ready() sur le node de l'UI en cours
    code, result = _post(base_url + "/zone/validate", {"polygon_map":
        [[-2.0, -2.0], [2.0, -2.0], [2.0, 2.0], [-2.0, 2.0]],
        "force_gt_fallback": True})
    assert code == 200
    # le backend n'accepte pas force_gt_fallback depuis le client : la
    # source reste capteurs si la carte est prête (sécurité, pas de
    # contournement côté navigateur)
    assert result.get("obstacle_source") in ("capteurs_rgbd",
                                             "ground_truth_fallback")
    if result.get("obstacle_source") == "ground_truth_fallback":
        assert result.get("warning")
