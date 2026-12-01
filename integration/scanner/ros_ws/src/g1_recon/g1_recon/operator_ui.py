#!/usr/bin/env python3
from g1_recon.g1_paths import G1_SCANNER_ROOT  # intégration rpl_deploy (M5b)
"""Operator UI: MJPEG stream, click-to-select, Scan auto / Arrêt.

Standard library web server (http.server + threads) wrapped around an
rclpy node. The click is resolved with the depth and TF of the displayed
image (identified by its timestamp), never with the latest frame.
"""
import json
import math
import os
import threading
from datetime import datetime
import time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import yaml
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile
from sensor_msgs.msg import CameraInfo, Image
from tf2_msgs.msg import TFMessage

from geometry_msgs.msg import Point32, PointStamped, PolygonStamped, Twist
from rclpy.action import ActionClient
from std_msgs.msg import Bool, String

from g1_interfaces.action import ScanObject

from g1_recon.operator_selection import (
    SelectionError,
    estimate_ground_plane,
    median_depth,
)
from g1_recon.perception import click_point_from_depth
from g1_recon.zone_selection import (
    ZoneSelectionError,
    estimate_zone_ground_plane,
    point_of_interest_map,
    project_rectangle_to_map,
)


def quaternion_matrix(q):
    """Rotation matrix from quaternion (x, y, z, w), homogeneous 4x4."""
    x, y, z, w = q
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0.0],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0.0],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])

def latest_reconstruction_result():
    """Newest finished reconstruction manifest, or None (EXPORT-FIX P0).

    Manifest-based selection (g1_recon.recon_result): run id, type, primary
    mesh, success. A failed run IS returned so the UI can report it; old
    runs without a manifest are never eligible.
    """
    from g1_recon.recon_result import latest_result
    return latest_result()


def latest_mesh_path():
    """Primary mesh of the newest SUCCESSFUL reconstruction, or None.

    EXPORT-FIX P0: after a zone reconstruction the button must serve the
    zone result; a failed reconstruction must never silently fall back to
    an older mesh; old runs without a manifest are never eligible.
    """
    from g1_recon.recon_result import delivery_error, latest_result
    result = latest_result()
    if result is None or delivery_error(result) is not None:
        return None
    return Path(result["primary_mesh"]["path"])


from g1_recon.console_page import PAGE  # noqa: E402

ROS_LOST_MESSAGE = "ROS connection lost, restart the operator session"


class SceneLockedError(Exception):
    """Session verrouillée par G1_SCENE_XML (mode compatibilité) -> 409."""


class SceneBusyError(Exception):
    """Changement de scène refusé pendant une action active -> 409."""


class SceneBackendError(Exception):
    """Backend MuJoCo indisponible ou sans support de changement -> 503."""


def reconnect_ui(old_node):
    """One clean reconnection after the rclpy default context died.

    Residual case (UI-FIX2): anything that shuts the default context down
    while the server lives leaves every publisher invalid. Rebuilds an
    OperatorUI (subscriptions, publishers, action client) plus its executor
    thread on a fresh context and swaps it into the HTTP handler's node box,
    so the next request is served instead of failing forever. Raises if ROS
    cannot be re-initialised.
    """
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.signals import SignalHandlerOptions

    rclpy.try_shutdown()
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node_box = old_node._node_box
    fresh = OperatorUI(config_path=old_node._config_path)
    fresh._node_box = node_box
    executor = SingleThreadedExecutor()
    executor.add_node(fresh)
    threading.Thread(target=executor.spin, daemon=True).start()
    node_box[0] = fresh
    try:
        old_node.destroy_node()
    except Exception:
        pass
    return fresh


def ensure_ros_context(node_box):
    """Current node from node_box, reconnecting once if the context died.

    Returns (node, error_message): error_message is None when the context is
    alive or was rebuilt, else the clear operator-facing message.
    """
    import rclpy
    node = node_box[0]
    if rclpy.ok():
        return node, None
    try:
        return reconnect_ui(node), None
    except Exception as error:
        return node, f"{ROS_LOST_MESSAGE} ({type(error).__name__}: {error})"


def ros_failure_response(node, error):
    """(status, json body) for an unexpected handler failure.

    A dead context is reported as a clear 503 (and triggers the one clean
    reconnection) instead of a raw RCLError traceback string. The context
    check covers both rclpy.ok() being false and the residual case where
    the node's own context is dead while a fresh default context exists
    ("publisher's context is invalid").
    """
    import rclpy
    import traceback
    text = f"{type(error).__name__}: {error}"
    # traceback complet dans les logs : le message 500 seul (ex. "TypeError:
    # 'float' object is not subscriptable") est indiagnostiquable a posteriori
    if node is not None:
        try:
            node.get_logger().error(
                "erreur handler inattendue :\n" + traceback.format_exc())
        except Exception:
            pass
    if "context is invalid" in text or not rclpy.ok():
        detail = ""
        try:
            reconnect_ui(node)
        except Exception as reconnect_error:
            detail = (f" (reconnexion impossible: "
                      f"{type(reconnect_error).__name__}: {reconnect_error})")
        return 503, json.dumps(
            {"error": ROS_LOST_MESSAGE + detail}), "application/json"
    return 500, json.dumps({"error": text}), "application/json"


class OperatorUI(Node):
    def __init__(self, config_path=f"{G1_SCANNER_ROOT}/config/operator_ui.yaml"):
        super().__init__("operator_ui")
        self._config_path = config_path
        self.cfg = yaml.safe_load(
            __import__("pathlib").Path(config_path).read_text()
        )["operator_ui"]
        from g1_recon.gt_debug import enabled as gt_debug_enabled
        self.gt_debug = gt_debug_enabled(self.cfg.get("gt_debug", False))
        ui_port = os.environ.get("G1_OPERATOR_UI_PORT")
        if ui_port is not None:
            self.cfg["port"] = int(ui_port)
        self._lock = threading.Lock()
        self._frames = {}          # stamp_ns -> dict of image/depth/tf rows
        self._order = []
        self._perception_input_counts = {
            "rgb": 0, "depth": 0, "camera_info": 0,
            "camera_tf": 0, "pelvis_tf": 0,
        }
        self._camera_tf_cache = {}
        self._camera_tf_cache_limit = max(
            128, int(self.cfg["image_buffer"]) * 16)
        self._camera_tf_tolerance_ns = int(
            self.cfg.get("camera_tf_tolerance_ns", 60_000_000))
        if self._camera_tf_tolerance_ns < 0:
            raise ValueError("camera_tf_tolerance_ns must be non-negative")
        self._latest_camera_info = None
        self._displayed_stamp_ns = None
        self._displayed_stamp_wall = None  # fraîcheur flux (horloge murale)
        self._coverage_events = []
        self._action_state = "idle"
        self._last_scan_result = None
        self._active_goal = None
        self._selected = None      # {point, radius}
        self._robot_pose = None    # V4.2: (x, y, yaw) from map->pelvis TF
        self._pelvis_position_xyz_map = None
        # V4.3: cartographie capteurs (occupancy grid RGB-D + BEV).
        # La GT MuJoCo n'entre JAMAIS ici — environment_map reste la
        # référence étiquetée pour les tests.
        from g1_recon.perception import (
            DEPTH_MAX_M,
            DEPTH_MIN_M,
            GRID_EXTENT_M,
            GRID_ORIGIN_XY,
            GRID_RES_M,
            Z_FLOOR_M,
            Z_HEAD_M,
            OccupancyGrid,
            PerceptionEngine,
        )
        grid_cfg = self.cfg.get("perception_grid") or {}
        if not isinstance(grid_cfg, dict):
            raise ValueError("perception_grid must be a mapping")
        self._perception = PerceptionEngine(
            grid=OccupancyGrid(
                extent_m=grid_cfg.get("extent_m", GRID_EXTENT_M),
                res_m=grid_cfg.get("resolution_m", GRID_RES_M),
                origin_xy=grid_cfg.get("origin_xy_m", GRID_ORIGIN_XY),
                z_floor_m=grid_cfg.get("floor_max_height_m", Z_FLOOR_M),
                z_obstacle_max_m=grid_cfg.get(
                    "obstacle_max_height_m", Z_HEAD_M),
                origin_mode=grid_cfg.get("origin_mode", "fixed"),
            ),
            depth_min_m=grid_cfg.get("depth_min_m", DEPTH_MIN_M),
            depth_max_m=grid_cfg.get("depth_max_m", DEPTH_MAX_M),
        )
        self.sub_color = self.create_subscription(
            Image, "/camera/color/image_raw", self.on_color, QoSProfile(depth=30)
        )
        self.sub_depth = self.create_subscription(
            Image, "/camera/depth/image_rect_raw", self.on_depth, QoSProfile(depth=30)
        )
        self.sub_tf = self.create_subscription(
            TFMessage, "/tf", self.on_tf, QoSProfile(depth=100)
        )
        self.sub_camera_info = self.create_subscription(
            CameraInfo, "/camera/color/camera_info",
            self.on_camera_info, QoSProfile(depth=5),
        )
        self.sub_event = self.create_subscription(
            String,
            "/scan/view_event", self.on_event, QoSProfile(depth=20),
        )
        self.cmd_pub = self.create_publisher(
            Twist, "/cmd_vel_manual", QoSProfile(depth=5),
        )
        # V4.8 : Arrêt durable du suivi de zone. /stop publie /estop=True
        # (le ZoneRunner saute les waypoints restants et coupe /cmd_vel) ;
        # chaque lancement réarme avec /estop=False une fois l'abonnement
        # du runner actif (protocole test_scan_failures.sh).
        self.estop_pub = self.create_publisher(
            Bool, "/estop", QoSProfile(depth=5),
        )
        self.freeze_pub = self.create_publisher(
            Bool, "/g1_pipeline/freeze_motion", QoSProfile(depth=5),
        )
        self.zone_pub = self.create_publisher(
            PolygonStamped, "/zone_selection", QoSProfile(depth=5),
        )
        self.poi_pub = self.create_publisher(
            PointStamped, "/zone_point_of_interest", QoSProfile(depth=5),
        )
        self.zone_status_pub = self.create_publisher(
            String, "/zone_status", QoSProfile(depth=5),
        )
        self.action_client = ActionClient(self, ScanObject, "/scan_object")
        # V4: sélection d'environnement (registre des scènes). Le client
        # pointe vers /g1_pipeline/switch_scene (backend MuJoCo) ; en tests
        # sans backend, /scene/select répond 503 avec un message clair.
        from std_srvs.srv import Trigger
        self.scene_client = self.create_client(
            Trigger, "/g1_pipeline/switch_scene")
        self._scene_switching = False
        # Precision teleop (M5d): server-side scale applied ONLY when the
        # operator toggles it on (POST /precision). The normal manual path
        # (precision off) is byte-identical to the dev/mujoco reference
        # behaviour: same commands, same /cmd_vel_manual channel.
        # PROVISIONAL scale, not a characterised physical limit.
        self._precision = False
        self._precision_scale = 0.3
        if self.gt_debug:
            from g1_recon import scene_registry
            self._scenes_cache = scene_registry.available_scenes()
        else:
            self._scenes_cache = []
        self._zone_state = {"state": "idle", "detail": ""}
        self._zone_active = False
        # V4.8 lot 7 : plans préparés par /zone/validate (ou /zone/prepare),
        # réutilisés par /zone après vérification de fraîcheur (scène, pose,
        # obstacles). L'exécution n'utilise jamais un plan obsolète.
        self._zone_plans = {}
        self._stop_requested_wall = 0.0  # V4.8 : horodatage du dernier Arrêt
        self._far_plane_m = None

    # -- subscriptions ----------------------------------------------------
    def on_camera_info(self, message):
        pending = []
        with self._lock:
            self._perception_input_counts["camera_info"] += 1
            self._latest_camera_info = message
            pending = [
                (stamp, frame)
                for stamp, frame in self._frames.items()
                if {"color", "depth", "tf"}.issubset(frame)
                and not frame.get("_fed")
            ]
        for stamp, frame in pending:
            self._on_frame_part(stamp, frame, "camera_info")

    def on_event(self, message):
        with self._lock:
            self._coverage_events.append(json.loads(message.data))

    def on_depth(self, message):
        stamp = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
        with self._lock:
            self._perception_input_counts["depth"] += 1
            frame = self._frames.setdefault(stamp, {})
            frame["depth"] = message
            self._attach_nearest_camera_tf_locked(stamp, frame)
            self._remember_image_frame_locked()
        self._on_frame_part(stamp, frame, "depth")

    def _attach_nearest_camera_tf_locked(self, stamp, frame):
        if "tf" in frame or not self._camera_tf_cache:
            return False
        tf_stamp = min(
            self._camera_tf_cache,
            key=lambda candidate: abs(candidate - stamp),
        )
        if abs(tf_stamp - stamp) > self._camera_tf_tolerance_ns:
            return False
        frame["tf"] = self._camera_tf_cache[tf_stamp]
        frame["tf_stamp_ns"] = tf_stamp
        frame["tf_parent_frame_id"] = "map"
        frame["tf_child_frame_id"] = "camera_color_optical_frame"
        return True

    def on_tf(self, message):
        completed = []
        for transform in message.transforms:
            if transform.header.frame_id == "map" \
                    and transform.child_frame_id == "camera_color_optical_frame":
                stamp = transform.header.stamp.sec * 10**9 \
                    + transform.header.stamp.nanosec
                matrix = quaternion_matrix((
                    transform.transform.rotation.x,
                    transform.transform.rotation.y,
                    transform.transform.rotation.z,
                    transform.transform.rotation.w,
                ))
                matrix[:3, 3] = (
                    transform.transform.translation.x,
                    transform.transform.translation.y,
                    transform.transform.translation.z,
                )
                with self._lock:
                    self._perception_input_counts["camera_tf"] += 1
                    self._camera_tf_cache[stamp] = matrix
                    while len(self._camera_tf_cache) > \
                            self._camera_tf_cache_limit:
                        self._camera_tf_cache.pop(
                            next(iter(self._camera_tf_cache)))
                    for image_stamp, frame in self._frames.items():
                        if "color" not in frame or "depth" not in frame:
                            continue
                        if self._attach_nearest_camera_tf_locked(
                                image_stamp, frame):
                            completed.append((image_stamp, frame))
            elif transform.header.frame_id == "map" \
                    and transform.child_frame_id == "pelvis":
                # V4.2: live robot pose for the top-down console map (the
                # backend publishes map->pelvis every frame).
                t = transform.transform
                yaw = math.atan2(
                    2.0 * (t.rotation.w * t.rotation.z
                           + t.rotation.x * t.rotation.y),
                    1.0 - 2.0 * (t.rotation.y ** 2 + t.rotation.z ** 2),
                )
                with self._lock:
                    self._perception_input_counts["pelvis_tf"] += 1
                    self._robot_pose = (float(t.translation.x),
                                        float(t.translation.y),
                                        float(yaw))
                    self._pelvis_position_xyz_map = (
                        float(t.translation.x), float(t.translation.y),
                        float(t.translation.z))
        for stamp, frame in completed:
            self._on_frame_part(stamp, frame, "tf")

    def _on_frame_part(self, stamp, frame, kind):
        """Complète color+depth puis associe la TF la plus proche disponible.

        La profondeur (1,2 Mo) se réassemble plus lentement que la couleur :
        si l'état « affiché » n'était posé que par on_color, une frame dont
        la depth arrive en retard ne serait jamais affichée ni ingérée
        (constaté en test e2e 2026-11-28). N'importe quel callback qui
        complète le trio met à jour l'état et déclenche la perception.
        """
        complete_frame = None
        with self._lock:
            if self._frames.get(stamp) is frame and \
                    "depth" in frame and "tf" in frame and "color" in frame:
                self._touch_displayed(stamp)
                if self._latest_camera_info is not None \
                        and not frame.get("_fed"):
                    frame["_fed"] = True
                    complete_frame = dict(frame)
        if complete_frame is not None:
            # Hors verrou : le marqueur est posé sous verrou pour éviter
            # une double ingestion si les callbacks ROS sont concurrents.
            self._feed_perception(stamp, complete_frame)

    def _feed_perception(self, stamp_ns, frame):
        """Une paire RGB-depth au même stamp et sa TF map la plus proche -> grille.

        Reprojection profondeur->map (conventions TSDF) + intégration
        occupancy. M3 synchronise color et depth; sa pose caméra est publiée
        séparément et associée dans la fenêtre configurée.
        """
        try:
            with self._lock:
                info = self._latest_camera_info
                pose = self._robot_pose
                pelvis_xyz = self._pelvis_position_xyz_map
            depth_msg = frame.get("depth")
            tf = frame.get("tf")
            if info is None or depth_msg is None or tf is None:
                return
            color_msg = frame.get("color")
            from g1_recon.perception import decode_depth_image
            depth = decode_depth_image(
                depth_msg.data, depth_msg.height, depth_msg.width,
                depth_msg.step, depth_msg.encoding, depth_msg.is_bigendian)
            k = np.asarray(info.k, dtype=np.float64)
            color = None
            if color_msg is not None:
                color = np.frombuffer(color_msg.data, dtype=np.uint8).reshape(
                    color_msg.height, color_msg.width, 3)
            if pose is not None:
                robot_xy_yaw = pose
            else:
                robot_xy_yaw = (float(tf[0, 3]), float(tf[1, 3]), 0.0)

            def message_stamp_ns(message):
                header_stamp = message.header.stamp
                return header_stamp.sec * 10**9 + header_stamp.nanosec

            color_stamp_ns = (
                message_stamp_ns(color_msg) if color_msg is not None else None)
            depth_stamp_ns = message_stamp_ns(depth_msg)
            info_stamp_ns = message_stamp_ns(info)
            tf_stamp_ns = frame.get("tf_stamp_ns")
            image_stamp_ns = (
                color_stamp_ns if color_stamp_ns is not None
                else depth_stamp_ns)
            source_frame_id = depth_msg.header.frame_id
            tf_parent_frame_id = frame.get("tf_parent_frame_id")
            tf_child_frame_id = frame.get("tf_child_frame_id")
            frame_metadata = {
                "depth_encoding": depth_msg.encoding,
                "depth_units": (
                    "m" if depth_msg.encoding == "32FC1" else "unknown"),
                "depth_measurement": "axial_z_m",
                "depth_is_bigendian": bool(depth_msg.is_bigendian),
                "depth_step_bytes": int(depth_msg.step),
                "depth_data_bytes": len(depth_msg.data),
                "depth_decoded_dtype": str(depth.dtype),
                "depth_frame_id": source_frame_id,
                "color_frame_id": (
                    color_msg.header.frame_id if color_msg is not None
                    else None),
                "camera_info_frame_id": info.header.frame_id,
                "tf_parent_frame_id": tf_parent_frame_id,
                "tf_child_frame_id": tf_child_frame_id,
                "target_frame_id": tf_parent_frame_id,
                "image_stamp_ns": int(image_stamp_ns),
                "rgb_depth_delta_ns": (
                    None if color_stamp_ns is None else
                    int(depth_stamp_ns - color_stamp_ns)),
                "camera_info_image_delta_ns":
                    int(info_stamp_ns - image_stamp_ns),
                "tf_image_delta_ns": (
                    None if tf_stamp_ns is None else
                    int(tf_stamp_ns - image_stamp_ns)),
                "camera_tf_tolerance_ns": self._camera_tf_tolerance_ns,
                "depth_width": int(depth_msg.width),
                "depth_height": int(depth_msg.height),
                "intrinsics_fx_fy_cx_cy": [
                    float(k[0]), float(k[4]), float(k[2]), float(k[5])],
                "pelvis_pose_map": (
                    None if pose is None else
                    [round(float(v), 6) for v in pose]),
                "pelvis_position_xyz_map": (
                    None if pelvis_xyz is None else
                    [round(float(v), 6) for v in pelvis_xyz]),
            }
            if pose is not None:
                frame_metadata["camera_pelvis_xy_distance_m"] = round(
                    float(np.hypot(tf[0, 3] - pose[0],
                                   tf[1, 3] - pose[1])), 6)
            self._perception.ingest_rgbd(
                depth, (k[0], k[4], k[2], k[5]), tf, robot_xy_yaw,
                stamp_ns / 1e9, color=color,
                frame_metadata=frame_metadata)
        except Exception as error:  # la perception ne casse jamais l'UI
            self.get_logger().warn(f"perception: {error!r}", throttle_duration_sec=5.0)

    def on_color(self, message):
        stamp = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
        with self._lock:
            self._perception_input_counts["rgb"] += 1
            frame = self._frames.setdefault(stamp, {})
            frame["color"] = message
            self._attach_nearest_camera_tf_locked(stamp, frame)
            self._remember_image_frame_locked()
            self._latest_color = message
        # V4.3: complétion + perception hors verrou (ordre d'arrivée
        # quelconque, jamais de blocage du flux UI).
        self._on_frame_part(stamp, frame, "color")

    def _remember_image_frame_locked(self):
        self._order = sorted(self._frames)
        while len(self._order) > int(self.cfg["image_buffer"]):
            self._frames.pop(self._order.pop(0), None)

    def latest_displayed(self):
        """Newest frame that has color+depth+tf together."""
        with self._lock:
            for stamp in reversed(getattr(self, "_order", [])):
                frame = self._frames.get(stamp, {})
                if "color" in frame and "depth" in frame and "tf" in frame:
                    return stamp, frame
        return None, None

    def perception_pipeline_status(self):
        """Buffer/callback counters to distinguish missing inputs from rejects."""
        with self._lock:
            counts = dict(self._perception_input_counts)
            frames = list(self._frames.values())
            return {
                "received": counts,
                "pending_rgb_without_depth": sum(
                    "color" in frame and "depth" not in frame
                    for frame in frames),
                "pending_rgbd_without_camera_tf": sum(
                    "color" in frame and "depth" in frame
                    and "tf" not in frame for frame in frames),
                "pending_rgbd_tf_without_camera_info": sum(
                    "color" in frame and "depth" in frame and "tf" in frame
                    and self._latest_camera_info is None
                    for frame in frames),
                "camera_info_available": self._latest_camera_info is not None,
                "pelvis_pose_available": self._robot_pose is not None,
                "camera_tf_tolerance_ns": self._camera_tf_tolerance_ns,
            }

    def _touch_displayed(self, stamp):
        """V4.3: pose le stamp affiché + horodatage MURAL du changement.

        La fraîcheur du flux caméra ne peut pas se déduire des stamps de
        simulation (horloge indépendante) : on mesure ici le temps mural
        écoulé depuis le DERNIER CHANGEMENT de stamp affiché.
        """
        if stamp is None:
            return
        if self._displayed_stamp_ns is None or stamp > self._displayed_stamp_ns:
            self._displayed_stamp_wall = time.monotonic()
            self._displayed_stamp_ns = stamp

    def camera_status(self):
        """V4.3: état du flux caméra pour l'UI (direct/figé/indisponible)."""
        with self._lock:
            stamp = self._displayed_stamp_ns
            wall = self._displayed_stamp_wall
        if stamp is None or wall is None:
            return {"state": "indisponible", "live": False, "age_s": None}
        age = round(time.monotonic() - wall, 2)
        live = age <= 2.0
        return {"state": "direct" if live else "figé", "live": live,
                "age_s": age, "stamp_ns": int(stamp)}

    # -- HTTP handling ----------------------------------------------------
    def make_handler(self):
        node_box = [self]
        self._node_box = node_box

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def _send(self, code, body, content_type="text/html"):
                data = body if isinstance(body, bytes) else body.encode()
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                node = node_box[0]
                if self.path == "/":
                    return self._send(200, PAGE)
                if self.path == "/status":
                    stamp, _frame = node.latest_displayed()
                    with node._lock:
                        info = node._latest_camera_info
                        robot_pose = node._robot_pose
                        pelvis_xyz = node._pelvis_position_xyz_map
                    from g1_recon.perception import heading_endpoint_xy
                    return self._send(200, json.dumps({
                        "displayed_stamp_ns": stamp,
                        "coverage": node.coverage_status(),
                        "action": node.action_state(),
                        "last_scan_result": node.last_scan_result(),
                        "zone": node.zone_state(),
                        "scene": node.scene_status(),
                        "robot_pose": (None if robot_pose is None else
                                       [round(float(v), 4)
                                        for v in robot_pose]),
                        "pelvis_position_xyz_map": (
                            None if pelvis_xyz is None else
                            [round(float(v), 4) for v in pelvis_xyz]),
                        "robot_heading_xy": (
                            None if robot_pose is None else
                            [round(float(v), 4) for v in
                             heading_endpoint_xy(robot_pose)]),
                        "width": info.width if info else 0,
                        "height": info.height if info else 0,
                        "camera": node.camera_status(),
                        "perception_pipeline":
                            node.perception_pipeline_status(),
                        "precision": bool(node._precision),
                    }), "application/json")
                if self.path == "/environment/map":
                    # V4.2: real scene geometry for the orthographic view
                    return self._send(
                        200, json.dumps(node.environment_map()),
                        "application/json")
                if self.path.startswith("/stream.mjpeg"):
                    boundary = "frame"
                    self.send_response(200)
                    self.send_header("Content-Type",
                                     f"multipart/x-mixed-replace; boundary={boundary}")
                    self.end_headers()
                    interval = 1.0 / float(node.cfg["mjpeg_rate_hz"])
                    while True:
                        frame_stamp, frame = node.latest_displayed()
                        if frame is None:
                            time.sleep(0.2)
                            continue
                        import cv2
                        with node._lock:
                            msg = frame["color"]
                            rgb = np.frombuffer(msg.data, dtype=np.uint8).reshape(
                                msg.height, msg.width, 3)
                            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                            ok, encoded = cv2.imencode(
                                ".jpg", bgr,
                                [int(cv2.IMWRITE_JPEG_QUALITY),
                                 int(node.cfg["jpeg_quality"])])
                        if not ok:
                            time.sleep(interval)
                            continue
                        with node._lock:
                            node._touch_displayed(frame_stamp)
                        try:
                            self.wfile.write(
                                f"--{boundary}\r\nContent-Type: image/jpeg\r\n"
                                f"Content-Length: {len(encoded)}\r\n\r\n".encode()
                            )
                            self.wfile.write(encoded.tobytes())
                            self.wfile.write(b"\r\n")
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError):
                            return
                        time.sleep(interval)
                    return
                if self.path.startswith("/frame.png"):
                    frame_stamp, frame = node.latest_displayed()
                    if frame is None:
                        return self._send(503, "no frame yet", "text/plain")
                    import cv2
                    msg = frame["color"]
                    rgb = np.frombuffer(msg.data, dtype=np.uint8).reshape(
                        msg.height, msg.width, 3)
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    ok, encoded = cv2.imencode(
                        ".jpg", bgr,
                        [int(cv2.IMWRITE_JPEG_QUALITY),
                         int(node.cfg["jpeg_quality"])])
                    if not ok:
                        return self._send(500, "encode failed", "text/plain")
                    with node._lock:
                        node._touch_displayed(frame_stamp)
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("X-Frame-Stamp-NS", str(frame_stamp))
                    self.send_header("Content-Length", str(len(encoded)))
                    self.end_headers()
                    self.wfile.write(encoded.tobytes())
                    return
                if self.path.startswith("/depth.png"):
                    # V3: depth frame as 16-bit PNG in millimetres
                    # (RealSense convention). Lets the trial and the
                    # operator check the corridor ahead, not just colors.
                    frame_stamp, frame = node.latest_displayed()
                    if frame is None:
                        return self._send(503, "no frame yet", "text/plain")
                    import cv2
                    msg = frame["depth"]
                    depth = np.frombuffer(msg.data, dtype=np.float32).reshape(
                        msg.height, msg.width)
                    mm = np.clip(depth * 1000.0, 0, 65535).astype(np.uint16)
                    ok, encoded = cv2.imencode(".png", mm)
                    if not ok:
                        return self._send(500, "encode failed", "text/plain")
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("X-Frame-Stamp-NS", str(frame_stamp))
                    self.send_header(
                        "X-Depth-Scale", "0.001")
                    self.send_header("Content-Length", str(len(encoded)))
                    self.end_headers()
                    self.wfile.write(encoded.tobytes())
                    return
                if self.path == "/scenes":
                    # V4: registre des environnements (cartes de sélection)
                    if not node.gt_debug:
                        return self._send(404, json.dumps(
                            {"error": "scene diagnostics disabled (gt_debug=false)"}))
                    from g1_recon import scene_registry
                    node._scenes_cache = scene_registry.available_scenes()
                    selectable = scene_registry.selectable_scenes()
                    xml, source = scene_registry.current_scene_xml()
                    current_id = scene_registry.id_for_xml(xml)
                    entry = scene_registry.scene_by_id(current_id) \
                        if current_id else None
                    return self._send(200, json.dumps({
                        "locked": bool(os.environ.get("G1_SCENE_XML")),
                        "source": source,
                        "current_id": current_id,
                        "current_name":
                            entry["name"] if entry else str(xml),
                        "scenes": selectable,
                    }), "application/json")
                if self.path.startswith("/scene/preview"):
                    # V4: aperçu PNG d'un environnement (id du registre,
                    # jamais un chemin du navigateur)
                    if not node.gt_debug:
                        return self._send(404, json.dumps(
                            {"error": "scene diagnostics disabled (gt_debug=false)"}))
                    from urllib.parse import parse_qs, urlparse
                    from g1_recon import scene_registry
                    query = parse_qs(urlparse(self.path).query)
                    scene_id = (query.get("scene_id") or [""])[0]
                    entry = scene_registry.scene_by_id(scene_id)
                    if entry is None:
                        return self._send(404, json.dumps(
                            {"error": f"unknown scene: {scene_id}"}))
                    if not entry["preview"]:
                        return self._send(404, json.dumps(
                            {"error": "no preview for this scene"}))
                    data = Path(entry["preview"]).read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                if self.path == "/mesh":
                    from g1_recon.recon_result import (
                        delivery_error, latest_result)
                    result = latest_result()
                    reason = delivery_error(result)
                    if result is None or reason is not None:
                        return self._send(200, json.dumps({
                            "available": False,
                            "last_reconstruction": (
                                None if result is None else {
                                    "run_id": result.get("run_id"),
                                    "type": result.get("type"),
                                    "success": result.get("success"),
                                    "reason": reason,
                                }),
                        }), "application/json")
                    primary = result["primary_mesh"]
                    stat = Path(primary["path"]).stat()
                    return self._send(200, json.dumps({
                        "available": True,
                        "path": Path(primary["path"]).parent.name + "/"
                                + Path(primary["path"]).name,
                        "size_mib": round(
                            stat.st_size / 1048576, 2),
                        "modified": datetime.fromtimestamp(
                            stat.st_mtime).isoformat(timespec="seconds"),
                        "run_id": result.get("run_id"),
                        "type": result.get("type"),
                        "sha256": primary.get("sha256"),
                        "artifacts": sorted({
                            a["role"] for a in result.get("artifacts") or []}),
                    }), "application/json")
                if self.path.startswith("/mesh/latest.ply"):
                    from g1_recon.recon_result import (
                        delivery_error, latest_result)
                    result = latest_result()
                    reason = delivery_error(result)
                    if reason is not None:
                        # Explicit error: never serve an older mesh as a
                        # silent replacement for a failed/missing result.
                        status = 404 if result is None else 409
                        return self._send(status, json.dumps({
                            "error": reason,
                            "last_reconstruction": (
                                None if result is None else {
                                    "run_id": result.get("run_id"),
                                    "type": result.get("type"),
                                    "success": result.get("success"),
                                }),
                        }), "application/json")
                    mesh_path = Path(result["primary_mesh"]["path"])
                    data = mesh_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type",
                                     "application/octet-stream")
                    self.send_header(
                        "Content-Disposition",
                        f'attachment; filename="{mesh_path.name}"')
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("X-Reconstruction-Id",
                                     str(result.get("run_id")))
                    self.send_header("X-Reconstruction-Type",
                                     str(result.get("type")))
                    self.send_header("X-Sha256",
                                     str(result["primary_mesh"]["sha256"]))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                if self.path.startswith("/mesh/artifact"):
                    from urllib.parse import parse_qs, urlparse
                    from g1_recon.recon_result import (
                        delivery_error, find_artifact, latest_result)
                    query = parse_qs(urlparse(self.path).query)
                    role = (query.get("role") or [None])[0]
                    if not role:
                        return self._send(
                            400, json.dumps({"error": "missing role"}))
                    result = latest_result()
                    reason = delivery_error(result)
                    if result is None or reason is not None:
                        # Never serve an artifact of an older run silently.
                        status = 404 if result is None else 409
                        return self._send(status, json.dumps({
                            "error": reason or "no reconstruction"}))
                    artifact_path = find_artifact(result, role)
                    if artifact_path is None:
                        return self._send(404, json.dumps({
                            "error": f"artefact '{role}' indisponible "
                                     "pour la dernière reconstruction réussie "
                                     f"({result.get('run_id')})"}))
                    data = artifact_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type",
                                     "application/octet-stream")
                    self.send_header(
                        "Content-Disposition",
                        f'attachment; filename="{artifact_path.name}"')
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("X-Reconstruction-Id",
                                     str(result.get("run_id")))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                if self.path == "/mesh/package.zip":
                    import tempfile
                    from g1_recon.recon_result import (
                        delivery_error, latest_result, package_zip)
                    result = latest_result()
                    reason = delivery_error(result)
                    if result is None or reason is not None:
                        status = 404 if result is None else 409
                        return self._send(status, json.dumps({
                            "error": reason or "no reconstruction"}))
                    fd, tmp_name = tempfile.mkstemp(suffix=".zip")
                    with os.fdopen(fd, "wb"):
                        pass
                    try:
                        package_zip(result, tmp_name)
                        data = Path(tmp_name).read_bytes()
                    finally:
                        Path(tmp_name).unlink(missing_ok=True)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/zip")
                    self.send_header(
                        "Content-Disposition",
                        f'attachment; filename="{result.get("run_id")}.zip"')
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                if self.path.startswith("/extractions"):
                    # V4-G: extraction manifests of the latest (or given) run
                    from urllib.parse import parse_qs, urlparse
                    from g1_recon.mesh_extract import list_extractions
                    from g1_recon.recon_result import (
                        RECONSTRUCTIONS_BASE, latest_result)
                    query = parse_qs(urlparse(self.path).query)
                    run_id = (query.get("run") or [None])[0]
                    if run_id is None:
                        result = latest_result()
                        run_id = result.get("run_id") if result else None
                    run_dir = (Path(RECONSTRUCTIONS_BASE) / run_id
                               if run_id else None)
                    return self._send(200, json.dumps({
                        "run_id": run_id,
                        "extractions": list_extractions(run_dir)
                        if run_dir else [],
                    }), "application/json")
                if self.path.startswith("/mesh/extract"):
                    # V4-G: download one extraction (sha256-verified)
                    from urllib.parse import parse_qs, urlparse
                    from g1_recon.mesh_extract import SELECTIONS_SUBDIR
                    from g1_recon.recon_result import (
                        RECONSTRUCTIONS_BASE, sha256_of)
                    query = parse_qs(urlparse(self.path).query)
                    run_id = (query.get("run") or [None])[0]
                    selection_id = (query.get("selection_id") or [None])[0]
                    if not run_id or not selection_id:
                        return self._send(400, json.dumps(
                            {"error": "required parameters: run, "
                                      "selection_id"}))
                    manifest_path = (Path(RECONSTRUCTIONS_BASE) / run_id /
                                     SELECTIONS_SUBDIR / selection_id /
                                     "extraction_result.json")
                    if not manifest_path.is_file():
                        return self._send(404, json.dumps(
                            {"error": f"unknown extraction: "
                                      f"{selection_id} (run {run_id})"}))
                    manifest = json.loads(manifest_path.read_text())
                    out_path = Path(manifest["output"]["mesh"])
                    if not out_path.is_file() or \
                            sha256_of(out_path) != \
                            manifest["output"].get("sha256"):
                        return self._send(409, json.dumps(
                            {"error": "extraction file missing or "
                                      "modified (sha256 mismatch)"}))
                    data = out_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type",
                                     "application/octet-stream")
                    self.send_header(
                        "Content-Disposition",
                        f'attachment; filename="{out_path.name}"')
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("X-Selection-Id", selection_id)
                    self.send_header("X-Source-Run", run_id)
                    self.end_headers()
                    self.wfile.write(data)
                    return
                return self._send(404, "not found")

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(length) if length else b""
                if self.path == "/extract":
                    # V4-G: a map-frame polygon needs no ROS frame (offline
                    # workflow 2); an image rect goes through the ROS gate.
                    request = json.loads(body or b"{}")
                    if request.get("polygon"):
                        node = node_box[0]
                        try:
                            return self._send(200, json.dumps(
                                node.handle_extract(request)),
                                "application/json")
                        except (SelectionError,
                                ZoneSelectionError) as error:
                            return self._send(400, json.dumps(
                                {"error": str(error)}),
                                "application/json")
                        except Exception as error:
                            return self._send(
                                *ros_failure_response(node, error))
                node, ros_error = ensure_ros_context(node_box)
                if ros_error is not None:
                    return self._send(
                        503, json.dumps({"error": ros_error}),
                        "application/json")
                if self.path == "/extract":
                    request = json.loads(body or b"{}")
                    try:
                        return self._send(200, json.dumps(
                            node.handle_extract(request)),
                            "application/json")
                    except (SelectionError, ZoneSelectionError) as error:
                        return self._send(400, json.dumps(
                            {"error": str(error)}), "application/json")
                    except Exception as error:
                        return self._send(*ros_failure_response(node, error))
                if self.path == "/scene/select":
                    # V4: choix d'environnement (id du registre) -> backend
                    request = json.loads(body or b"{}")
                    try:
                        result = node.handle_scene_select(request)
                    except SelectionError as error:
                        return self._send(400, json.dumps(
                            {"error": str(error)}), "application/json")
                    except (SceneBusyError, SceneLockedError) as error:
                        return self._send(409, json.dumps(
                            {"error": str(error)}), "application/json")
                    except SceneBackendError as error:
                        return self._send(503, json.dumps(
                            {"error": str(error)}), "application/json")
                    except Exception as error:
                        return self._send(
                            *ros_failure_response(node, error))
                    return self._send(200, json.dumps(result),
                                      "application/json")
                if self.path == "/click":
                    request = json.loads(body or b"{}")
                    try:
                        result = node.handle_click(request)
                    except SelectionError as error:
                        return self._send(400, json.dumps(
                            {"error": str(error)}), "application/json")
                    except Exception as error:
                        return self._send(*ros_failure_response(node, error))
                    return self._send(200, json.dumps(result),
                                      "application/json")
                if self.path in ("/zone", "/zone_preview"):
                    request = json.loads(body or b"{}")
                    handler = (node.handle_zone
                               if self.path == "/zone"
                               else node.handle_zone_preview)
                    try:
                        result = handler(request)
                    except (SelectionError, ZoneSelectionError) as error:
                        return self._send(400, json.dumps(
                            {"error": str(error)}), "application/json")
                    except Exception as error:
                        return self._send(*ros_failure_response(node, error))
                    return self._send(200, json.dumps(result),
                                      "application/json")
                if self.path == "/zone/validate":
                    # V4.2: pure feasibility, no publication, no motion
                    request = json.loads(body or b"{}")
                    try:
                        result = node.handle_zone_validate(request)
                    except (SelectionError, ZoneSelectionError) as error:
                        return self._send(400, json.dumps(
                            {"ok": False, "code": "invalid_selection",
                             "message": str(error)}), "application/json")
                    except Exception as error:
                        return self._send(*ros_failure_response(node, error))
                    return self._send(200, json.dumps(result),
                                      "application/json")
                if self.path == "/selection/propose":
                    # V4.2: automatic scan-zone proposal (real geometry)
                    request = json.loads(body or b"{}")
                    try:
                        result = node.handle_selection_propose(request)
                    except (SelectionError, ZoneSelectionError) as error:
                        return self._send(400, json.dumps(
                            {"error": str(error)}), "application/json")
                    except Exception as error:
                        return self._send(*ros_failure_response(node, error))
                    return self._send(200, json.dumps(result),
                                      "application/json")
                if self.path == "/scan":
                    result = node.handle_scan()
                    return self._send(200, json.dumps(result),
                                      "application/json")
                if self.path == "/stop":
                    return self._send(200, node.handle_stop())
                if self.path == "/drive":
                    node.handle_drive(json.loads(body or b"{}"))
                    return self._send(200, json.dumps({"ok": True}))
                if self.path == "/precision":
                    req = json.loads(body or b"{}")
                    node._precision = bool(req.get("enabled", False))
                    return self._send(200, json.dumps(
                        {"ok": True,
                         "precision": node._precision,
                         "scale": node._precision_scale}),
                        "application/json")
                return self._send(404, "not found")

        return Handler

    def scene_status(self):
        """Scène active (cache registre), pour /status et l'en-tête."""
        if self.gt_debug:
            from g1_recon import scene_registry
            xml, source = scene_registry.current_scene_xml()
            current_id = scene_registry.id_for_xml(xml)
            entry = scene_registry.scene_by_id(current_id) \
                if current_id else None
            return {
                "id": entry["id"] if entry else None,
                "name": entry["name"] if entry else str(xml),
                "source": source,
                "locked": bool(os.environ.get("G1_SCENE_XML")),
            }
        return {
            "id": None,
            "name": None,
            "source": "rgbd",
            "locked": False,
        }

    # -- sélection d'environnement (V4) ------------------------------------
    def handle_scene_select(self, request):
        if not self.gt_debug:
            raise SelectionError(
                "scene selection is disabled (gt_debug=false)")
        return self._handle_scene_select_gt(request)

    def _handle_scene_select_gt(self, request):
        """Change l'environnement MuJoCo via le registre (jamais un chemin).

        Refus (409) si une action est en cours ou si la session est
        verrouillée par G1_SCENE_XML ; refus (400) si l'identifiant est
        inconnu. Échec backend -> erreur explicite et sélection précédente
        restaurée (jamais de bascule silencieuse).
        """
        from g1_recon import scene_registry
        scene_id = str(request.get("scene_id") or "")
        if not scene_id:
            raise SelectionError("scene_id requis (identifiant du registre)")
        entry = scene_registry.scene_by_id(scene_id)
        if entry is None:
            raise SelectionError(f"unknown scene: {scene_id}")
        if os.environ.get("G1_SCENE_XML"):
            raise SceneLockedError(
                "session verrouillée par G1_SCENE_XML (mode compatibilité) : "
                "relance la session sans cette variable pour choisir la "
                "scène depuis l'interface")
        if self.action_state() != "idle":
            raise SceneBusyError(
                "action en cours (état : " + str(self.action_state()) +
                ") : changement de scène refusé")
        if self._scene_switching:
            raise SceneBusyError(
                "changement de scène déjà en cours")
        current_xml, current_source = scene_registry.current_scene_xml()
        if os.path.realpath(entry["xml"]) == os.path.realpath(current_xml):
            return {"ok": True, "unchanged": True, "scene": entry}
        previous_selection = scene_registry.load_scene_selection()
        self._scene_switching = True
        try:
            scene_registry.save_scene_selection(scene_id)
            if not self.scene_client.wait_for_service(timeout_sec=5.0):
                scene_registry.clear_scene_selection_if(previous_selection)
                raise SceneBackendError(
                    "backend MuJoCo sans support de changement de scène : "
                    "relance la session opérateur")
            from std_srvs.srv import Trigger
            future = self.scene_client.call_async(Trigger.Request())
            deadline = time.monotonic() + 30.0
            while not future.done():
                if time.monotonic() > deadline:
                    future.cancel()
                    scene_registry.clear_scene_selection_if(previous_selection)
                    raise SceneBackendError(
                        "timeout du backend pendant le chargement de la scène")
                time.sleep(0.2)
            response = future.result()
            if not response.success:
                scene_registry.clear_scene_selection_if(previous_selection)
                raise SelectionError(
                    "changement refusé par le backend : " + response.message)
            # V4.7 (lot 3) : nouvelle scène -> carte capteur remise à zéro.
            # Sans reset, les obstacles de la scène précédente restaient
            # dans la carte opérationnelle (blob fantôme mesuré sur F4
            # après un démarrage sur f10_mixte). Le buffer de frames est
            # purgé aussi : des frames de l'ancienne scène arrivent encore
            # quelques dixièmes de seconde après la bascule backend.
            with self._lock:
                self._frames.clear()
                self._order = []
                self._camera_tf_cache.clear()
                self._displayed_stamp_ns = None
                self._displayed_stamp_wall = None
            self._perception.reset()
            self.get_logger().info(
                "scène %s : carte de perception réinitialisée" % scene_id)
        finally:
            self._scene_switching = False
        return {"ok": True, "scene": entry}

    # -- business logic ---------------------------------------------------
    def handle_click(self, request):
        if self._scene_switching:
            raise SelectionError(
                "scene switch in progress: try again in a moment")
        stamp = request.get("stamp_ns")
        # V4.2: object selection on the map view — the point comes from the
        # REAL scene geometry (ground truth), not from a camera pixel. No
        # bare-floor ambiguity is possible, so the depth gate is skipped.
        point_map = request.get("point_map")
        if point_map:
            if not self.gt_debug:
                raise SelectionError(
                    "map-coordinate target selection is disabled "
                    "(gt_debug=false); use a live camera click")
            point = np.asarray([float(point_map[0]), float(point_map[1]),
                                float(point_map[2])
                                if len(point_map) > 2 else 0.05])
            radius = float(request.get("radius",
                                       self.cfg["default_radius_m"]))
            if request.get("dry_run"):
                # V4.3: aperçu non destructif (proposition de zone depuis la
                # vue caméra) — ne pose PAS la sélection objet.
                return {
                    "ok": True,
                    "point_map": point.tolist(),
                    "radius": radius,
                    "image_stamp_ns": stamp,
                    "source": "map_geometry",
                    "dry_run": True,
                }
            with self._lock:
                self._selected = {
                    "point": point.tolist(),
                    "radius": radius,
                    "stamp_ns": stamp,
                }
            return {
                "ok": True,
                "point_map": self._selected["point"],
                "radius": radius,
                "image_stamp_ns": stamp,
                "source": "map_geometry",
            }
        x, y = float(request["x"]), float(request["y"])
        if stamp:
            stamp = int(stamp)
            with self._lock:
                frame = self._frames.get(stamp)
            if frame is None or "depth" not in frame or "tf" not in frame \
                    or "color" not in frame:
                raise SelectionError(
                    f"image {stamp} is not buffered (color+depth+tf missing)")
        else:
            stamp, frame = self.latest_displayed()
            if frame is None:
                raise SelectionError("no complete frame available yet")
        with self._lock:
            info = self._latest_camera_info
        if info is None:
            raise SelectionError("no CameraInfo received yet")
        depth_msg = frame["depth"]
        depth = np.frombuffer(depth_msg.data, dtype=np.float32).reshape(
            depth_msg.height, depth_msg.width)
        # EXPORT-FIX P1: ambiguous (silhouette/background mix) or bare-floor
        # clicks are rejected with an explicit reason instead of planning an
        # object scan around a phantom point (measured failure 2026-11-27:
        # click on bare floor 0.79 m from the object -> empty crop).
        k = np.asarray(info.k, dtype=np.float64)
        intrinsics = (k[0], k[4], k[2], k[5])
        grid_cfg = self.cfg.get("perception_grid", {})
        point, depth_value = click_point_from_depth(
            depth, x, y, intrinsics, frame["tf"],
            window=int(self.cfg["selection_window"]),
            z_min_m=float(grid_cfg.get("depth_min_m", 0.15)),
            z_max_m=float(grid_cfg.get("depth_max_m", 8.0)))
        radius = float(request.get("radius",
                                   self.cfg["default_radius_m"]))
        if request.get("dry_run"):
            # V4.3: aperçu non destructif (clic caméra -> point map) — la
            # profondeur est validée mais la sélection objet n'est PAS posée.
            return {
                "ok": True,
                "point_map": point.tolist(),
                "radius": radius,
                "image_stamp_ns": stamp,
                "depth_m": depth_value,
                "dry_run": True,
            }
        with self._lock:
            self._selected = {
                "point": point.tolist(),
                "radius": radius,
                "stamp_ns": stamp,
            }
        return {
            "ok": True,
            "point_map": self._selected["point"],
            "radius": radius,
            "image_stamp_ns": stamp,
            "depth_m": depth_value,
        }

    def _zone_frame(self, request):
        """Displayed frame + intrinsics for a zone request (shared helper)."""
        stamp = request.get("stamp_ns")
        if stamp:
            stamp = int(stamp)
            with self._lock:
                frame = self._frames.get(stamp)
            if frame is None or "depth" not in frame or "tf" not in frame \
                    or "color" not in frame:
                raise SelectionError(
                    f"image {stamp} is not buffered (color+depth+tf missing)")
        else:
            stamp, frame = self.latest_displayed()
            if frame is None:
                raise SelectionError("no complete frame available yet")
        with self._lock:
            info = self._latest_camera_info
        if info is None:
            raise SelectionError("no CameraInfo received yet")
        return stamp, frame, info

    def _zone_geometry(self, request):
        """rect (+poi) pixels -> ground polygon; no publishing, no motion."""
        rect = request.get("rect")
        if not rect or len(rect) != 4:
            raise ZoneSelectionError("rect must be [x0, y0, x1, y1]")
        stamp, frame, info = self._zone_frame(request)
        depth_msg = frame["depth"]
        depth = np.frombuffer(depth_msg.data, dtype=np.float32).reshape(
            depth_msg.height, depth_msg.width).astype(np.float64)
        k = np.asarray(info.k, dtype=np.float64)
        intrinsics = (k[0], k[4], k[2], k[5])
        plane = estimate_zone_ground_plane(depth, intrinsics, frame["tf"])
        result = project_rectangle_to_map(
            rect, depth, intrinsics, frame["tf"], plane=plane)
        response = {
            "polygon_map": [[round(float(v), 4) for v in point]
                            for point in result["polygon"]],
            "size_xy_m": [round(v, 3) for v in result["size_xy_m"]],
            "image_stamp_ns": stamp,
        }
        poi = request.get("poi")
        if poi:
            poi_point, _ = point_of_interest_map(
                float(poi[0]), float(poi[1]), depth, intrinsics, frame["tf"],
                plane=plane)
            response["poi_map"] = [round(float(v), 4) for v in poi_point]
        return response, result, plane

    def handle_zone_preview(self, request):
        """Live footprint while dragging: same geometry, no publication."""
        response, _result, _plane = self._zone_geometry(request)
        response["ok"] = True
        return response

    # -- V4-G: sub-region extraction of a FINISHED reconstruction ----------
    def handle_extract(self, request):
        """Extract a sub-region from a finished reconstruction (workflow 2).

        Selection input: either a map-frame polygon [[x, y], ...]
        (offline, no ROS frame needed) or the same image rect as /zone
        (live session: rect pixels -> ground polygon via _zone_geometry).
        The source is the primary mesh of the requested run_id or of the
        newest SUCCESSFUL reconstruction; a failed or unverifiable source
        is refused (never extracted from an unknown state). Non
        destructive: the source mesh is never modified.
        """
        from g1_recon.recon_result import (
            RECONSTRUCTIONS_BASE, delivery_error, latest_result,
            read_result, verify_result,
        )
        from g1_recon.mesh_extract import extract_region

        run_id = request.get("run_id")
        if run_id:
            result = read_result(Path(RECONSTRUCTIONS_BASE) / run_id)
            if result is None:
                raise SelectionError(
                    f"run inconnu ou sans manifeste : {run_id}")
            if not result.get("success") or not result.get("primary_mesh"):
                raise ZoneSelectionError(
                    f"extraction refusée : la reconstruction {run_id} a "
                    "échoué ou n'a pas de maillage primaire")
        else:
            result = latest_result()
            reason = delivery_error(result)
            if reason is not None:
                raise ZoneSelectionError(
                    f"extraction impossible : {reason}")
            run_id = result["run_id"]
        if not verify_result(result):
            raise ZoneSelectionError(
                f"le maillage primaire de {run_id} ne correspond plus au "
                "sha256 du manifeste ; extraction refusée")
        primary = result["primary_mesh"]["path"]

        polygon = request.get("polygon")
        if polygon:
            polygon = [[float(p[0]), float(p[1])] for p in polygon]
            if len(polygon) < 3:
                raise SelectionError(
                    "le polygone nécessite au moins 3 sommets xy")
        else:
            polygon = self._zone_geometry(request)[0]["polygon_map"]

        mode = request.get("mode", "centroid")
        if mode not in ("centroid", "strict"):
            raise SelectionError(f"unknown extraction mode: {mode}")
        margin_m = float(request.get("margin_m", 0.0))
        if margin_m < 0:
            raise SelectionError("la marge de contexte doit être >= 0")
        zmin = request.get("zmin")
        zmax = request.get("zmax")
        try:
            # A3: optional texture of the extraction (sub-region only —
            # small mesh, baker budget respected). The bag of the source
            # run is resolved from the manifest meta (never guessed); an
            # unavailable bag yields an honest skipped status, the
            # extraction itself is still delivered.
            texture_bag = None
            if request.get("texture"):
                meta = result.get("meta") or {}
                bag_path = meta.get("bag")
                if bag_path and Path(bag_path).is_dir():
                    texture_bag = Path(bag_path)
            manifest = extract_region(
                primary, polygon, zmin=zmin, zmax=zmax, mode=mode,
                margin_m=margin_m, run_id=run_id, texture_bag=texture_bag)
        except ValueError as error:
            raise SelectionError(str(error)) from error
        manifest["download"] = (
            f"/mesh/extract?run={run_id}"
            f"&selection_id={manifest['selection_id']}")
        return manifest

    # -- V4.2: top-down console map + pure feasibility validation -----------
    def environment_map(self):
        """Real geometry of the active scene for the orthographic view."""
        from g1_recon.environment_map import (
            CAM_HEIGHT_M, CAM_PITCH_RAD, CAM_VFOV_DEG,
            LANE_OVERLAP, camera_ground_footprint, lane_spacing_m,
            map_bounds,
        )
        from g1_recon.safety_geometry import (
            CLEARANCE_M, ROBOT_RADIUS_M, SAFETY_MARGIN_M)
        if self.gt_debug:
            from g1_recon import scene_registry
            from g1_recon.environment_map import scene_objects
            xml, source = scene_registry.current_scene_xml()
            current_id = scene_registry.id_for_xml(xml)
            entry = scene_registry.scene_by_id(current_id) \
                if current_id else None
            objects, target, has_gt = scene_objects(xml, gt_debug=True)
            scene = {
                "id": current_id,
                "name": entry["name"] if entry else str(xml),
                "locked": bool(os.environ.get("G1_SCENE_XML")),
                "source": source,
            }
        else:
            objects, target, has_gt = [], None, False
            scene = {
                "id": None,
                "name": "RGB-D sensor map",
                "locked": False,
                "source": "rgbd",
            }
        far_plane = self._far_plane()
        d_near, d_far, half_width = camera_ground_footprint(
            CAM_HEIGHT_M, CAM_PITCH_RAD, CAM_VFOV_DEG, far_plane)
        with self._lock:
            robot_pose = self._robot_pose
            pelvis_xyz = self._pelvis_position_xyz_map
        from g1_recon.perception import heading_endpoint_xy
        # V4.3: horloge = stamp de la dernière frame affichée (temps de simu,
        # même référence que les stamps de la grille).
        stamp, _frame = self.latest_displayed()
        now_s = (stamp / 1e9) if stamp else None
        perception = self._perception.status(now_s) if now_s is not None else {
            "source": "indisponible", "fresh": False, "frames_seen": 0,
            "frames_ingested": 0, "frames_rejected_move": 0,
            "last_error": None, "diagnostics": None, "map": None}
        return {
            "scene": scene,
            # V4.3: la carte OPÉRATIONNELLE est perception["map"] (capteurs).
            # objects/target ci-dessous = ground truth MuJoCo, reléguée au
            # rôle de RÉFÉRENCE étiquetée (tests/diagnostic) — le frontend ne
            # la dessine que sur demande explicite.
            "perception": perception,
            "perception_pipeline": self.perception_pipeline_status(),
            "reference": {
                "label": "référence MuJoCo (tests, jamais la carte "
                         "opérationnelle)",
                "has_ground_truth": has_gt,
                "objects": objects,
                "target": target,
            },
            "has_ground_truth": has_gt,
            "objects": objects,
            "target": target,
            "robot_pose": (None if robot_pose is None else
                           [round(float(v), 4) for v in robot_pose]),
            "pelvis_position_xyz_map": (
                None if pelvis_xyz is None else
                [round(float(v), 4) for v in pelvis_xyz]),
            "robot_heading_xy": (
                None if robot_pose is None else
                [round(float(v), 4) for v in
                 heading_endpoint_xy(robot_pose)]),
            "far_plane_m": far_plane,
            "camera": {
                "height_m": CAM_HEIGHT_M,
                "pitch_rad": CAM_PITCH_RAD,
                "vfov_deg": CAM_VFOV_DEG,
                "footprint": {"d_near_m": round(d_near, 4),
                              "d_far_m": round(d_far, 4),
                              "half_width_m": round(half_width, 4)},
            },
            "clearance_m": round(CLEARANCE_M, 4),
            "robot_radius_m": round(ROBOT_RADIUS_M, 4),
            "safety_margin_m": round(SAFETY_MARGIN_M, 4),
            "lane_overlap": LANE_OVERLAP,
            "lane_spacing_m": round(lane_spacing_m(half_width, LANE_OVERLAP), 4),
            "min_zone_m": 1.0,
            "max_zone_m": 6.0,
            "bounds": map_bounds(objects),
        }

    def _planning_obstacles(self):
        """Obstacle source for plans; ground truth is opt-in diagnostics only.

        Contrat identique [(x, y, r_physique)] ; la marge 0,42 m reste
        appliquée par plan_zone_follow. Without a live sensor map, the
        normal execution path returns no usable map and fails closed.
        """
        stamp, _frame = self.latest_displayed()
        now_s = (stamp / 1e9) if stamp else 0.0
        if self._perception.ready(now_s):
            return self._perception.obstacles(now_s), "capteurs_rgbd"
        if self.gt_debug:
            from g1_recon.zone_follow import obstacle_provider
            return obstacle_provider(gt_debug=True), "ground_truth_fallback"
        return [], "perception_unavailable"

    def _safety_gate(self, plan_result):
        """V4.3: l'inconnu n'est jamais libre — gate sur les allées planifiées.

        Retourne (ok, payload). Si un waypoint traverse une zone jamais
        observée (dégagement 0,77 m = 0,35 corps + 0,42 m), la sécurité
        n'est pas établie : le lancement est refusé avec un message clair.
        """
        source = plan_result.get("obstacle_source")
        if source == "perception_unavailable":
            return False, {
                "ok": False,
                "code": "perception_unavailable",
                "message": (
                    "Scan refused: no sufficiently fresh RGB-D occupancy "
                    "map is available; unknown space is not free."),
            }
        if source != "capteurs_rgbd":
            return True, None
        waypoints = [wp[:2] for lane in (plan_result.get("lanes") or [])
                     for wp in lane]
        if not waypoints:
            return True, None
        from g1_recon.environment_map import CLEARANCE_M
        report = self._perception.safety_report(waypoints, CLEARANCE_M)
        if report["ok"]:
            return True, None
        return False, {
            "ok": False, "code": "safety_unverified",
            # la traçabilité de la source survit au refus du gate
            "obstacle_source": plan_result.get("obstacle_source"),
            "message": "Safety not established: part of the route "
                       "crosses an area never observed by the sensors. "
                       "First move the robot (keyboard keys) to map it, "
                       "or draw the zone over the known part of the map.",
            "unknown_waypoints": report["unknown_waypoints"],
        }

    def handle_zone_validate(self, request):
        """Pure feasibility check: polygon (or legacy pixel rect) -> plan.

        Reuses plan_zone_follow (marge 0,42 m). No publication, no motion,
        no zone state change — the operator sees the outcome BEFORE launch.
        """
        obstacles, obstacle_source = self._planning_obstacles()
        # Défaut V4.8 : "adaptive" (multi-stratégies + scan partiel) — un
        # échec d'un parcours candidat ne refuse plus la zone entière.
        # "optimized" (P3) et "reference" (P0) restent disponibles via
        # G1_ZONE_STRATEGY=optimized|reference.
        strategy = os.environ.get("G1_ZONE_STRATEGY", "adaptive")
        polygon = request.get("polygon_map")
        if polygon:
            from g1_recon.environment_map import validate_zone
            start = request.get("start_pose")
            effective_poi_map = (request.get("poi_map") or None)
            result = validate_zone(
                [[float(p[0]), float(p[1])] for p in polygon],
                self._far_plane(),
                poi_xy=effective_poi_map,
                obstacles=obstacles,
                start_pose=(start if start else
                            (self._robot_pose_snapshot() or None)),
                strategy=strategy,
                partial=request.get("partial"))
        else:
            # legacy pixel rect (perspective image) -> same pure validation
            response, result_zone, _plane = self._zone_geometry(request)
            from g1_recon.environment_map import validate_zone
            effective_poi_map = (response["poi_map"]
                                 if "poi_map" in response else None)
            result = validate_zone(
                [[float(p[0]), float(p[1])] for p in result_zone["polygon"]],
                self._far_plane(), poi_xy=effective_poi_map,
                obstacles=obstacles, strategy=strategy,
                partial=request.get("partial"))
        if effective_poi_map:
            # le POI effectif (requête OU dérivé de la sélection image) est
            # exposé : le frontend l'affiche et la preview vérifie l'anneau
            # avec exactement la même valeur que le lancement
            result["poi_map"] = [round(float(effective_poi_map[0]), 4),
                                 round(float(effective_poi_map[1]), 4), 0.0]
        result["obstacle_source"] = obstacle_source
        if result.get("strategy") == "adaptive":
            # V4.8 : le plan adaptatif est déjà ENTIÈREMENT vérifié par
            # plan_zone_adaptive (orientations × ordres, repositionnement
            # de départ, réduction de segments, retour) — mêmes cercles et
            # mêmes règles que le lancement. Aucune re-vérification
            # partielle ici : c'est elle qui créait des divergences
            # preview/lancement (V4.7). Le plan est stocké pour /zone.
            if result.get("ok"):
                result["plan_id"] = self._store_zone_plan(
                    result, obstacles, obstacle_source, effective_poi_map)
        else:
            # C2: mêmes détours que le lancement (contrat identique) — la
            # prévisualisation montre le parcours réellement exécutable ; un
            # avertissement n'apparaît que si un détour est impossible.
            try:
                from g1_recon.safety_geometry import CLEARANCE_M
                from g1_recon.zone_traj_opt import repair_lanes, route_safety
                # cercles depuis la surface, convention unifiée
                # V4.7 : même géométrie que les planificateurs et que les
                # cercles dessinés à l'opérateur (clearance_m).
                circles = [(x, y, r + CLEARANCE_M)
                           for x, y, r in obstacles]
                start = request.get("start_pose") or self._robot_pose_snapshot()
                lanes = result.get("lanes") or []
                lanes, detours, unrepaired = repair_lanes(
                    [[tuple(wp) for wp in lane] for lane in lanes], circles,
                    start_xy=(start[0], start[1]) if start else None)
                flat_wps = [wp for lane in lanes for wp in lane]
                unsafe = route_safety([wp[:2] for wp in flat_wps], circles)
                # anneau POI + retour : mêmes cercles, même exigence et MÊME
                # source de POI que le lancement (poi_map de la requête OU poi
                # dérivé de la sélection image) — sans quoi une sélection rect
                # + POI pixel passait verte en preview et était refusée au
                # lancement (divergence mesurée, mission V4.7 lot 2).
                if effective_poi_map and flat_wps:
                    from g1_recon.zone_traj_opt import repair_route
                    from g1_recon.zone_route import ring_waypoints
                    poi_xy = (float(effective_poi_map[0]),
                              float(effective_poi_map[1]))
                    tail = list(flat_wps[-1:]) + list(ring_waypoints(poi_xy)) + \
                        [((float(start[0]), float(start[1]), 0.0)
                          if start else flat_wps[-1])]
                    _tail, _dt, tail_unrep = repair_route(tail, circles)
                    unsafe = unsafe + route_safety(tail, circles)
                    unrepaired += tail_unrep
                if unrepaired or unsafe:
                    # Lot 2 V4.7 : un parcours refusé au lancement est refusé
                    # DÈS la prévisualisation (mêmes cercles, mêmes règles) —
                    # l'ancien « ok=True + avertissement » laissait l'opérateur
                    # lancer un scan déjà condamné.
                    result["ok"] = False
                    result["code"] = "unsafe_route"
                    result["message"] = (
                        "Route refused: a link between two waypoints "
                        f"cannot be detoured safely ({CLEARANCE_M:.2f} m "
                        "clearance). "
                        "Widen or move the selection.")
                    result["unsafe_transitions"] = len(unsafe) + unrepaired
                    return result
                if detours:
                    result["detour_points"] = detours
                    result["warning"] = (result.get("warning") or "") + (
                        f" {detours} safe detour(s) will be inserted around "
                        "the obstacles.")
                result["lanes"] = [[list(wp) for wp in lane] for lane in lanes]
            except (KeyError, TypeError):
                pass
        if obstacle_source == "ground_truth_fallback" and result.get("ok"):
            result["warning"] = (result.get("warning") or "") + (
                "Cartographie capteur indisponible : obstacles issus de "
                "la ground truth (simulation uniquement).")
        gate_ok, gate_payload = self._safety_gate(result)
        if not gate_ok:
            return gate_payload
        return result

    # -- lot 7 V4.8 : plan préparé réutilisable ----------------------------
    ZONE_PLAN_POSE_TOLERANCE_M = 0.05
    ZONE_PLAN_MAX_STORED = 8

    def _store_zone_plan(self, result, obstacles, obstacle_source, poi_map):
        """Stocke le plan adaptatif validé par /zone/validate pour /zone.

        Lot 7 V4.8 : la solution préparée est celle qui sera exécutée —
        /zone reprend ce plan (identifié par plan_id), revérifie la scène,
        la pose et la sécurité, puis l'exécute sans recalcul.
        """
        plan_id = "zp_%d" % time.time_ns()
        scene_xml = None
        if self.gt_debug:
            from g1_recon import scene_registry
            scene_xml, _src = scene_registry.current_scene_xml()
        self._zone_plans[plan_id] = {
            "plan_id": plan_id,
            "created": time.time(),
            "scene_xml": scene_xml,
            "obstacles": [(float(o[0]), float(o[1]), float(o[2]))
                          for o in obstacles],
            "obstacle_source": obstacle_source,
            "poi_map": (None if poi_map is None
                        else [float(poi_map[0]), float(poi_map[1])]),
            "start_pose": self._robot_pose_snapshot(),
            "plan": result,
        }
        while len(self._zone_plans) > self.ZONE_PLAN_MAX_STORED:
            oldest = min(self._zone_plans,
                         key=lambda k: self._zone_plans[k]["created"])
            del self._zone_plans[oldest]
        return plan_id

    def _launch_stored_plan(self, plan_id):
        """Exécute EXACTEMENT le plan préparé par /zone/validate (lot 7).

        Vérifications avant tout mouvement : scène inchangée, pose du robot
        compatible, sécurité revérifiée avec les obstacles ACTUELS. Si un
        élément a changé, le plan est invalidé et la préparation est
        redemandée — un plan obsolète n'est jamais exécuté.
        """
        from g1_recon.safety_geometry import CLEARANCE_M
        from g1_recon.zone_traj_opt import route_safety
        plan = self._zone_plans.get(plan_id)
        if plan is None:
            raise ZoneSelectionError(
                "plan de scan inconnu ou expiré : préparez à nouveau le "
                "scan (bouton « Préparer le scan »)")
        if self.gt_debug:
            from g1_recon import scene_registry
            xml, _src = scene_registry.current_scene_xml()
            if xml != plan["scene_xml"]:
                self._zone_plans.pop(plan_id, None)
                raise ZoneSelectionError(
                    "la scène a changé depuis la préparation du scan : le "
                    "plan est invalidé, préparez à nouveau le scan")
        stored = plan["plan"]
        if not stored.get("ok"):
            self._zone_plans.pop(plan_id, None)
            raise ZoneSelectionError(
                "the prepared plan is no longer valid: prepare the "
                "scan again")
        pose = self._robot_pose_snapshot()
        if pose is not None and plan["start_pose"] is not None:
            drift = math.hypot(pose[0] - plan["start_pose"][0],
                               pose[1] - plan["start_pose"][1])
            if drift > self.ZONE_PLAN_POSE_TOLERANCE_M:
                self._zone_plans.pop(plan_id, None)
                raise ZoneSelectionError(
                    "the robot pose changed since the plan was prepared "
                    f"({drift:.2f} m > "
                    f"{self.ZONE_PLAN_POSE_TOLERANCE_M:.2f} m): the plan "
                    "is invalidated, prepare the scan again")
        # sécurité : la route COMPLÈTE du plan est revérifiée avec les
        # obstacles actuels (carte capteur fraîche), jamais contournée
        obstacles, obstacle_source = self._planning_obstacles()
        circles = [(x, y, r + CLEARANCE_M)
                   for x, y, r in obstacles]
        lanes = [[tuple(wp) for wp in lane] for lane in stored["lanes"]]
        if stored.get("reposition"):
            lanes = [[tuple(wp) for wp in stored["reposition"]["lane"]]] \
                + lanes
        ring = ([tuple(wp) for wp in stored["ring_waypoints"]]
                if stored.get("ring_waypoints") else None)
        ret = ([tuple(wp) for wp in stored["return_lane"]]
               if stored.get("return_lane") else None)
        chain = []
        if pose is not None:
            chain.append((float(pose[0]), float(pose[1]),
                          float(pose[2]) if len(pose) > 2 else 0.0))
        for lane in lanes:
            chain.extend(lane)
        if ring:
            chain.extend(ring)
        if ret:
            chain.extend(ret)
        unsafe = route_safety([(p[0], p[1]) for p in chain],
                              circles) if chain else []
        if unsafe:
            self._zone_plans.pop(plan_id, None)
            raise ZoneSelectionError(
                "la carte a changé depuis la préparation : "
                f"{len(unsafe)} liaison(s) du plan ne sont plus sûres. "
                "Préparez à nouveau le scan.")
        # gate capteurs (cellules inconnues) : mêmes règles que la preview
        if obstacle_source == "capteurs_rgbd":
            probe = {"obstacle_source": obstacle_source, "lanes": lanes}
            gate_ok, _payload = self._safety_gate(probe)
            if not gate_ok:
                self._zone_plans.pop(plan_id, None)
                raise ZoneSelectionError(
                    "Sécurité non garantie : une partie du parcours "
                    "traverse une zone jamais observée par les capteurs "
                    "(carte modifiée depuis la préparation). Préparez à "
                    "nouveau le scan.")
        poi_map = plan["poi_map"]
        polygon3 = np.column_stack(
            [np.asarray(stored["polygon_map"], dtype=np.float64),
             np.zeros(len(stored["polygon_map"]))])
        polygon_msg = PolygonStamped()
        polygon_msg.header.frame_id = "map"
        polygon_msg.header.stamp = self.get_clock().now().to_msg()
        for point in polygon3:
            vertex = Point32()
            vertex.x = float(point[0])
            vertex.y = float(point[1])
            vertex.z = float(point[2])
            polygon_msg.polygon.points.append(vertex)
        self.zone_pub.publish(polygon_msg)
        if poi_map:
            poi_msg = PointStamped()
            poi_msg.header.frame_id = "map"
            poi_msg.header.stamp = polygon_msg.header.stamp
            poi_msg.point.x = float(poi_map[0])
            poi_msg.point.y = float(poi_map[1])
            poi_msg.point.z = 0.0
            self.poi_pub.publish(poi_msg)
        # coupe-circuit historique : G1_ZONE_FOLLOW=0 = publication seule
        # (tests, diagnostic) — aucun armement, aucun mouvement.
        follow_enabled = os.environ.get("G1_ZONE_FOLLOW", "1") != "0"
        if follow_enabled:
            self._zone_lanes = lanes
            self._zone_lane_count = len(stored["lanes"])
            with self._lock:
                self._zone_active = True
            cov = stored.get("coverage") or {}
            self._set_zone_state(
                "planification",
                f"{self._zone_lane_count} lane(s), "
                f"{stored.get('waypoints_total', 0)} points"
                + (f", partial scan {round(100 * cov.get('ratio', 0.0))} %"
                   if cov.get("ratio", 1.0) < 0.999 else ""))
            self._zone_plans.pop(plan_id, None)  # un plan s'exécute une fois
            threading.Thread(
                target=self._zone_follow_job,
                args=(polygon3, poi_map,
                      {"lanes": lanes, "ring": ring, "return": ret}),
                daemon=True).start()
        cov = stored.get("coverage") or {}
        response = {
            "ok": True,
            "polygon_map": [[round(float(v), 4) for v in point]
                            for point in polygon3],
            "size_xy_m": self._polygon_size_xy(stored["polygon_map"]),
            "image_stamp_ns": None,
            "obstacle_source": obstacle_source,
            "plan_id": plan_id,
            "strategy": "adaptive",
            "lane_count": stored.get("lane_count"),
            "waypoints_total": stored.get("waypoints_total"),
            "path_length_m": stored.get("path_length_m"),
            "coverage": cov,
            "partial": stored.get("partial", False),
            "message": stored.get("message"),
            "follow": ({
                "lanes": self._zone_lane_count,
                "waypoints": stored.get("waypoints_total", 0),
            } if follow_enabled else None),
        }
        return response

    def _polygon_size_xy(self, polygon_map):
        from g1_recon.environment_map import polygon_size_m
        side_min, side_max = polygon_size_m(
            np.asarray([[float(p[0]), float(p[1])]
                        for p in polygon_map]))
        return [round(float(side_min), 3), round(float(side_max), 3)]

    def _robot_pose_snapshot(self):
        with self._lock:
            return None if self._robot_pose is None \
                else tuple(self._robot_pose)

    def handle_selection_propose(self, request):
        """Automatic scan-zone proposal around an object or a point.

        Real geometry in, real planner out: the proposal is grown until the
        EXISTING planner accepts it (marge 0,42 m) — or honestly reported
        as infeasible. Nothing moves.
        """
        name = request.get("object_name")
        if name and not self.gt_debug:
            raise SelectionError(
                "named scene objects are disabled (gt_debug=false); select "
                "the object from the live camera instead")
        from g1_recon.environment_map import (
            footprint_radius, propose_zone_around,
        )
        objects, target, has_gt = [], None, False
        if self.gt_debug:
            from g1_recon import scene_registry
            from g1_recon.environment_map import scene_objects
            xml, _source = scene_registry.current_scene_xml()
            objects, target, has_gt = scene_objects(xml, gt_debug=True)
        obj = None
        if name:
            obj = next((o for o in objects if o["name"] == name), None)
            if obj is None:
                raise SelectionError(f"unknown object: {name}")
        xy = request.get("point_map")
        is_camera_click = xy is not None
        if obj is not None:
            x, y = obj["center_xy_m"]
        elif xy:
            x, y = float(xy[0]), float(xy[1])
        elif target is not None:
            obj = target
            x, y = target["center_xy_m"]
        else:
            raise SelectionError(
                "aucune géométrie connue pour proposer une zone : "
                "tracez la zone manuellement")
        radius = footprint_radius(obj) if obj else 0.2
        # V4.3: mêmes obstacles que la validation (capteurs sinon GT).
        obstacles, obstacle_source = self._planning_obstacles()
        if obstacle_source == "perception_unavailable":
            raise SelectionError(
                "zone proposal refused: live RGB-D occupancy map is "
                "unavailable; unknown space is not free")
        proposal = propose_zone_around(
            x, y, obj=obj, obstacles=obstacles,
            far_plane_m=self._far_plane(),
            default_side_m=(
                self.cfg.get("default_zone_side_m", 1.5)
                if is_camera_click else None))
        proposal["obstacle_source"] = obstacle_source
        proposal["object"] = (None if obj is None else
                              {"name": obj["name"], "role": obj["role"],
                               "footprint_radius_m": round(radius, 4)})
        proposal["has_ground_truth"] = has_gt
        return proposal

    def handle_zone(self, request):
        """Mission 9 + V4.2: rectangle image OU polygone map -> parcours.

        rect is [x0, y0, x1, y1] in image pixels; polygon_map is a map-frame
        [[x, y], ...] polygon (top-down console selection). The ground plane
        comes from RANSAC on the displayed depth with the TF at the displayed
        stamp (rect path only). Publishes /zone_selection and, when present,
        /zone_point_of_interest. A valid zone starts the lane traversal (T2)
        unless a zone is already running or an object scan.
        """
        if self._scene_switching:
            raise SelectionError(
                "scene switch in progress: try again in a moment")
        with self._lock:
            zone_active = self._zone_active
        if zone_active:
            raise ZoneSelectionError(
                "a zone route is already in progress (state: "
                f"{self.zone_state()['state']}); wait for 'done' or "
                "take manual control with the keyboard keys")
        if self.action_state() == "scanning":
            raise ZoneSelectionError(
                "an object scan is in progress; wait for it to finish or "
                "press Stop before drawing a zone")
        # Lot 7 V4.8 : lancement d'un plan préparé par /zone/validate —
        # la solution préparée est celle qui sera exécutée (aucun recalcul).
        if request.get("plan_id"):
            return self._launch_stored_plan(request["plan_id"])
        polygon_map = request.get("polygon_map")
        if polygon_map:
            # V4.2: selection drawn directly on the map view — no pixel
            # projection needed. Same size limits as the rect path.
            from g1_recon.environment_map import (
                friendly_plan_error, polygon_size_m,
            )
            from g1_recon.zone_selection import (
                MAX_ZONE_SIZE_M, MIN_ZONE_SIZE_M,
            )
            polygon = np.asarray(
                [[float(p[0]), float(p[1])] for p in polygon_map],
                dtype=np.float64)
            if polygon.shape[0] < 3:
                raise ZoneSelectionError(
                    "the selection needs at least 3 vertices")
            side_min, side_max = polygon_size_m(polygon)
            if side_min < MIN_ZONE_SIZE_M:
                raise ZoneSelectionError(
                    f"Zone too small: side {side_min:.2f} m, minimum "
                    f"{MIN_ZONE_SIZE_M:.1f} m. Widen the selection.")
            if side_max > MAX_ZONE_SIZE_M:
                raise ZoneSelectionError(
                    f"Zone too large: side {side_max:.2f} m, maximum "
                    f"{MAX_ZONE_SIZE_M:.1f} m. Reduce the selection.")
            polygon3 = np.column_stack([polygon, np.zeros(len(polygon))])
            response = {
                "polygon_map": [[round(float(v), 4) for v in point]
                                for point in polygon3],
                "size_xy_m": [round(float(side_min), 3),
                              round(float(side_max), 3)],
                "image_stamp_ns": None,
            }
            result = {"polygon": polygon3}
        else:
            response, result, _plane = self._zone_geometry(request)
        # T2: plan the lane traversal NOW (synchronous, fast, pure geometry)
        # so a refused clip never publishes nor moves the robot; execution
        # (bag, driving, reconstruction) runs in the background after the
        # publication below. Cut-out G1_ZONE_FOLLOW=0 restores the
        # publication-only behaviour (tests).
        follow = None
        if os.environ.get("G1_ZONE_FOLLOW", "1") != "0":
            from g1_recon.zone_follow import plan_zone_follow, split_lanes

            if "poi_map" not in response and request.get("poi_map"):
                # V4.2 map-polygon path: POI given directly in map coords.
                response["poi_map"] = [round(float(request["poi_map"][0]), 4),
                                       round(float(request["poi_map"][1]), 4),
                                       0.0]
            poi_xy = (response["poi_map"][:2]
                      if "poi_map" in response else None)
            # V4.3: mêmes obstacles que la validation (capteurs sinon GT
            # étiquetée) + gate inconnu AVANT tout mouvement.
            obstacles, obstacle_source = self._planning_obstacles()
            # Défaut V4.8 : "adaptive" (multi-stratégies + scan partiel) —
            # même défaut que /zone/validate pour éviter toute divergence
            # preview/lancement. P3 ("optimized") et P0 ("reference") restent
            # disponibles via G1_ZONE_STRATEGY.
            strategy = os.environ.get("G1_ZONE_STRATEGY", "adaptive")
            start_snap = self._robot_pose_snapshot()
            if strategy == "adaptive":
                # V4.8 : générateur adaptatif — mêmes règles, mêmes cercles
                # et même contrat que validate_zone strategy="adaptive".
                from g1_recon.environment_map import friendly_plan_error
                from g1_recon.zone_follow import (
                    CAM_HEIGHT_M as _ZF_CAM_H,
                    CAM_PITCH_RAD as _ZF_CAM_P,
                    CAM_VFOV_DEG as _ZF_CAM_F,
                )
                from g1_recon.zone_adaptive import plan_zone_adaptive
                adaptive = plan_zone_adaptive(
                    result["polygon"], _ZF_CAM_H, _ZF_CAM_P, _ZF_CAM_F,
                    far_plane_m=self._far_plane(),
                    obstacles=obstacles, poi_xy=poi_xy,
                    start_pose=(start_snap or None))
                if not adaptive.get("ok"):
                    raise ZoneSelectionError(adaptive.get(
                        "message", "no feasible route"))
                split = [[tuple(wp) for wp in lane]
                         for lane in adaptive["lanes"]]
                follow_info = {"waypoints_total":
                               adaptive["waypoints_total"]}
                response["adaptive_coverage"] = adaptive.get("coverage")
                response["partial"] = adaptive.get("partial", False)
            elif strategy == "optimized":
                # P3 : orientation adaptative + détours vérifiés ; mêmes
                # règles et mêmes cercles que la prévisualisation (contrat
                # validate_zone strategy="optimized").
                from g1_recon.environment_map import friendly_plan_error
                from g1_recon.zone_follow import (
                    CAM_HEIGHT_M as _ZF_CAM_H,
                    CAM_PITCH_RAD as _ZF_CAM_P,
                    CAM_VFOV_DEG as _ZF_CAM_F,
                )
                from g1_recon.zone_traj_opt import plan_zone_route_optimized
                try:
                    _route, opt_info = plan_zone_route_optimized(
                        result["polygon"], _ZF_CAM_H, _ZF_CAM_P, _ZF_CAM_F,
                        far_plane_m=self._far_plane(),
                        obstacles=obstacles, poi_xy=poi_xy,
                        start_pose=(start_snap or None))
                except ValueError as error:
                    code, message = friendly_plan_error(error)
                    raise ZoneSelectionError(message) from error
                split = [[tuple(wp) for wp in lane]
                         for lane in opt_info["lanes"]]
                follow_info = {"waypoints_total":
                               sum(len(lane) for lane in split)}
            else:
                try:
                    lanes, follow_info = plan_zone_follow(
                        result["polygon"], self._far_plane(), poi_xy=poi_xy,
                        obstacles=obstacles)
                except ValueError as error:
                    # V4.2: operator-facing translation, never a fake success.
                    code, message = friendly_plan_error(error)
                    raise ZoneSelectionError(message) from error
                # split_lanes AVANT le gate : _safety_gate attend des allées
                # imbriquées (le même contrat que validate_zone) ; les lanes
                # plates de plan_zone_follow feraient de chaque waypoint une
                # « allée » et de chaque float un waypoint (TypeError mesuré
                # 2026-11-28 : lancement d'une zone acceptée en prévisualisation).
                split = split_lanes(lanes, follow_info["lane_spacing_m"])
            # C2 (mission trajectoires) : les transitions entre waypoints ne
            # sont plus traversées en silence — chaque segment droit entre
            # waypoints consécutifs est vérifié contre les cercles de
            # dégagement (0,77 m) des obstacles utilisés par le plan. Le
            # gate capteurs (inconnu) reste en place au-dessus.
            from g1_recon.safety_geometry import CLEARANCE_M
            from g1_recon.zone_traj_opt import repair_lanes, route_safety
            # cercles depuis la surface, convention unifiée
            # V4.7 : même géométrie que les planificateurs et que les
            # cercles dessinés à l'opérateur (clearance_m).
            circles = [(x, y, r + CLEARANCE_M)
                       for x, y, r in obstacles]
            # C2 : toute liaison droite traversant un cercle de dégagement
            # reçoit un détour vérifié (arc hors clearance) ; le lancement
            # n'est refusé que si un détour est impossible (extrémité déjà
            # dans un cercle, ex. obstacle collé au POI).
            start_snap = self._robot_pose_snapshot()
            split, detours, unrepaired = repair_lanes(
                split, circles,
                start_xy=(start_snap[0], start_snap[1])
                if start_snap else None)
            flat_wps = [wp for lane in split for wp in lane]
            unsafe_idx = route_safety(flat_wps, circles)
            # anneau POI + retour : même exigence, mêmes cercles
            tail_unsafe = 0
            if "poi_map" in response:
                from g1_recon.zone_route import ring_waypoints
                tail = list(flat_wps[-1:]) + ring_waypoints(poi_xy) + \
                    [((start_snap[0], start_snap[1], 0.0)
                      if start_snap else flat_wps[-1])]
                from g1_recon.zone_traj_opt import repair_route
                tail, _dt, tail_unrep = repair_route(tail, circles)
                tail_unsafe = len(route_safety(tail, circles)) + tail_unrep
            if unsafe_idx or tail_unsafe:
                raise ZoneSelectionError(
                    "Route refused: a link between two waypoints "
                    f"cannot be detoured safely ({CLEARANCE_M:.2f} m "
                    "clearance). "
                    "Widen or move the selection.")
            response["detour_points"] = detours
            if obstacle_source == "capteurs_rgbd":
                probe = {"obstacle_source": obstacle_source,
                         "lanes": split}
                gate_ok, _payload = self._safety_gate(probe)
                if not gate_ok:
                    raise ZoneSelectionError(
                        "Sécurité non garantie : une partie du parcours "
                        "traverse une zone jamais observée par les capteurs. "
                        "Déplacez d'abord le robot (ZQSD) pour cartographier, "
                        "ou tracez la zone dans la partie connue de la carte.")
            response["obstacle_source"] = obstacle_source
            self._zone_lanes = split
            self._zone_lane_count = len(self._zone_lanes)
            with self._lock:
                self._zone_active = True
            self._set_zone_state("planification",
                                 f"{self._zone_lane_count} lanes, "
                                 f"{len(flat_wps)} points"
                                 + (f", {detours} detour(s)"
                                    if detours else ""))
            follow = (result["polygon"], poi_xy)
        stamp = response["image_stamp_ns"]
        polygon_msg = PolygonStamped()
        polygon_msg.header.frame_id = "map"
        polygon_msg.header.stamp = self.get_clock().now().to_msg()
        for point in result["polygon"]:
            # Polygon.points is Point32[] in Humble: append Point32 values
            # (a Point64 'Point' crashes the rosidl converter, measured
            # 2026-11-26, and rclpy sequences have no .add()).
            vertex = Point32()
            vertex.x = float(point[0])
            vertex.y = float(point[1])
            vertex.z = float(point[2])
            polygon_msg.polygon.points.append(vertex)
        self.zone_pub.publish(polygon_msg)
        response["ok"] = True
        if "poi_map" in response:
            poi_point = response["poi_map"]
            poi_msg = PointStamped()
            poi_msg.header.frame_id = "map"
            poi_msg.header.stamp = polygon_msg.header.stamp
            poi_msg.point.x = float(poi_point[0])
            poi_msg.point.y = float(poi_point[1])
            poi_msg.point.z = float(poi_point[2])
            self.poi_pub.publish(poi_msg)
        if follow is not None:
            threading.Thread(
                target=self._zone_follow_job,
                args=follow, daemon=True).start()
            response["follow"] = {
                "lanes": self._zone_lane_count,
                "waypoints": follow_info["waypoints_total"],
            }
        return response

    # -- zone follow (T2) --------------------------------------------------
    def _far_plane(self):
        if self._far_plane_m is None:
            cfg = yaml.safe_load(
                Path(f"{G1_SCANNER_ROOT}/config/recon.yaml").read_text())
            self._far_plane_m = float(cfg["render"]["far_plane_m"])
        return self._far_plane_m

    def zone_state(self):
        with self._lock:
            return dict(self._zone_state)

    def _set_zone_state(self, state, detail=""):
        with self._lock:
            self._zone_state = {"state": state, "detail": detail}
        message = String()
        message.data = json.dumps(
            {"state": state, "detail": detail}, ensure_ascii=False)
        self.zone_status_pub.publish(message)

    def _build_execution_routes(self, start_pose, poi_xy):
        """Parcours exécutable vérifié depuis la pose RÉELLE du robot :
        détours insérés sur chaque transition (allées, anneau POI, retour).
        Retourne (ok, lanes, ring, return_wps) ; ok=False si une transition
        ne peut pas être détournée en sécurité — alors AUCUN mouvement."""
        from g1_recon.safety_geometry import CLEARANCE_M
        from g1_recon.zone_traj_opt import repair_route, route_safety
        obstacles, _source = self._planning_obstacles()
        # cercles depuis la surface, convention unifiée V4.7
        circles = [(x, y, r + CLEARANCE_M)
                   for x, y, r in obstacles]
        prev = (float(start_pose[0]), float(start_pose[1]),
                float(start_pose[2]) if len(start_pose) > 2 else 0.0)

        def _check(chain):
            repaired, _detours, unrepaired = repair_route(chain, circles)
            if unrepaired:
                return None
            if route_safety([(p[0], p[1]) for p in repaired], circles):
                return None
            if repaired and repaired[0][:2] == (prev[0], prev[1]):
                repaired = repaired[1:]
            return repaired or None

        lanes_exec = []
        for lane in self._zone_lanes:
            repaired = _check([prev] + [tuple(wp) for wp in lane])
            if repaired is None:
                return False, None, None, None
            lanes_exec.append(repaired)
            prev = repaired[-1]
        ring_exec = None
        if poi_xy is not None:
            from g1_recon.zone_route import ring_waypoints
            ring_exec = _check([prev] + list(ring_waypoints(poi_xy)))
            if ring_exec is None:
                return False, None, None, None
            prev = ring_exec[-1]
        return_exec = _check(
            [prev, (float(start_pose[0]), float(start_pose[1]),
                    float(start_pose[2]) if len(start_pose) > 2 else 0.0)])
        if return_exec is None:
            return False, None, None, None
        return True, lanes_exec, ring_exec, return_exec

    def _estop_interrupted(self, skipped):
        """V4.8 : true si l'opérateur a interrompu le parcours (E-stop).

        Un parcours interrompu ne doit JAMAIS être annoncé « terminé » :
        état « échec » explicite, bag partiel conservé, aucun mouvement
        résiduel (le runner publie déjà zéro sur /cmd_vel).
        """
        if any(s.get("reason") == "estop" for s in (skipped or [])):
            self._set_zone_state(
                "échec", "route interrupted by the operator "
                "(Stop/E-stop); partial bag saved")
            return True
        return False

    def _zone_follow_job(self, polygon_xy, poi_xy, preverified=None):
        """Background thread: bag + marche allée i/N -> retour [-> recon].

        preverified (lot 7 V4.8) : routes déjà vérifiées du plan préparé
        {lanes, ring, return} — exécutées telles quelles, sans recalcul.
        """
        from rclpy.executors import SingleThreadedExecutor

        from g1_recon.zone_follow import split_lanes
        from g1_recon.zone_runner import ZoneRunner, record_bag

        runner = ZoneRunner()
        executor = SingleThreadedExecutor()
        executor.add_node(runner)
        threading.Thread(target=executor.spin, daemon=True).start()
        # V4.8 : ré-armement estop pour ce nouveau lancement (un Arrêt
        # précédent laisse /estop armé) ; publié après la création du
        # runner pour que son abonnement reçoive bien False. Un Arrêt très
        # récent (< 2 s) n'est jamais annulé par un ré-armement.
        time.sleep(0.2)
        if time.monotonic() - self._stop_requested_wall > 2.0:
            self.estop_pub.publish(Bool(data=False))
        recorder = None
        try:
            start = runner.wait_pose(timeout_s=30.0)
            if preverified is not None:
                # lot 7 : plan préparé — routes vérifiées à la préparation
                # et revérifiées au lancement ; exécutées telles quelles
                ok_routes = True
                lanes_exec = preverified["lanes"]
                ring_exec = preverified["ring"]
                return_exec = preverified["return"]
            else:
                # sécurité AVANT tout mouvement : parcours complet recalculé
                # depuis la pose réelle, détours vérifiés (marge 0,42 m)
                ok_routes, lanes_exec, ring_exec, return_exec = \
                    self._build_execution_routes(start, poi_xy)
            if not ok_routes:
                from g1_recon.safety_geometry import CLEARANCE_M
                self._set_zone_state(
                    "échec",
                    "route refused: a transition cannot be detoured "
                    f"safely ({CLEARANCE_M:.2f} m clearance); "
                    "no motion was commanded")
                return
            lane_count = max(1, len(lanes_exec))
            self._set_zone_state("marche", f"allée 1/{lane_count}")
            topics = [
                line.strip()
                for line in Path(f"{G1_SCANNER_ROOT}/config/rosbag_topics.txt")
                .read_text().splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            ]
            bag = Path(f"{G1_SCANNER_ROOT}/data/bags") / (
                "zone_ui_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
            recorder = record_bag(topics, bag)
            time.sleep(1.0)
            skipped = []
            for index, lane in enumerate(lanes_exec):
                self._set_zone_state(
                    "marche", f"lane {index + 1}/{lane_count}")
                runner.run_route(lane, skipped=skipped,
                                 log_prefix=f"zone_lane{index + 1}_")
            if self._estop_interrupted(skipped):
                return
            if ring_exec is not None:
                self._set_zone_state("anneau POI", "")
                runner.run_route(ring_exec, skipped=skipped,
                                 log_prefix="zone_ring_")
                if self._estop_interrupted(skipped):
                    return
            self._set_zone_state("retour", "")
            runner.run_route(return_exec, skipped=skipped,
                             log_prefix="zone_return_")
            runner._publish_command(0.0, 0.0)
            time.sleep(1.0)
            if recorder is not None:
                recorder.terminate()
                recorder.wait(timeout=20.0)
                recorder = None
            if self._estop_interrupted(skipped):
                return
            if os.environ.get("G1_ZONE_FOLLOW_RECON", "1") != "0":
                self._run_zone_reconstruction(bag, polygon_xy, poi_xy, start)
            else:
                self._set_zone_state(
                    "terminé",
                    f"route done, bag {bag.name} (reconstruction "
                    "disabled by G1_ZONE_FOLLOW_RECON=0)")
        except Exception as error:
            self._set_zone_state(
                "échec", f"{type(error).__name__}: {error}")
        finally:
            if recorder is not None:
                try:
                    recorder.terminate()
                    recorder.wait(timeout=5.0)
                except Exception:
                    pass
            runner._publish_command(0.0, 0.0)
            try:
                runner.destroy_node()
            except Exception:
                pass
            with self._lock:
                self._zone_active = False

    def _run_zone_reconstruction(self, bag, polygon_xy, poi_xy, start_pose):
        """Décision 3 : backend stoppé -> zone_reconstruct -> backend relancé.

        Validé seulement après T3 (moniteur) ; G1_ZONE_FOLLOW_RECON=0 pour
        désactiver (tests).
        """
        import os as _os
        import subprocess
        import sys

        self._set_zone_state("reconstruction", "stopping backend…")
        subprocess.run(["pkill", "-f", "g1_recon[/.]pipeline_backend"],
                       check=False)
        time.sleep(2.0)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path(f"{G1_SCANNER_ROOT}/data/zone_trials") / f"ui_{stamp}"
        run_dir.mkdir(parents=True, exist_ok=True)
        xs = [float(p[0]) for p in polygon_xy]
        ys = [float(p[1]) for p in polygon_xy]
        # V4.3: le journal du trial enregistre les MÊMES obstacles que le
        # plan (capteurs sinon GT, source étiquetée dans le YAML).
        # V5.3: obstacles_xy porte le RAYON PHYSIQUE estimé [(x, y, r)].
        # L'inflation (0,35 m corps + 0,42 m marge) est ajoutée par le
        # planificateur consommateur (zone_route.plan_zone_route /
        # zone_traj_opt). Sérialiser le rayon déjà inflaté provoquait une
        # DOUBLE inflation au lancement (r + 1,54 m effectif) : refus de
        # parcours systématiques sur les zones raisonnables.
        obstacles, obstacle_source = self._planning_obstacles()
        zone_file = run_dir / "zone_file.yaml"
        zone_file.write_text(yaml.safe_dump({
            "obstacle_source": obstacle_source,
            "zone_bbox_xy": [min(xs), min(ys), max(xs), max(ys)],
            "polygon_xy_m": [[float(p[0]), float(p[1])] for p in polygon_xy],
            "obstacles_xy": [[round(x, 4), round(y, 4), round(float(r), 4)]
                             for x, y, r in obstacles],
            "poi_xy_m": list(poi_xy) if poi_xy is not None else [],
            "start_pose_xy_yaw": [float(start_pose[0]),
                                  float(start_pose[1]),
                                  float(start_pose[2])],
        }, sort_keys=False))
        self._set_zone_state("reconstruction", "TSDF in progress…")
        result = subprocess.run(
            [sys.executable, "-m", "g1_recon.zone_reconstruct", str(bag),
             "--zone-file", str(zone_file), "--source", "ui_session"],
            cwd=G1_SCANNER_ROOT, timeout=2400.0, check=False,
            env={**_os.environ, "MUJOCO_GL": "egl"},
            capture_output=True, text=True)
        if result.returncode != 0:
            # EXPORT-FIX P0: record the failure so the download button
            # reports it instead of silently serving an older mesh.
            # V4.1: keep a stderr excerpt in the manifest — the exit code
            # alone made crashes (e.g. empty poi_xy_m) undiagnosable.
            from g1_recon.recon_result import write_result
            fail_dir = Path(f"{G1_SCANNER_ROOT}/data/reconstructions") / \
                f"failed_zone_{stamp}"
            stderr_tail = (result.stderr or "")[-600:].strip()
            # V4.9 (lot 5.3) : le manifeste d'échec porte tout ce qu'il
            # faut pour RELANCER la reconstruction seule, sans refaire le
            # scan (le bag et le zone_file sont conservés).
            write_result(fail_dir, "zone", success=False,
                         source="ui_session",
                         error=f"zone_reconstruct exit {result.returncode}"
                               + (f" : {stderr_tail}" if stderr_tail else ""),
                         meta={"bag": bag.name,
                               "bag_path": str(bag),
                               "zone_file": str(zone_file),
                               "relaunch_cmd": (
                                   "python3 -m g1_recon.zone_reconstruct "
                                   f"{bag} --zone-file {zone_file} "
                                   "--source relance")})
            self._set_zone_state(
                "échec", f"reconstruction (code {result.returncode}); "
                "the bag is saved")
        else:
            self._set_zone_state("reconstruction", "relaunching backend…")
        # V4.1: relaunch the backend on success AND on failure — the pkill
        # above killed it, and an unrecovered session left the operator
        # unable to move or rescan (observed 2026-11-28 after a failed
        # reconstruction on a stopped zone run).
        subprocess.Popen(
            [sys.executable, "-m", "g1_recon.pipeline_backend"],
            cwd=G1_SCANNER_ROOT,
            env={**_os.environ, "MUJOCO_GL": "egl"},
            stdout=open(f"{G1_SCANNER_ROOT}/data/logs/ui_backend_relaunch_"
                        f"{stamp}.log", "wb"),
            stderr=subprocess.STDOUT)
        if result.returncode == 0:
            self._set_zone_state(
                "terminé", f"route done, bag {bag.name}, mesh available "
                "on /mesh")

    def handle_scan(self):
        if self._scene_switching:
            raise SelectionError(
                "scene switch in progress: try again in a moment")
        with self._lock:
            zone_active = self._zone_active
        if zone_active:
            message = ("a zone route is in progress (state: "
                       f"{self.zone_state()['state']}); take manual control "
                       "with the keyboard keys to interrupt it")
            return self._refuse_object_scan(message)
        with self._lock:
            selected = dict(self._selected or {})
        if not selected:
            return self._refuse_object_scan(
                "no clicked point: POST /click first")
        stamp, _frame = self.latest_displayed()
        now_s = (stamp / 1e9) if stamp else 0.0
        if not self._perception.ready(now_s):
            return self._refuse_object_scan(
                "Object scan refused: live RGB-D occupancy map is not "
                "sufficiently fresh/observed; unknown space is not free.")
        if not self.action_client.wait_for_server(timeout_sec=10.0):
            return self._refuse_object_scan(
                "action server /scan_object unavailable")
        goal = ScanObject.Goal()
        goal.object_pose.header.frame_id = "operator_click"
        pose = selected["point"]
        goal.object_pose.pose.position.x = float(pose[0])
        goal.object_pose.pose.position.y = float(pose[1])
        goal.object_pose.pose.position.z = float(pose[2])
        goal.bounding_radius = float(selected["radius"])
        goal.view_count = int(self.cfg["default_view_count"])
        # V4.8 : ré-armement estop — scan_manager refuse un goal tant que
        # /estop est armé par un Arrêt précédent (garde 2 s : un Arrêt tout
        # récent n'est jamais annulé par un ré-armement).
        if time.monotonic() - self._stop_requested_wall > 2.0:
            self.estop_pub.publish(Bool(data=False))
        self._scan_result = None
        self.set_action_state("scanning")
        self.set_scan_outcome(
            "en cours", None, "Waiting for the scan result.")
        try:
            future = self.action_client.send_goal_async(goal)
        except Exception as error:
            self.set_action_state("aborted")
            return self._refuse_object_scan(
                f"{type(error).__name__}: {error}")

        def _on_response(response):
            try:
                handle = response.result()
            except Exception as error:
                self.set_action_state("aborted")
                self._refuse_object_scan(
                    f"{type(error).__name__}: {error}")
                return
            if not handle.accepted:
                self.set_action_state("refused")
                message = "goal refused by scan_manager"
                scan_result = {
                    "accepted": False,
                    "success": False,
                    "state": "abandonné",
                    "message": message,
                }
                self.set_scan_outcome("abandonné", False, message)
                self._scan_result = scan_result
                return
            with self._lock:
                self._active_goal = handle
            try:
                result_future = handle.get_result_async()
                self._result_future = result_future
                result_future.add_done_callback(self._on_result)
            except Exception as error:
                self.set_action_state("aborted")
                self._refuse_object_scan(
                    f"{type(error).__name__}: {error}")

        future.add_done_callback(_on_response)
        deadline = time.monotonic() + float(self.cfg["scan_timeout_s"])
        while self._scan_result is None:
            if time.monotonic() > deadline:
                message = ("HTTP wait timed out; the ROS scan outcome is "
                           "still pending.")
                self.set_scan_outcome("en cours", None, message)
                return {
                    "error": message,
                    "success": None,
                    "state": "en cours",
                    "message": message,
                }
            time.sleep(0.2)
        return self._scan_result

    def _refuse_object_scan(self, message):
        result = {
            "accepted": False,
            "success": False,
            "state": "abandonné",
            "message": str(message),
            "error": str(message),
        }
        self.set_scan_outcome("abandonné", False, result["message"])
        self._scan_result = result
        return result

    def _on_result(self, future):
        try:
            response = future.result()
            result = response.result
            success = bool(result.success)
            message = str(result.message or "")
            scan_result = {
                "accepted": True,
                "success": success,
                "state": "réussi" if success else "abandonné",
                "bag_path": result.bag_path,
                "message": message,
            }
            self.set_scan_outcome(
                scan_result["state"], success, message)
            self._scan_result = scan_result
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            scan_result = {
                "accepted": True,
                "success": False,
                "state": "abandonné",
                "message": message,
            }
            self.set_scan_outcome("abandonné", False, message)
            self._scan_result = scan_result
        finally:
            with self._lock:
                self._active_goal = None
            self.set_action_state("idle" if getattr(
                self, "_scan_result", None
            ) and self._scan_result.get("success") else "aborted")
            # EXPORT-FIX P0: a finished object scan must produce its own
            # mesh (until now only the bag was recorded, so the download
            # button kept serving an old trial mesh). Background thread:
            # the HTTP response is already sent. Cut-out for tests:
            # G1_UI_OBJECT_RECON=0.
            import os as _os
            bag_path = (getattr(self, "_scan_result", None) or {}).get(
                "bag_path")
            if (self._scan_result and self._scan_result.get("success")
                    and bag_path and Path(bag_path).exists()
                    and _os.environ.get("G1_UI_OBJECT_RECON", "1") != "0"):
                threading.Thread(
                    target=self._run_object_reconstruction,
                    args=(Path(bag_path),), daemon=True).start()

    def _run_object_reconstruction(self, bag):
        """Reconstruct the object bag offline (reconstruct.py, TF poses).

        Same manifest contract as the zone path: on failure a failed result
        marker is written so the download button reports it explicitly.
        """
        import os as _os
        import subprocess
        import sys
        from g1_recon.recon_result import write_result
        self.set_action_state("reconstruction")
        result = subprocess.run(
            [sys.executable, "-m", "g1_recon.reconstruct", str(bag)],
            cwd=G1_SCANNER_ROOT, timeout=2400.0, check=False,
            env={**_os.environ, "MUJOCO_GL": "egl"},
            capture_output=True, text=True)
        if result.returncode != 0:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            fail_dir = Path(f"{G1_SCANNER_ROOT}/data/reconstructions") / \
                f"failed_object_{stamp}"
            write_result(fail_dir, "object", success=False,
                         source="ui_session",
                         error=f"reconstruct exit {result.returncode}",
                         meta={"bag": bag.name, "log_tail":
                               (result.stderr or "")[-2000:]})
            self.set_action_state(
                "échec reconstruction (code "
                f"{result.returncode}) ; le bag est enregistré")
        else:
            self.set_action_state("terminé")

    def handle_stop(self):
        with self._lock:
            goal = self._active_goal
        if goal is not None:
            goal.cancel_goal()
        # V4.8 : annulation durable — un simple Twist nul n'était qu'une
        # pause de 0,25 s (override manuel) pendant que le suivi de zone
        # reprenait ; /estop=True fait sauter les waypoints restants.
        self._stop_requested_wall = time.monotonic()
        self.estop_pub.publish(Bool(data=True))
        self.cmd_pub.publish(Twist())
        return "stop requested"

    def handle_drive(self, request):
        """Keyboard drive: publishes on /cmd_vel_manual (10 Hz from page).

        The manual channel overrides the scan in scan_manager and cancels
        an active goal; publishing a zero Twist stops the motion.
        """
        if self._scene_switching:
            return
        command = Twist()
        command.linear.x = float(request.get("vx", 0.0))
        command.angular.z = float(request.get("wz", 0.0))
        if self._precision:
            # Precision teleop: reduced scale (PROVISIONAL). Applied after
            # the raw command is parsed so the normal path stays untouched.
            command.linear.x *= self._precision_scale
            command.angular.z *= self._precision_scale
        self.cmd_pub.publish(command)

    def coverage_status(self):
        with self._lock:
            events = list(self._coverage_events)
        sectors = set()
        for event in events:
            azimuth = float(event.get("camera_azimuth_rad", 0.0))
            sectors.add(int(round(azimuth / (math.pi / 6.0))) % 12)
        return {"sectors_covered": len(sectors), "sectors_total": 12}

    def set_action_state(self, state):
        with self._lock:
            self._action_state = state

    def set_scan_outcome(self, state, success, message):
        if state not in ("en cours", "réussi", "abandonné"):
            raise ValueError(f"invalid object scan outcome: {state!r}")
        with self._lock:
            self._last_scan_result = {
                "state": state,
                "success": None if success is None else bool(success),
                "message": str(message or ""),
            }

    def last_scan_result(self):
        with self._lock:
            return (None if self._last_scan_result is None else
                    dict(self._last_scan_result))

    def action_state(self):
        with self._lock:
            return self._action_state


def main():
    import sys
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.signals import SignalHandlerOptions

    # SignalHandlerOptions.NO: rclpy's default handlers catch SIGINT AND
    # SIGTERM and shut the default context down WITHOUT terminating the
    # process. The next session launch (pkill in start_operator_session.sh)
    # then leaves an orphan UI holding port 8090 with a dead context, and
    # every publish fails with "publisher's context is invalid"
    # (measured 2026-11-27, logs session_ui_...123452/123509). With NO the
    # signals keep their default behaviour and the process really exits.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    config_path = sys.argv[1] if len(sys.argv) > 1 \
        else f"{G1_SCANNER_ROOT}/config/operator_ui.yaml"
    node = OperatorUI(config_path=config_path)
    server = ThreadingHTTPServer(
        (node.cfg["host"], int(node.cfg["port"])),
        node.make_handler(),
    )
    server.daemon_threads = True
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    node.get_logger().info(
        f'operator UI on http://{node.cfg["host"]}:{node.cfg["port"]}')
    try:
        server.serve_forever()
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        server.server_close()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
