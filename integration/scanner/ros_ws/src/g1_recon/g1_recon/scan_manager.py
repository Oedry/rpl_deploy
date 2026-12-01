#!/usr/bin/env python3
from g1_recon.g1_paths import G1_SCANNER_ROOT  # intégration rpl_deploy (M5b)
import json
import math
import os
import signal
import subprocess
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import rclpy
import yaml
from geometry_msgs.msg import Twist
from rclpy.action import ActionServer
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String
from tf2_msgs.msg import TFMessage

from g1_recon.cmd_vel_adapter import CmdVelMotionAdapter
from g1_recon.loco_gate import LocoGate  # P6.A : porte d'autorisation de capture
from g1_recon.scan_coverage import (
    coverage_fraction,
    covered_sectors,
    should_stop,
)
from g1_recon.gt_debug import enabled as gt_debug_enabled
from g1_recon.scan_route import (
    Pose2,
    _polar_lift,
    plan_avoiding_route,
    plan_circular_route,
    wrap_angle,
)
from g1_recon.safety_geometry import CLEARANCE_M
from g1_recon.viewpoint_planner import generate_viewpoints, yaw_to_target
from g1_recon.v3_nav import (
    avoid_point,
    min_transit_radius,
)


class ScanManager(Node):
    def __init__(self):
        super().__init__("scan_manager")
        self.scan_cfg = yaml.safe_load(
            Path(f"{G1_SCANNER_ROOT}/config/scan.yaml").read_text()
        )
        self.backend_cfg = yaml.safe_load(
            Path(f"{G1_SCANNER_ROOT}/config/pipeline_backend.yaml").read_text()
        )
        self.gt_debug = gt_debug_enabled(self.scan_cfg.get("gt_debug", False))
        self.transit_timeout_s = float(
            os.environ.get(
                "G1_TRANSIT_TIMEOUT_S",
                self.scan_cfg["motion"]["transit_waypoint_timeout_s"],
            )
        )
        if self.transit_timeout_s <= 0.0:
            raise ValueError("transit waypoint timeout must be positive")
        # RPL_OBSTACLES_JSON is simulator/GT data and is available only in
        # explicit diagnostics. Normal scan execution must use live RGB-D.
        self._rpl_obstacles = (
            self._load_rpl_obstacles() if self.gt_debug else []
        )
        if self._rpl_obstacles:
            self.get_logger().info(
                f"[M5] {len(self._rpl_obstacles)} obstacles statiques RPL "
                "chargés (rpl_obstacles.json)"
            )
        self._condition = threading.Condition()
        self._pose_by_stamp = {}
        self._camera_xy_by_stamp = {}
        self._images = deque(maxlen=400)
        self._pose = None
        self._pelvis_z = None
        self._tf_wall_time = 0.0
        self._clock_s = None
        self._estop_active = False
        self._manual_until = 0.0
        self._active_cancel = None
        self._state_lock = threading.Lock()
        self._action_group = ReentrantCallbackGroup()

        from g1_interfaces.action import ScanObject
        # Intégration RPL (M5d) : le nom du serveur d'action est déportable
        # (G1_SCAN_ACTION) pour laisser la façade mission M5 servir
        # /scan_object à l'UI opérateur et transférer vers ce gestionnaire.
        self.action = ActionServer(
            self,
            ScanObject,
            os.environ.get("G1_SCAN_ACTION", "scan_object"),
            self.execute,
            callback_group=self._action_group,
        )
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.event_pub = self.create_publisher(
            String,
            "/scan/view_event",
            10,
        )
        self.create_subscription(TFMessage, "/tf", self._tf_callback, 50)
        self.create_subscription(
            Image,
            "/camera/color/image_raw",
            self._image_callback,
            20,
        )
        self.create_subscription(Clock, "/clock", self._clock_callback, 20)
        self.create_subscription(
            Twist,
            "/cmd_vel_manual",
            self._manual_callback,
            10,
        )
        self.create_subscription(Bool, "/estop", self._estop_callback, 10)
        # P6.A : état locomotion RPL (STAND confirmé, appuis, attitude, gyro)
        # — porte d'autorisation de capture.
        gating_cfg = self.scan_cfg.get("capture_gating", {})
        self.loco_gate = LocoGate(gating_cfg)
        self._last_loco_gate_log = -10.0
        self.create_subscription(
            String,
            gating_cfg.get("loco_topic", "/g1_pipeline/loco_state"),
            self._loco_state_callback,
            10,
        )

    @staticmethod
    def _stamp_ns(stamp):
        return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)

    @staticmethod
    def _yaw_from_quaternion(rotation):
        return math.atan2(
            2.0 * (rotation.w * rotation.z + rotation.x * rotation.y),
            1.0 - 2.0 * (rotation.y * rotation.y + rotation.z * rotation.z),
        )

    def _tf_callback(self, message):
        now = time.monotonic()
        with self._condition:
            for transform in message.transforms:
                stamp = self._stamp_ns(transform.header.stamp)
                translation = transform.transform.translation
                if transform.child_frame_id == "pelvis":
                    self._pose = Pose2(
                        float(translation.x),
                        float(translation.y),
                        self._yaw_from_quaternion(
                            transform.transform.rotation
                        ),
                    )
                    self._pelvis_z = float(translation.z)
                    self._pose_by_stamp[stamp] = self._pose
                    self._tf_wall_time = now
                elif transform.child_frame_id == "camera_color_optical_frame":
                    self._camera_xy_by_stamp[stamp] = (
                        float(translation.x),
                        float(translation.y),
                    )
            if len(self._pose_by_stamp) > 400:
                oldest = sorted(self._pose_by_stamp)[:-300]
                for stamp in oldest:
                    self._pose_by_stamp.pop(stamp, None)
                    self._camera_xy_by_stamp.pop(stamp, None)
            self._condition.notify_all()

    def _image_callback(self, message):
        with self._condition:
            self._images.append((
                self._stamp_ns(message.header.stamp),
                time.time_ns(),
            ))
            self._condition.notify_all()

    def _clock_callback(self, message):
        with self._condition:
            self._clock_s = (
                float(message.clock.sec)
                + float(message.clock.nanosec) / 1_000_000_000.0
            )
            self._condition.notify_all()

    def _publish_command(self, linear_x, angular_z):
        command = Twist()
        command.linear.x = float(linear_x)
        command.angular.z = float(angular_z)
        self.cmd_pub.publish(command)

    def _manual_callback(self, message):
        with self._state_lock:
            self._manual_until = time.monotonic() + 0.5
            if self._active_cancel is not None:
                self._active_cancel.set()
            estop = self._estop_active
        if estop:
            self._publish_command(0.0, 0.0)
        else:
            self._publish_command(message.linear.x, message.angular.z)

    def _estop_callback(self, message):
        with self._state_lock:
            self._estop_active = bool(message.data)
            if self._estop_active and self._active_cancel is not None:
                self._active_cancel.set()
            active = self._estop_active
        if active:
            self._publish_command(0.0, 0.0)

    def _send_scan_command(self, linear_x, _, angular_z):
        with self._state_lock:
            estop = self._estop_active
            manual_active = time.monotonic() < self._manual_until
        if estop:
            self._publish_command(0.0, 0.0)
        elif not manual_active:
            self._publish_command(linear_x, angular_z)

    def _scan_cancelled(self, goal_handle, cancel_event):
        with self._state_lock:
            stopped = self._estop_active or time.monotonic() < self._manual_until
        return stopped or cancel_event.is_set() or goal_handle.is_cancel_requested

    def _current_pose(self):
        with self._condition:
            if self._pose is None or time.monotonic() - self._tf_wall_time > 1.0:
                raise RuntimeError("no fresh map-to-pelvis TF is available")
            return self._pose.x, self._pose.y, self._pose.yaw

    def _fallen(self):
        with self._condition:
            return self._pelvis_z is not None and self._pelvis_z < 0.5

    def _new_adapter(self, goal_handle, cancel_event, timeout_s):
        walker = self.backend_cfg["walker"]
        return CmdVelMotionAdapter(
            self._current_pose,
            self._send_scan_command,
            cancelled=lambda: self._scan_cancelled(
                goal_handle,
                cancel_event,
            ),
            fallen=self._fallen,
            max_vx=float(walker["max_linear_speed_m_s"]),
            max_wz=float(walker["max_angular_speed_rad_s"]),
            position_tolerance_m=0.1,
            yaw_tolerance_deg=10.0,
            timeout_s=timeout_s,
            period_s=0.05,
        )

    def _wait_for_pose_and_clock(self, timeout_s=10.0):
        deadline = time.monotonic() + timeout_s
        with self._condition:
            while self._pose is None or self._clock_s is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise TimeoutError("backend did not publish pose and /clock")
                self._condition.wait(min(remaining, 0.1))
            return self._pose, self._clock_s

    @staticmethod
    def _load_rpl_obstacles():
        """Liste [(x, y, r)] des obstacles statiques RPL, [] si absente."""
        path = os.environ.get("RPL_OBSTACLES_JSON")
        if not path or not Path(path).is_file():
            return []
        try:
            data = json.loads(Path(path).read_text())
            out = [(float(x), float(y), float(r))
                   for x, y, r in data.get("obstacles_xywhr", [])]
            return out
        except (ValueError, TypeError) as exc:
            raise RuntimeError(
                f"rpl_obstacles.json invalide ({path}) : {exc}"
            ) from exc

    @staticmethod
    def _nearest_stamp(table, stamp, tol_ns):
        """Stamp le plus proche dans table (dict), à tolérance tol_ns.

        Intégration RPL (M5b/M5c) : le pont M3 publie /tf (50 Hz) et les
        images (cadence caméra) depuis des instants distincts — le match
        exact hérité du backend historique (même frame pour TF et images)
        n'est plus garanti. Tolérance 100 ms, même principe que
        rpl_sensor_adapter (max_tf_age_ns)."""
        best, bestd = None, None
        for s in table:
            d = abs(s - stamp)
            if d <= tol_ns and (bestd is None or d < bestd):
                best, bestd = s, d
        return best

    def _loco_state_callback(self, message):
        """P6.A : état locomotion publié par le pont M3 — alimente la porte
        de capture (horodatage MURAL monotone pour la fraîcheur)."""
        try:
            state = json.loads(message.data)
        except (ValueError, TypeError):
            return
        self.loco_gate.feed(state, time.monotonic_ns())

    def _wait_for_stable_frames(
        self,
        after_stamp_ns,
        goal_handle,
        cancel_event,
        timeout_s=20.0,
    ):
        cfg = self.scan_cfg["scan"]
        required = int(cfg["settling_images"])
        stable_window_ns = int(cfg["stable_window_ns"])
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._scan_cancelled(goal_handle, cancel_event):
                raise RuntimeError("scan cancelled while waiting for stable images")
            with self._condition:
                tol_ns = 100_000_000
                candidates = []
                for stamp, wall_ns in self._images:
                    if stamp <= after_stamp_ns:
                        continue
                    pose_stamp = (stamp if stamp in self._pose_by_stamp
                                  else self._nearest_stamp(
                                      self._pose_by_stamp, stamp, tol_ns))
                    if pose_stamp is None:
                        continue
                    cam_stamp = (stamp if stamp in self._camera_xy_by_stamp
                                 else self._nearest_stamp(
                                     self._camera_xy_by_stamp, stamp, tol_ns))
                    if cam_stamp is None:
                        continue
                    candidates.append((
                        stamp, wall_ns,
                        self._pose_by_stamp[pose_stamp],
                        self._camera_xy_by_stamp[cam_stamp],
                    ))
                if candidates:
                    # Fenêtre = TOUS les candidats des derniers
                    # stable_window_ns — indépendante de la cadence caméra
                    # réelle (le backend historique publiait ~4 Hz :
                    # settling_images=5 couvrait 0.5 s ; le pont M3 publie
                    # 12-15 Hz temps sim : 5 images ne couvrent que 0.4 s
                    # et la fenêtre n'arrivait jamais à terme).
                    newest = candidates[-1][0]
                    selected = [c for c in candidates
                                if c[0] > newest - stable_window_ns]
                    if len(selected) >= required:
                        first_pose = selected[0][2]
                        stable_position = all(
                            math.hypot(
                                sample[2].x - first_pose.x,
                                sample[2].y - first_pose.y,
                            ) <= 0.01
                            for sample in selected
                        )
                        stable_yaw = all(
                            abs(wrap_angle(sample[2].yaw - first_pose.yaw))
                            <= math.radians(1.0)
                            for sample in selected
                        )
                        if stable_position and stable_yaw:
                            # P6.A : la stabilité de pose caméra ne suffit pas —
                            # la capture exige en plus l'état locomotion confirmé
                            # (STAND contrôleur, appuis des deux pieds, attitude/
                            # hauteur/gyro dans les tolérances mesurées M5a) sur
                            # une fenêtre murale équivalente. Sinon on attend
                            # (refus de capture, raison journalisée à 1 Hz).
                            loco_ok, loco_reasons = self.loco_gate.evaluate_recent(
                                stable_window_ns / 1e9
                            )
                            if loco_ok:
                                return selected
                            now = time.monotonic()
                            if now - self._last_loco_gate_log >= 1.0:
                                self._last_loco_gate_log = now
                                self.get_logger().info(
                                    f"capture gated by loco_state: {loco_reasons[:4]}"
                                )
                self._condition.wait(0.05)
        reasons = getattr(self.loco_gate, "last_reasons", [])
        detail = f" ; gating: {reasons[:4]}" if reasons else ""
        raise TimeoutError(
            "stable image window not available within 20 s" + detail
        )

    def _capture_view(
        self,
        view_index,
        goal_handle,
        cancel_event,
        center,
    ):
        from g1_interfaces.action import ScanObject

        with self._condition:
            after_stamp = self._images[-1][0] if self._images else 0
        goal_handle.publish_feedback(
            ScanObject.Feedback(view_index=view_index, status="SETTLING")
        )
        stable = self._wait_for_stable_frames(
            after_stamp,
            goal_handle,
            cancel_event,
        )
        keyframe = stable[len(stable) // 2]
        camera_x, camera_y = keyframe[3]
        azimuth = math.atan2(camera_y - center[1], camera_x - center[0])
        event = {
            "view_index": view_index,
            "start_ns": max(0, stable[0][1] - 50_000_000),
            "end_ns": stable[-1][1] + 50_000_000,
            "simulation_start_ns": stable[0][0],
            "simulation_end_ns": stable[-1][0],
            "keyframe_ns": keyframe[0],
            "camera_azimuth_rad": azimuth,
            "actual_base_pose": [
                keyframe[2].x,
                keyframe[2].y,
                keyframe[2].yaw,
            ],
        }
        self.event_pub.publish(String(data=json.dumps(event)))
        return event

    @staticmethod
    def _view_match(point, target):
        return (
            math.hypot(point.x - target.x, point.y - target.y) < 1e-6
            and abs(wrap_angle(point.yaw - target.yaw)) < 1e-6
        )

    def _run_path(
        self,
        path,
        view_targets,
        start_index,
        goal_handle,
        cancel_event,
        center,
        bag,
        captured_events,
        skipped_views,
        requested_poses,
        covered_azimuths,
    ):
        from g1_interfaces.action import ScanObject

        target_index = start_index
        for point in path:
            if self._scan_cancelled(goal_handle, cancel_event):
                return target_index
            with self._condition:
                clock = self._clock_s
            if clock is not None and clock - self._scan_start_clock >= 600.0:
                return target_index
            is_view = (
                target_index < len(view_targets)
                and self._view_match(point, view_targets[target_index])
            )
            goal_handle.publish_feedback(
                ScanObject.Feedback(
                    view_index=target_index,
                    status="MOVING",
                )
            )
            adapter = self._new_adapter(
                goal_handle,
                cancel_event,
                # Intégration RPL (M5c) : deadlines en temps MURAL alors que
                # le robot se déplace en temps SIMULÉ (RTF ~0.3 mesuré) —
                # 60 s wall ne laissent que ~18 s sim. Budget = max(60,
                # transit_timeout) pour rester cohérent avec scan.yaml.
                max(60.0, self.transit_timeout_s) if is_view else self.transit_timeout_s,
            )
            try:
                adapter.go_to(point.as_tuple())
            except TimeoutError as error:
                if is_view:
                    skipped_views.append({
                        "view_index": target_index,
                        "pose": list(point.as_tuple()),
                        "reason": str(error),
                    })
                    target_index += 1
                else:
                    self.get_logger().warning(
                        f"transit waypoint timed out: {error}"
                    )
                continue
            if not is_view:
                continue
            requested_poses.append(list(point.as_tuple()))
            event = self._capture_view(
                len(captured_events),
                goal_handle,
                cancel_event,
                center,
            )
            event["requested_base_pose"] = list(point.as_tuple())
            captured_events.append(event)
            covered_azimuths.append(float(event["camera_azimuth_rad"]))
            goal_handle.publish_feedback(
                ScanObject.Feedback(
                    view_index=target_index,
                    status="CAPTURED",
                )
            )
            target_index += 1
        return target_index

    def _sector_route(self, current, center, angle, orbit, keepout,
                      obstacles=()):
        mount = self.scan_cfg["camera"]["base_to_camera_xyz_m"]
        view_yaw = wrap_angle(angle + math.pi)
        for _ in range(3):
            camera_x = center[0] + orbit * math.cos(angle) \
                + mount[0] * math.cos(view_yaw) - mount[1] * math.sin(view_yaw)
            camera_y = center[1] + orbit * math.sin(angle) \
                + mount[0] * math.sin(view_yaw) + mount[1] * math.cos(view_yaw)
            view_yaw = math.atan2(center[1] - camera_y, center[0] - camera_x)
        # V3 occlusion: the orbit-ring target may sit inside an obstacle
        # keep-out (measured on n1_socle: the cube at 0.79 m from the
        # center blocks the 4/12 sectors facing it at orbit 0.53 m, and
        # avoid_point's radial shove only made the target unreachable —
        # 4 transit timeouts, coverage stuck at 8/12). Push the viewpoint
        # OUT along the viewing ray instead (_polar_lift), so the camera
        # still faces the missing sector from beyond the keep-out while
        # staying inside the 2.0 m depth far plane.
        target_radius = orbit
        if obstacles:
            target_radius += _polar_lift(
                angle, orbit, center, obstacles, CLEARANCE_M
            )
        safe_radius = max(orbit, keepout + 0.25)
        safe_radius = max(safe_radius, min_transit_radius(
            center, obstacles, safe_radius), target_radius)
        start_angle = math.atan2(current.y - center[1], current.x - center[0])
        delta = (angle - start_angle + math.pi) % (2.0 * math.pi) - math.pi
        direction = 1 if delta >= 0.0 else -1
        count = max(1, math.ceil(abs(delta) * safe_radius / 0.2))
        path = []
        for index in range(1, count + 1):
            current_angle = start_angle + delta * index / count
            yaw = wrap_angle(current_angle + direction * math.pi / 2.0)
            px, py, _moved = avoid_point((
                center[0] + safe_radius * math.cos(current_angle),
                center[1] + safe_radius * math.sin(current_angle),
            ), obstacles)
            path.append(Pose2(px, py, yaw))
        target = Pose2(
            center[0] + target_radius * math.cos(angle),
            center[1] + target_radius * math.sin(angle),
            wrap_angle(view_yaw),
        )
        path.append(target)
        return path, target

    def execute(self, goal_handle):
        from g1_interfaces.action import ScanObject

        with self._state_lock:
            if self._estop_active or time.monotonic() < self._manual_until:
                goal_handle.abort()
                return ScanObject.Result(
                    success=False,
                    bag_path="",
                    message="scan refused: E-stop or manual control has priority",
                )
            if self._active_cancel is not None:
                goal_handle.abort()
                return ScanObject.Result(
                    success=False,
                    bag_path="",
                    message="another scan is already active",
                )
            # P6.B : la protection escaliers (gardien head-cam) est rétablie
            # dans le chemin autonome mais pas encore validée en simulation
            # avec escaliers. Tant que ce n'est pas confirmé, toute mission
            # autonome est refusée si le gardien n'est pas confirmé
            # opérationnel dans loco_state (fail-safe).
            safety_cfg = self.scan_cfg.get("safety", {})
            if safety_cfg.get("block_autonomous_without_stair_guardian", True):
                gate_ok, reasons = self.loco_gate.evaluate_recent(1.0)
                guardian = self.loco_gate.latest_field("guardian_active")
                if guardian is not True:
                    goal_handle.abort()
                    return ScanObject.Result(
                        success=False,
                        bag_path="",
                        message=(
                            "autonomous mission blocked: stair guardian not "
                            "confirmed (guardian_active missing/false in "
                            "/g1_pipeline/loco_state ; run the simulator with "
                            "PAD_HEAD_CAM=1 and a calibrated guardian). "
                            f"details: {reasons[:3]}"
                        ),
                    )
            cancel_event = threading.Event()
            self._active_cancel = cancel_event
        try:
            return self._execute_scan(goal_handle, cancel_event)
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            self.get_logger().error(f"[M5] scan aborted: {message}")
            if not goal_handle.is_active:
                raise
            goal_handle.abort()
            return ScanObject.Result(
                success=False,
                bag_path="",
                message=message,
            )
        finally:
            with self._state_lock:
                if self._active_cancel is cancel_event:
                    self._active_cancel = None

    def _execute_scan(self, goal_handle, cancel_event):
        from g1_interfaces.action import ScanObject

        goal = goal_handle.request
        view_count = int(
            goal.view_count or self.scan_cfg["scan"]["default_view_count"]
        )
        if view_count < 2:
            raise ValueError("scan requires at least two viewpoints")
        center = (
            float(goal.object_pose.pose.position.x),
            float(goal.object_pose.pose.position.y),
            float(goal.object_pose.pose.position.z),
        )
        bounding_radius = float(goal.bounding_radius)
        camera_cfg = self.scan_cfg["camera"]
        _, self._scan_start_clock = self._wait_for_pose_and_clock()
        current, _ = self._wait_for_pose_and_clock()
        # Until the live occupancy grid is connected to this process, the
        # only safe default is to reject the goal. Static scene/GT obstacles
        # are available solely for explicitly opted-in diagnostics.
        # The camera-fit band pins the orbit radius, so the ring cannot be
        # raised above obstacle clearances: the avoiding route slides the
        # forbidden viewpoints azimuthally and bypasses the clearance
        # sectors (measured on n1_socle: a radial avoid_point push threw a
        # viewpoint through the object center, aborting every scan with
        # "a viewpoint is inside the object keep-out radius").
        if self.gt_debug:
            from g1_recon.v3_nav import nav_obstacles
            nav_obs = nav_obstacles(
                center, bounding_radius,
                obstacles=self._rpl_obstacles or None,
                gt_debug=True,
            )
        else:
            raise RuntimeError(
                "Object scan refused: the live RGB-D occupancy grid is not "
                "connected to scan_manager yet; scene/ground-truth obstacles "
                "are disabled (gt_debug=false)."
            )
        base_poses, _, orbit = generate_viewpoints(
            center_xyz=center,
            bounding_radius_m=bounding_radius,
            view_count=view_count,
            base_to_camera_xyz_m=camera_cfg["base_to_camera_xyz_m"],
            vfov_deg=float(camera_cfg["vfov_deg"]),
            hfov_deg=float(camera_cfg["hfov_deg"]),
            min_depth_m=float(camera_cfg["min_depth_m"]),
            pitch_down_rad=float(camera_cfg["pitch_down_rad"]),
            camera_yaw_offset_rad=float(
                camera_cfg["camera_yaw_offset_rad"]
            ),
            standing_base_height_m=float(
                camera_cfg["standing_base_height_m"]
            ),
        )
        if nav_obs:
            ordered, path, _ = plan_avoiding_route(
                current,
                base_poses,
                (center[0], center[1]),
                bounding_radius,
                nav_obs,
                clearance_m=0.3,
                obstacle_clearance_m=CLEARANCE_M,
                max_step_m=0.2,
            )
        else:
            ordered, path, _ = plan_circular_route(
                current,
                base_poses,
                (center[0], center[1]),
                bounding_radius,
                clearance_m=0.3,
                max_step_m=0.2,
            )
        self.get_logger().info(
            "[M5] scan plan: "
            + json.dumps({
                "start_pose_xy_yaw_rad": current.as_tuple(),
                "center_xyz_m": center,
                "bounding_radius_m": bounding_radius,
                "orbit_radius_m": orbit,
                "requested_view_count": view_count,
                "obstacle_clearance_m": CLEARANCE_M,
                "obstacles_xy_radius_m": [
                    [float(x), float(y), float(radius)]
                    for x, y, radius in nav_obs
                ],
                "ordered_viewpoints_xy_yaw_rad": [
                    point.as_tuple() for point in ordered
                ],
                "waypoints_xy_yaw_rad": [
                    point.as_tuple() for point in path[1:]
                ],
            }, separators=(",", ":"))
        )
        bag_stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        bag = Path(f"{G1_SCANNER_ROOT}/data/bags") / f"scan_{bag_stamp}"
        bag.parent.mkdir(parents=True, exist_ok=True)
        # Operator-provided target (clicked point, never ground truth):
        # reconstruct.py uses it to crop by the selection cylinder.
        # Only goals stamped "operator_click" by the UI get a target.yaml,
        # so runs without a click keep their previous reconstruction.
        # Written AFTER rosbag2 creates its output directory (whose
        # pre-existence would make rosbag2 fail).
        target_point = None
        target_radius = None
        if goal.object_pose.header.frame_id == "operator_click":
            target_point = [center[0], center[1], center[2]]
            target_radius = bounding_radius
        topics = [
            line.strip()
            for line in Path(f"{G1_SCANNER_ROOT}/config/rosbag_topics.txt").read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        if "/scan/view_event" not in topics:
            topics.append("/scan/view_event")
        log_path = Path(f"{G1_SCANNER_ROOT}/data/logs") / f"{bag.name}_record.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        recorder_log = log_path.open("w")
        recorder = subprocess.Popen(
            ["ros2", "bag", "record", "-s", "mcap", "-o", str(bag)]
            + topics,
            stdout=recorder_log,
            stderr=subprocess.STDOUT,
        )
        captured_events = []
        skipped_views = []
        requested_poses = []
        covered_azimuths = []
        attempted_sectors = set()
        planned_route = [list(point.as_tuple()) for point in path[1:]]
        recorder_exit = None
        try:
            time.sleep(1.0)
            if recorder.poll() is not None:
                raise RuntimeError(
                    f"rosbag2 recorder exited during startup: {recorder.returncode}"
                )
            if target_point is not None:
                deadline = time.monotonic() + 10.0
                while not bag.exists() and time.monotonic() < deadline:
                    time.sleep(0.2)
                if not bag.exists():
                    raise RuntimeError("rosbag2 did not create the bag directory")
                (bag / "target.yaml").write_text(yaml.safe_dump({
                    "clicked_point_xyz_m": target_point,
                    "bounding_radius_from_goal_m": target_radius,
                }, sort_keys=False))
            self._run_path(
                path[1:],
                ordered,
                0,
                goal_handle,
                cancel_event,
                center,
                bag,
                captured_events,
                skipped_views,
                requested_poses,
                covered_azimuths,
            )

            keepout = bounding_radius + 0.3
            while not should_stop(
                covered_sectors(covered_azimuths),
                self._elapsed_sim_s(),
                minimum_fraction=11.0 / 12.0,
                max_duration_s=600.0,
            ):
                if self._scan_cancelled(goal_handle, cancel_event):
                    break
                current = Pose2(*self._current_pose())
                covered = covered_sectors(covered_azimuths)
                current_angle = math.atan2(
                    current.y - center[1],
                    current.x - center[0],
                )
                candidates = [
                    2.0 * math.pi * sector / 12
                    for sector in range(12)
                    if sector not in covered and sector not in attempted_sectors
                ]
                if not candidates:
                    break
                angle = min(
                    candidates,
                    key=lambda candidate: abs(
                        (candidate - current_angle + math.pi)
                        % (2.0 * math.pi) - math.pi
                    ),
                )
                attempted_sectors.add(
                    int(round(angle * 12 / (2.0 * math.pi))) % 12
                )
                extra_path, target = self._sector_route(
                    current,
                    (center[0], center[1]),
                    angle,
                    orbit,
                    keepout,
                    obstacles=nav_obs,
                )
                planned_route.extend(
                    list(point.as_tuple()) for point in extra_path
                )
                self._run_path(
                    extra_path,
                    [target],
                    0,
                    goal_handle,
                    cancel_event,
                    center,
                    bag,
                    captured_events,
                    skipped_views,
                    requested_poses,
                    covered_azimuths,
                )
                if self._elapsed_sim_s() >= 600.0:
                    break
        except RuntimeError as error:
            # A cancel (manual command, E-stop) must abort the goal before the
            # recorder teardown below: SIGINT shutdown of rosbag2 takes ~0.3 s
            # and the cancellation criterion is 0.2 s. Idempotent: the normal
            # terminal transition at the end of this function becomes a no-op.
            if self._scan_cancelled(goal_handle, cancel_event):
                try:
                    goal_handle.abort()
                except RuntimeError:
                    pass
            raise
        finally:
            self._send_scan_command(0.0, 0.0, 0.0)
            if recorder.poll() is None:
                recorder.send_signal(signal.SIGINT)
                try:
                    recorder_exit = recorder.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    recorder.kill()
                    recorder_exit = recorder.wait()
            else:
                recorder_exit = recorder.returncode
            recorder_log.close()
            if recorder_exit != 0:
                self.get_logger().error(
                    f"rosbag2 recorder exited with status {recorder_exit}"
                )

        coverage = covered_sectors(covered_azimuths)
        coverage_ratio = coverage_fraction(coverage)
        elapsed = self._elapsed_sim_s()
        scene_gt = None
        if self.gt_debug:
            recon_cfg = yaml.safe_load(
                Path(f"{G1_SCANNER_ROOT}/config/recon.yaml").read_text()
            )
            # Ground-truth annotations are diagnostic-only and opt-in.
            from g1_recon.v3_nav import scene_ground_truth
            scene_gt = scene_ground_truth(gt_debug=True)
            target_dims = recon_cfg["object"]["size_xyz"]
            target_position = (
                list(recon_cfg["object"]["position_xyz"])
                if goal.object_pose.header.frame_id == "operator_click"
                else list(center)
            )
        else:
            target_dims = []
            target_position = list(center)
        if scene_gt:
            for scene_obj in scene_gt.get("objects", {}).values():
                if scene_obj.get("role") != "target":
                    continue
                if "radius_m" in scene_obj:
                    target_radius_m = float(scene_obj["radius_m"])
                    target_dims = [
                        2.0 * target_radius_m,
                        2.0 * target_radius_m,
                        float(scene_obj["height_m"]),
                    ]
                else:
                    target_dims = list(scene_obj["dimensions_xyz_m"])
                target_position = list(scene_obj["position_xyz_m"])
                break
        ground_truth = {
            "object": {
                "dimensions_xyz_m": target_dims,
                # The clicked point is an operator estimate, never ground
                # truth: with a role scene the scene target is the truth,
                # otherwise metrics verify against config/recon.yaml.
                "position_xyz_m": target_position,
            },
            "camera": {
                "width": camera_cfg["width"],
                "height": camera_cfg["height"],
                "requested_view_count": view_count,
                "orbit_radius_m": orbit,
            },
            "coverage": {
                "covered_sectors": sorted(coverage),
                "sector_count": 12,
                "fraction": coverage_ratio,
            },
            "duration_sim_s": elapsed,
            "captured_views": captured_events,
            "skipped_views": skipped_views,
            "requested_base_poses": requested_poses,
            "planned_route": planned_route,
        }
        if scene_gt:
            ground_truth["scene"] = scene_gt
        # Intégration RPL (M5c) : sans cible enregistrée dans la scène
        # active (terrain RPL : l'opérateur clique une zone, aucun objet
        # GT), la vérification d'échelle comparerait le maillage à la
        # boîte legacy de recon.yaml — échec systématique et faux
        # (mesuré mission E2E n°13 : 51 mm mesuré vs 200 mm attendu sur
        # du sol). On marque explicitement la vérification comme
        # indisponible ; reconstruct.py l'honore et sort en succès.
        if not scene_gt or not any(
            o.get("role") == "target" for o in scene_gt.get("objects", {}).values()
        ):
            ground_truth["scale_verification"] = (
                "skip_no_registered_target_in_scene"
            )
        metadata_name = "ground_truth.yaml" if self.gt_debug else "scan_metadata.yaml"
        (bag / metadata_name).write_text(
            yaml.safe_dump(ground_truth, sort_keys=False)
        )
        success = (
            coverage_ratio >= 11.0 / 12.0
            and elapsed <= 600.0
            and not self._scan_cancelled(goal_handle, cancel_event)
            and recorder_exit == 0
        )
        result = ScanObject.Result(
            success=success,
            bag_path=str(bag),
            message=(
                f"captured={len(captured_events)}, skipped={len(skipped_views)}, "
                f"coverage={len(coverage)}/12, duration_sim_s={elapsed:.1f}"
            ),
        )
        if goal_handle.is_cancel_requested:
            goal_handle.canceled()
        elif self._scan_cancelled(goal_handle, cancel_event):
            goal_handle.abort()
        elif success:
            goal_handle.succeed()
        else:
            goal_handle.abort()
        return result

    def _elapsed_sim_s(self):
        with self._condition:
            if self._clock_s is None:
                return 0.0
            return max(0.0, self._clock_s - self._scan_start_clock)


def main():
    rclpy.init()
    node = ScanManager()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
