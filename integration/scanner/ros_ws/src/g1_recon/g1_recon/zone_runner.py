#!/usr/bin/env python3
from g1_recon.g1_paths import G1_SCANNER_ROOT  # intégration rpl_deploy (M5b)
"""Mission 9, step 4: zone trajectory runner.

Executes the zone route (lanes + POI ring + return to start) with the
existing CmdVelMotionAdapter follower, records an MCAP bag during the run
and writes a runner report: waypoints, skipped waypoints, start pose,
end pose, loop-closure error and simulated duration.
"""
import json
import math
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import QoSProfile
from tf2_msgs.msg import TFMessage

from geometry_msgs.msg import Twist

from g1_recon.cmd_vel_adapter import CmdVelMotionAdapter
from g1_recon.scan_route import Pose2, wrap_angle
from g1_recon.zone_route import plan_zone_route


class ZoneRunner(Node):

    def __init__(self):
        super().__init__("zone_runner")
        self._pose = None
        self._clock_s = None
        self._estop_active = False
        self._manual_until = 0.0
        self.condition = __import__("threading").Condition()
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(
            TFMessage, "/tf", self._tf_callback, QoSProfile(depth=100))
        from rosgraph_msgs.msg import Clock
        self.create_subscription(
            Clock, "/clock", self._clock_callback, QoSProfile(depth=10))
        self.create_subscription(
            Twist, "/cmd_vel_manual", self._manual_callback, QoSProfile(depth=5))
        from std_msgs.msg import Bool
        self.create_subscription(
            Bool, "/estop", self._estop_callback, QoSProfile(depth=5))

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
        with self.condition:
            for transform in message.transforms:
                if transform.child_frame_id == "pelvis":
                    translation = transform.transform.translation
                    self._pose = Pose2(
                        float(translation.x),
                        float(translation.y),
                        self._yaw_from_quaternion(
                            transform.transform.rotation),
                    )
            self.condition.notify_all()

    def _clock_callback(self, message):
        with self.condition:
            self._clock_s = (float(message.clock.sec)
                             + float(message.clock.nanosec) / 1e9)
            self.condition.notify_all()

    def _manual_callback(self, message):
        if abs(message.linear.x) > 0 or abs(message.angular.z) > 0:
            self._manual_until = time.monotonic() + 0.25

    def _estop_callback(self, message):
        self._estop_active = bool(message.data)

    def _current_pose(self):
        with self.condition:
            return (self._pose.x, self._pose.y, self._pose.yaw) \
                if self._pose else None

    def _publish_command(self, linear_x, angular_z):
        command = Twist()
        command.linear.x = float(linear_x)
        command.angular.z = float(angular_z)
        self.cmd_pub.publish(command)

    def _send_command(self, linear_x, _, angular_z):
        if self._estop_active:
            self._publish_command(0.0, 0.0)
        elif time.monotonic() >= self._manual_until:
            self._publish_command(linear_x, angular_z)

    def wait_pose(self, timeout_s=30.0):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            pose = self._current_pose()
            if pose is not None and self._clock_s is not None:
                return pose
            time.sleep(0.1)
        raise TimeoutError("backend did not publish pose and /clock")

    def run_route(self, waypoints, timeout_per_waypoint_s=90.0,
                  skipped=None, log_prefix=""):
        # V4.8 : distinguer "non fourni" (créer la liste) d'une liste vide
        # FOURNIE (le job suit les skips) — `(skipped or [])` ajoutait les
        # skips à une liste jetable quand la liste fournie était vide, et
        # le job perdait toute trace d'interruption (E-stop -> "terminé").
        if skipped is None:
            skipped = []
        path_length = 0.0
        previous = self._current_pose()
        for index, waypoint in enumerate(waypoints):
            if self._estop_active:
                skipped.append({"index": index, "reason": "estop"})
                continue
            adapter = CmdVelMotionAdapter(
                self._current_pose,
                self._send_command,
                cancelled=lambda: self._estop_active
                or time.monotonic() < self._manual_until,
                max_vx=1.0,
                max_wz=1.57,
                timeout_s=timeout_per_waypoint_s,
            )
            try:
                reached = adapter.go_to(waypoint)
            except (RuntimeError, TimeoutError) as error:
                # V4.8 : une annulation (E-stop ou reprise manuelle) est
                # une interruption opérateur, classée "estop" — sinon le
                # job la confond avec un échec de waypoint et déclare le
                # parcours "terminé" alors qu'il a été interrompu.
                reason = ("estop" if "cancel" in str(error).lower()
                          else str(error))
                print(f"{log_prefix}waypoint_{index}_skipped={error}",
                      flush=True)
                skipped.append(
                    {"index": index, "waypoint": list(waypoint),
                     "reason": reason})
                continue
            if previous is not None:
                path_length += math.hypot(reached.x - previous[0],
                                          reached.y - previous[1])
            previous = (reached.x, reached.y, reached.yaw)
            print(f"{log_prefix}waypoint_{index}_reached="
                  f"[{reached.x:.3f},{reached.y:.3f},{reached.yaw:.3f}]",
                  flush=True)
        return path_length


def record_bag(topics, bag):
    bag.parent.mkdir(parents=True, exist_ok=True)
    log = (Path(f"{G1_SCANNER_ROOT}/data/logs") / f"{bag.name}_record.log").open("w")
    return subprocess.Popen(
        ["ros2", "bag", "record", "-s", "mcap", "-o", str(bag)] + topics,
        stdout=log, stderr=subprocess.STDOUT)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zone-file", required=True,
                        help="YAML: zone bbox, obstacles, poi, start pose")
    parser.add_argument("--report", required=True)
    parser.add_argument("--config", default=f"{G1_SCANNER_ROOT}/config/recon.yaml")
    args = parser.parse_args()

    spec = yaml.safe_load(Path(args.zone_file).read_text())
    recon_cfg = yaml.safe_load(Path(args.config).read_text())
    far_plane = float(recon_cfg["render"]["far_plane_m"])
    # Géométrie caméra pour la planification des viewpoints. M5b (intégration
    # RPL) : valeurs par défaut = rig D435i du modèle RPL (d435_rig.xml,
    # PROVISOIRE jusqu'à calibration physique) — hauteur = pelvis stance
    # 0.793 m (mesuré M3) + offset mount 0.42987 m ≈ 1.223 m ; pitch = tilt
    # URDF 0.8308 rad ; vfov = caméra couleur 42° (depth alignée couleur).
    # Overridables par env. Ancien simulateur (historique) : 1.26687 m,
    # 0.830776724 rad, fovy 43 (docs/DECISIONS.md).
    cam_height = float(os.environ.get("G1_CAM_HEIGHT_M", "1.2229"))
    pitch = float(os.environ.get("G1_CAM_PITCH_RAD", "0.8308"))
    vfov = float(os.environ.get("G1_CAM_VFOV_DEG", "42.0"))

    route, info = plan_zone_route(
        tuple(spec["zone_bbox_xy"]),
        cam_height, pitch, vfov, far_plane,
        obstacles=[tuple(o) for o in spec.get("obstacles_xy", [])],
        poi_xy=spec.get("poi_xy_m", spec.get("poi_xy")),
        start_pose=tuple(spec["start_pose_xy_yaw"]),
    )

    rclpy.init()
    node = ZoneRunner()
    import threading

    from rclpy.executors import SingleThreadedExecutor

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    start_pose = node.wait_pose()
    start_clock = node._clock_s

    topics = [
        line.strip()
        for line in Path(f"{G1_SCANNER_ROOT}/config/rosbag_topics.txt").read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    bag = Path(f"{G1_SCANNER_ROOT}/data/bags") / (
        "zone_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    recorder = record_bag(topics, bag)
    time.sleep(1.0)
    skipped = []
    wall_start = time.monotonic()
    path_length = node.run_route(route, skipped=skipped,
                                 log_prefix="zone_")
    wall_duration = time.monotonic() - wall_start
    node._publish_command(0.0, 0.0)
    time.sleep(1.0)
    recorder.terminate()
    recorder.wait(timeout=20.0)

    end_pose = node._current_pose() or (float("nan"),) * 3
    loop_error = math.hypot(end_pose[0] - start_pose[0],
                            end_pose[1] - start_pose[1])
    sim_duration = node._clock_s - start_clock
    report = {
        "zone_file": str(args.zone_file),
        "bag": str(bag),
        "footprint_values": {
            "camera_height_m": cam_height,
            "camera_pitch_rad": pitch,
            "vfov_deg": vfov,
            "far_plane_m": far_plane,
        },
        "planning": info,
        "start_pose": list(start_pose),
        "end_pose": list(end_pose),
        "loop_closure_error_m": round(loop_error, 4),
        "path_length_m": round(path_length, 3),
        "skipped_waypoints": skipped,
        "wall_duration_s": round(wall_duration, 1),
        "sim_duration_s": round(sim_duration, 2),
    }
    # Path length accumulates the distance between waypoints actually
    # reached; the loop-closure error is measured start pose vs end pose.
    Path(args.report).write_text(yaml.safe_dump(report, sort_keys=False))
    print(f"zone_report={args.report}")
    print(f"loop_closure_error_m={loop_error:.4f}")
    print(f"skipped={len(skipped)}")
    # Stop the executor BEFORE destroying the node: spinning through a node
    # teardown raises std::terminate ("terminate called without an active
    # exception") and aborts the process after the report is written.
    executor.remove_node(node)
    executor.shutdown()
    spinner.join(timeout=5.0)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
