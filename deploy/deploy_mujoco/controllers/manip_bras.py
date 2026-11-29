import math
import os
import sys
import time

for _ros_path in (
    "/opt/ros/humble/local/lib/python3.10/dist-packages",
    "/opt/ros/humble/lib/python3.10/site-packages",
):
    if os.path.isdir(_ros_path) and _ros_path not in sys.path:
        sys.path.append(_ros_path)

import mujoco
import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, String


LEFT_ARM_JOINTS = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
]
RIGHT_ARM_JOINTS = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
]

# Posture neutre d'attente (bras horizontaux devant le buste, coudes légèrement fléchis)
NEUTRAL_ARM_TARGETS = {
    "left":  [-0.5 * math.pi, 0.05, 0.0, 0.20],
    "right": [-0.5 * math.pi, -0.05, 0.0, 0.20],
}

# Lissage et limiteur de vitesse (2,5 kg par main : préserve l'équilibre stationnaire RL)
ARM_EMA_ALPHA = 0.50
MAX_ARM_RATE = 2.5          # rad/s (horloge réelle)
SIGNAL_WARN_SEC = 0.40


class ArmPoseSubscriber(Node):
    """Nœud ROS 2 écoutant /arm_pose/{left,right}/joints et relayant la calibration A / Q."""

    def __init__(self):
        super().__init__("mujoco_manip_bras_controller")

        self.targets = {
            "left": list(NEUTRAL_ARM_TARGETS["left"]),
            "right": list(NEUTRAL_ARM_TARGETS["right"]),
        }
        self.last_seen = {"left": 0.0, "right": 0.0}

        self.pub_cal = self.create_publisher(String, "/arm_pose/calibrate", 10)
        self.create_subscription(
            Float64MultiArray, "/arm_pose/left/joints", lambda msg: self._on_arm("left", msg), 10
        )
        self.create_subscription(
            Float64MultiArray, "/arm_pose/right/joints", lambda msg: self._on_arm("right", msg), 10
        )

    def send_calibration(self, mode: str) -> None:
        self.pub_cal.publish(String(data=mode))
        label = "HAUTE (+45°)" if mode == "high" else "BASSE (0° horizontal)"
        print(f"\n[BRAS-CAL] Demande de calibration {label} envoyée (3s)...", flush=True)

    def _on_arm(self, side: str, msg: Float64MultiArray) -> None:
        if len(msg.data) < 4:
            return
        now = time.monotonic()
        for i in range(4):
            val = float(msg.data[i])
            self.targets[side][i] += ARM_EMA_ALPHA * (val - self.targets[side][i])
        self.last_seen[side] = now

    def get_state(self):
        now = time.monotonic()
        targets_copy = {
            "left": list(self.targets["left"]),
            "right": list(self.targets["right"]),
        }
        active = {
            side: (self.last_seen[side] > 0.0 and (now - self.last_seen[side]) <= SIGNAL_WARN_SEC)
            for side in ("left", "right")
        }
        return targets_copy, active


def _clamp_to_joint_range(model: mujoco.MjModel, jnt_id: int, value: float) -> float:
    low, high = model.jnt_range[jnt_id]
    if low < high:
        return float(np.clip(value, low, high))
    return float(value)


class ManipBrasController:
    """
    Contrôleur modulaire des épaules et coudes (8 DDL) via MediaPipe Pose (ROS 2).
    Utilise un spin non bloquant dans step() pour ne pas concurrencer le thread ROS
    de HandsLeapController.
    """

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self._last_wall = time.monotonic()

        self.joint_name_to_id: dict[str, int] = {}
        for j in range(model.njnt):
            jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
            if jname:
                self.joint_name_to_id[jname] = j

        self.smoothed_arms = {
            "left": list(NEUTRAL_ARM_TARGETS["left"]),
            "right": list(NEUTRAL_ARM_TARGETS["right"]),
        }

        if not rclpy.ok():
            rclpy.init()
        self.ros_node = ArmPoseSubscriber()
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self.ros_node)

        print("[BRAS] En écoute sur /arm_pose/{left,right}/joints...", flush=True)
        print("[BRAS] Touches : 'Q' cal. basse (0°) | 'A' cal. haute (+45°)", flush=True)

    def on_key(self, keycode: int) -> None:
        if keycode in (ord("A"), ord("a")):
            self.ros_node.send_calibration("high")
            self._executor.spin_once(timeout_sec=0.0)
        elif keycode in (ord("Q"), ord("q")):
            self.ros_node.send_calibration("low")
            self._executor.spin_once(timeout_sec=0.0)

    def step(self, log: bool = False) -> dict[str, float]:
        self._executor.spin_once(timeout_sec=0.0)

        now = time.monotonic()
        dt_wall = float(np.clip(now - self._last_wall, 0.005, 0.10))
        self._last_wall = now

        target_arms, active = self.ros_node.get_state()
        max_delta = MAX_ARM_RATE * dt_wall

        arm_targets: dict[str, float] = {}
        for side, joint_names in (("left", LEFT_ARM_JOINTS), ("right", RIGHT_ARM_JOINTS)):
            for i, jname in enumerate(joint_names):
                diff = target_arms[side][i] - self.smoothed_arms[side][i]
                self.smoothed_arms[side][i] += float(np.clip(diff, -max_delta, max_delta))

                jnt_id = self.joint_name_to_id.get(jname)
                if jnt_id is not None:
                    arm_targets[jname] = _clamp_to_joint_range(
                        self.model, jnt_id, self.smoothed_arms[side][i]
                    )

        if log:
            l_deg = [round(math.degrees(v), 1) for v in self.smoothed_arms["left"]]
            r_deg = [round(math.degrees(v), 1) for v in self.smoothed_arms["right"]]
            l_st = "ACT" if active["left"] else "FIG"
            r_st = "ACT" if active["right"] else "FIG"
            print(f"[BRAS] G[{l_st}]:{l_deg} | D[{r_st}]:{r_deg}", flush=True)

        return arm_targets

    def close(self) -> None:
        try:
            self._executor.remove_node(self.ros_node)
            self._executor.shutdown()
        except Exception:
            pass
        try:
            if rclpy.ok():
                self.ros_node.destroy_node()
        except Exception:
            pass