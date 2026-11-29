#!/usr/bin/env python3
"""
test_arm_robot.py — Script temporaire de validation des bras (épaules + coudes)
dans la scène MuJoCo du métro.

- Lance la simulation MuJoCo du métro avec la policy RL d'équilibre debout.
- Souscrit à /arm_pose/{left,right}/joints publiés par arm_ros_publisher.py.
- Relaie les touches A (cal. haute +45°) et Q (cal. basse 0°) vers /arm_pose/calibrate.
"""

import functools
import math
import os
import sys
import threading
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

for _ros_path in (
    "/opt/ros/humble/local/lib/python3.10/dist-packages",
    "/opt/ros/humble/lib/python3.10/site-packages",
):
    if os.path.isdir(_ros_path) and _ros_path not in sys.path:
        sys.path.append(_ros_path)

import mujoco
import mujoco.viewer
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, String

ARM_EMA_ALPHA = 0.45
MAX_ARM_RATE = 2.5          # rad/s (horloge réelle)
SIGNAL_TIMEOUT_SEC = 0.50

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
NEUTRAL_WRIST_JOINTS = [
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

CANONICAL_29_DOF = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]


class ArmPoseTestSubscriber(Node):
    """Écoute /arm_pose/{left,right}/joints et publie les commandes de calibration A / Q."""

    def __init__(self):
        super().__init__("mujoco_arm_pose_test_subscriber")
        self.lock = threading.Lock()
        self.targets = {
            "left":  [-0.5 * math.pi, 0.05, 0.0, 0.20],
            "right": [-0.5 * math.pi, -0.05, 0.0, 0.20],
        }
        self.smoothed = {
            "left": list(self.targets["left"]),
            "right": list(self.targets["right"]),
        }
        self.last_seen = {"left": 0.0, "right": 0.0}
        self._last_wall = time.monotonic()
        self._last_log = 0.0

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
        print(f"\n[ARM-TEST] Demande de calibration {label} envoyée (3s)...", flush=True)

    def _on_arm(self, side: str, msg: Float64MultiArray) -> None:
        if len(msg.data) < 4:
            return
        now = time.monotonic()
        with self.lock:
            for i in range(4):
                val = float(msg.data[i])
                self.targets[side][i] += ARM_EMA_ALPHA * (val - self.targets[side][i])
            self.last_seen[side] = now

    def get_arm_joint_dict(self) -> dict[str, float]:
        now = time.monotonic()
        dt = float(np.clip(now - self._last_wall, 0.005, 0.10))
        self._last_wall = now
        max_delta = MAX_ARM_RATE * dt

        with self.lock:
            for side in ("left", "right"):
                for i in range(4):
                    diff = self.targets[side][i] - self.smoothed[side][i]
                    self.smoothed[side][i] += float(np.clip(diff, -max_delta, max_delta))

            out: dict[str, float] = {}
            for jname, val in zip(LEFT_ARM_JOINTS, self.smoothed["left"]):
                out[jname] = val
            for jname, val in zip(RIGHT_ARM_JOINTS, self.smoothed["right"]):
                out[jname] = val
            for jname in NEUTRAL_WRIST_JOINTS:
                out[jname] = 0.0

            if now - self._last_log >= 1.0:
                self._last_log = now
                l_ok = (now - self.last_seen["left"]) <= SIGNAL_TIMEOUT_SEC
                r_ok = (now - self.last_seen["right"]) <= SIGNAL_TIMEOUT_SEC
                l_deg = [round(float(np.degrees(v)), 1) for v in self.smoothed["left"]]
                r_deg = [round(float(np.degrees(v)), 1) for v in self.smoothed["right"]]
                print(
                    f"[ARM-TEST] G[{'ACT' if l_ok else 'ATT'}]:{l_deg} deg | "
                    f"D[{'ACT' if r_ok else 'ATT'}]:{r_deg} deg",
                    flush=True,
                )
        return out


def _build_dof29_index_map(model: mujoco.MjModel | None) -> dict[str, int]:
    if model is not None:
        body_joints: list[str] = []
        for j in range(model.njnt):
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                continue
            jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
            if jname and "_hand_" not in jname:
                body_joints.append(jname)
        if len(body_joints) == 29:
            return {name: idx for idx, name in enumerate(body_joints)}

    return {name: idx for idx, name in enumerate(CANONICAL_29_DOF)}


def _setup_joystick_fallback() -> None:
    try:
        import pygame
        pygame.init()
        pygame.joystick.init()
        if pygame.joystick.get_count() > 0:
            return

        class _DummyJoystick:
            def __init__(self, idx: int = 0):
                self._idx = idx

            def init(self) -> None:
                pass

            def get_name(self) -> str:
                return "DummyStandingController"

            def get_numaxes(self) -> int:
                return 8

            def get_axis(self, _axis: int) -> float:
                return 0.0

            def get_numbuttons(self) -> int:
                return 16

            def get_button(self, _btn: int) -> int:
                return 0

            def get_numhats(self) -> int:
                return 1

            def get_hat(self, _hat: int) -> tuple[int, int]:
                return (0, 0)

        pygame.joystick.get_count = lambda: 1
        pygame.joystick.Joystick = _DummyJoystick
        print("[ARM-TEST] Aucune manette détectée : mode stationnaire actif (vx=0, vy=0).", flush=True)
    except Exception:
        pass


def _install_arm_test_hooks(arm_sub: ArmPoseTestSubscriber) -> None:
    import controllers.hands_leap as hands_mod
    import arbiter as arbiter_mod

    def _handle_cal_key(keycode: int) -> bool:
        if keycode in (ord("A"), ord("a")):
            arm_sub.send_calibration("high")
            return True
        if keycode in (ord("Q"), ord("q")):
            arm_sub.send_calibration("low")
            return True
        return False

    class _NeutralHandsStub:
        def __init__(self, _model):
            self.wrist_enabled = False

        def on_key(self, keycode: int) -> None:
            _handle_cal_key(keycode)

        def step(self, log: bool = False):
            return {}, {}

        def close(self) -> None:
            pass

    hands_mod.HandsLeapController = _NeutralHandsStub

    orig_launch_passive = mujoco.viewer.launch_passive

    @functools.wraps(orig_launch_passive)
    def _wrapped_launch_passive(model, data, *args, **kwargs):
        user_cb = kwargs.get("key_callback")

        def _combined_cb(keycode: int) -> None:
            _handle_cal_key(keycode)
            if callable(user_cb):
                user_cb(keycode)

        kwargs["key_callback"] = _combined_cb
        return orig_launch_passive(model, data, *args, **kwargs)

    mujoco.viewer.launch_passive = _wrapped_launch_passive

    OriginalArbiter = arbiter_mod.JointArbiter

    class _ArmTestArbiter(OriginalArbiter):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            model = None
            for obj in list(args) + list(kwargs.values()) + list(self.__dict__.values()):
                if isinstance(obj, mujoco.MjModel):
                    model = obj
                    break
            self._dof_map = _build_dof29_index_map(model)
            self._force_lock_and_apply()
            mapped_arms = {k: self._dof_map[k] for k in LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS if k in self._dof_map}
            print(f"[ARM-TEST] Hook actif sur vecteur 29-DDL : {mapped_arms}", flush=True)
            print("[ARM-TEST] Touches : [Q] calibration basse (0° horizontal) | [A] calibration haute (+45°)", flush=True)

        def _apply_to_vec29(self, vec: np.ndarray) -> None:
            if not isinstance(vec, np.ndarray) or vec.ndim != 1 or vec.shape[0] != 29:
                return
            joint_vals = arm_sub.get_arm_joint_dict()
            for jname, val in joint_vals.items():
                idx = self._dof_map.get(jname)
                if idx is not None:
                    vec[idx] = val

        def _force_lock_and_apply(self) -> None:
            for k, v in list(self.__dict__.items()):
                if isinstance(v, bool) and ("lock" in k.lower() or "manip" in k.lower()):
                    setattr(self, k, True)
                elif isinstance(v, np.ndarray) and v.ndim == 1 and v.shape[0] == 29:
                    self._apply_to_vec29(v)

        def __getattribute__(self, name: str):
            attr = super().__getattribute__(name)
            if name.startswith("_") or not callable(attr):
                return attr

            @functools.wraps(attr)
            def _wrapped(*args, **kwargs):
                self._force_lock_and_apply()
                res = attr(*args, **kwargs)
                if isinstance(res, np.ndarray) and res.ndim == 1 and res.shape[0] == 29:
                    self._apply_to_vec29(res)
                elif isinstance(res, tuple):
                    for item in res:
                        if isinstance(item, np.ndarray) and item.ndim == 1 and item.shape[0] == 29:
                            self._apply_to_vec29(item)
                return res

            return _wrapped

    arbiter_mod.JointArbiter = _ArmTestArbiter


def main() -> None:
    if not rclpy.ok():
        rclpy.init()

    arm_sub = ArmPoseTestSubscriber()
    ros_thread = threading.Thread(target=rclpy.spin, args=(arm_sub,), daemon=True)
    ros_thread.start()

    _setup_joystick_fallback()
    _install_arm_test_hooks(arm_sub)

    print("[ARM-TEST] Lancement de la simulation MuJoCo dans le métro...", flush=True)
    try:
        import run_sim
        if hasattr(run_sim, "main") and callable(run_sim.main):
            run_sim.main()
    finally:
        arm_sub.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()