import math
import os
import sys
import threading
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
from geometry_msgs.msg import PoseArray, PoseStamped
from rclpy.node import Node

from utils.math_tools import (
    matrix_to_xyz_euler,
    quat_to_leap_axes,
    quat_to_robot_hand_matrix,
    wrap_angle,
)


DEFAULT_CALIBRATION = {
    0: {"name": "Pouce",  "open_val":  0.038, "closed_val": -0.005},
    1: {"name": "Index",  "open_val": -0.320, "closed_val": -1.900},
    2: {"name": "Majeur", "open_val": -0.320, "closed_val": -1.950},
}
CALIBRATION_DELAY_SEC = 3.0

CURL_GAMMA = 0.85
CURL_GAIN = 1.15

# Verrouillage de la rotation de base du pouce (0.0 = alignement horizontal face aux 2 doigts)
THUMB_0_FIXED_ANGLE = 0.0

WRIST_ROLL_GAIN = 1.0
WRIST_PITCH_GAIN = 1.0
WRIST_YAW_GAIN = 1.0

# Signes [roll, pitch, yaw] et offsets neutres (rad) par côté :
# passer un élément à -1.0 si un axe du poignet droit tourne à l'envers dans le modèle XML
WRIST_AXIS_SIGN = {
    "left":  [1.0, 1.0, 1.0],
    "right": [1.0, 1.0, 1.0],
}
WRIST_ZERO_OFFSET = {
    "left":  [0.0, 0.0, 0.0],
    "right": [0.0, 0.0, 0.0],
}

# Réglages haute réactivité (basés sur l'horloge réelle et non le RTF simulé)
FINGER_EMA_ALPHA = 0.65
FINGER_DEADBAND = 0.005
MAX_CURL_RATE = 18.0       # unités/s (horloge réelle)

WRIST_EMA_ALPHA = 0.50
WRIST_DEADBAND = 0.012     # rad (~0.7 deg, évite les micro-mouvements quand seuls les doigts bougent)
MAX_WRIST_RATE = 10.0      # rad/s (horloge réelle)

SIGNAL_WARN_SEC = 0.30


class LeapTeleopSubscriber(Node):
    """Nœud ROS 2 écoutant /leap_motion/{left,right}/{fingers,wrist_pose}."""

    def __init__(self):
        super().__init__("mujoco_leap_teleop_controller")
        self.lock = threading.Lock()

        self.curls = {"left": [0.0, 0.0, 0.0], "right": [0.0, 0.0, 0.0]}
        self.raw_metrics = {
            "left": [DEFAULT_CALIBRATION[i]["open_val"] for i in range(3)],
            "right": [DEFAULT_CALIBRATION[i]["open_val"] for i in range(3)],
        }
        self.cal = {
            side: {i: dict(DEFAULT_CALIBRATION[i]) for i in range(3)}
            for side in ("left", "right")
        }

        self.palm_axes = {
            "left": (np.array([1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, -1.0])),
            "right": (np.array([1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, -1.0])),
        }

        self.wrist_rpy = {"left": [0.0, 0.0, 0.0], "right": [0.0, 0.0, 0.0]}
        self.latest_R = {"left": np.eye(3), "right": np.eye(3)}
        self.neutral_R_inv = {"left": np.eye(3), "right": np.eye(3)}

        self.last_seen = {"left": 0.0, "right": 0.0}
        self.pending_cal = None

        self.create_subscription(
            PoseArray, "/leap_motion/left/fingers", lambda msg: self._on_fingers("left", msg), 10
        )
        self.create_subscription(
            PoseArray, "/leap_motion/right/fingers", lambda msg: self._on_fingers("right", msg), 10
        )
        self.create_subscription(
            PoseStamped, "/leap_motion/left/wrist_pose", lambda msg: self._on_wrist("left", msg), 10
        )
        self.create_subscription(
            PoseStamped, "/leap_motion/right/wrist_pose", lambda msg: self._on_wrist("right", msg), 10
        )

    def _compute_finger_metric(self, side: str, finger_idx: int, pose) -> float:
        if finger_idx == 0:
            p = pose.position
            lat = p.x if side == "left" else -p.x
            return lat + 0.5 * p.y

        _, _, distal_forward = quat_to_leap_axes(pose.orientation)
        _, _, palm_forward = self.palm_axes[side]
        cos_theta = float(np.clip(np.dot(palm_forward, distal_forward), -1.0, 1.0))
        return -math.acos(cos_theta)

    def _compute_amplified_curl(self, side: str, finger_idx: int, metric: float) -> float:
        c = self.cal[side][finger_idx]
        span = c["open_val"] - c["closed_val"]
        if abs(span) <= 1e-6:
            return 0.0
        linear = float(np.clip((c["open_val"] - metric) / span, 0.0, 1.0))
        amplified = (linear ** CURL_GAMMA) * CURL_GAIN
        return float(np.clip(amplified, 0.0, 1.0))

    def _on_fingers(self, side: str, msg: PoseArray) -> None:
        if len(msg.poses) < 3:
            return
        now = time.monotonic()
        with self.lock:
            for i in (0, 1, 2):
                metric = self._compute_finger_metric(side, i, msg.poses[i])
                self.raw_metrics[side][i] = metric
                target_curl = self._compute_amplified_curl(side, i, metric)
                delta = target_curl - self.curls[side][i]
                if abs(delta) >= FINGER_DEADBAND or target_curl in (0.0, 1.0):
                    self.curls[side][i] += FINGER_EMA_ALPHA * delta
            self.last_seen[side] = now

    def _on_wrist(self, side: str, msg: PoseStamped) -> None:
        now = time.monotonic()
        axes = quat_to_leap_axes(msg.pose.orientation)
        R_cur = quat_to_robot_hand_matrix(msg.pose.orientation, side)
        signs = WRIST_AXIS_SIGN[side]
        offsets = WRIST_ZERO_OFFSET[side]
        with self.lock:
            self.palm_axes[side] = axes
            self.latest_R[side] = R_cur
            # Multiplication à droite : conserve les axes X/Y/Z du robot quelle que soit la pose neutre
            R_rel = R_cur @ self.neutral_R_inv[side]
            raw_rpy = matrix_to_xyz_euler(
                R_rel, WRIST_ROLL_GAIN, WRIST_PITCH_GAIN, WRIST_YAW_GAIN
            )
            target_rpy = [
                signs[i] * raw_rpy[i] + offsets[i] for i in range(3)
            ]
            for i in range(3):
                curr = self.wrist_rpy[side][i]
                delta = wrap_angle(target_rpy[i] - curr)
                if abs(delta) >= WRIST_DEADBAND:
                    self.wrist_rpy[side][i] = curr + WRIST_EMA_ALPHA * delta
            self.last_seen[side] = now

    def schedule_calibration(self, mode: str) -> None:
        labels = {
            "open": "MAINS OUVERTES",
            "closed": "POINGS FERMÉS",
            "neutral": "POIGNETS VERTICAUX",
        }
        now = time.monotonic()
        with self.lock:
            self.pending_cal = {
                "mode": mode,
                "label": labels[mode],
                "trigger_time": now + CALIBRATION_DELAY_SEC,
                "last_sec": int(math.ceil(CALIBRATION_DELAY_SEC)) + 1,
            }
        print(f"\n[LEAP-CAL {labels[mode]}] Place tes mains au-dessus du capteur...", flush=True)

    def process_pending_calibration(self) -> str | None:
        now = time.monotonic()
        with self.lock:
            if self.pending_cal is None:
                return None
            remaining = self.pending_cal["trigger_time"] - now
            if remaining > 0.0:
                sec_left = int(math.ceil(remaining))
                if sec_left < self.pending_cal["last_sec"]:
                    self.pending_cal["last_sec"] = sec_left
                    print(f"\n[LEAP-CAL {self.pending_cal['label']}] Capture dans {sec_left}s...", flush=True)
                return f"{self.pending_cal['label']} ({sec_left}s)"

            mode = self.pending_cal["mode"]
            label = self.pending_cal["label"]
            self.pending_cal = None

            updated = []
            for side in ("left", "right"):
                if self.last_seen[side] > 0.0 and (now - self.last_seen[side]) < 1.5:
                    if mode == "open":
                        self.cal[side][0]["open_val"] = self.raw_metrics[side][0] - 0.006
                        for i in (1, 2):
                            self.cal[side][i]["open_val"] = self.raw_metrics[side][i] - 0.12
                    elif mode == "closed":
                        for i in (0, 1, 2):
                            open_v = self.cal[side][i]["open_val"]
                            closed_v = self.raw_metrics[side][i]
                            min_span = 0.015 if i == 0 else 0.15
                            margin = max(0.005 if i == 0 else 0.05, (open_v - closed_v) * 0.12)
                            self.cal[side][i]["closed_val"] = min(open_v - min_span, closed_v + margin)
                    elif mode == "neutral":
                        self.neutral_R_inv[side] = self.latest_R[side].T
                        self.wrist_rpy[side] = list(WRIST_ZERO_OFFSET[side])
                    updated.append(side)

            if updated:
                print(f"\n[LEAP-CAL {label}] OK ! Enregistrée pour : {updated}", flush=True)
            else:
                print(f"\n[LEAP-CAL {label}] Échec : aucune main détectée au-dessus du capteur.", flush=True)
            return None

    def get_state(self):
        now = time.monotonic()
        with self.lock:
            curls_copy = {"left": list(self.curls["left"]), "right": list(self.curls["right"])}
            wrists_copy = {"left": list(self.wrist_rpy["left"]), "right": list(self.wrist_rpy["right"])}
            seen_ever = {side: (self.last_seen[side] > 0.0) for side in ("left", "right")}
            active = {
                side: (self.last_seen[side] > 0.0 and (now - self.last_seen[side]) <= SIGNAL_WARN_SEC)
                for side in ("left", "right")
            }
        return curls_copy, wrists_copy, seen_ever, active


def _clamp_to_joint_range(model: mujoco.MjModel, jnt_id: int, value: float) -> float:
    low, high = model.jnt_range[jnt_id]
    if low < high:
        return float(np.clip(value, low, high))
    return float(value)


def _get_closed_angle(model: mujoco.MjModel, jnt_id: int, fraction: float = 1.0) -> float:
    low, high = model.jnt_range[jnt_id]
    closed_limit = low if abs(low) > abs(high) else high
    return float(closed_limit * fraction)


class HandsLeapController:
    """
    Contrôleur modulaire des mains Dex3-1 (14 DDL) et poignets (6 DDL) via Leap Motion.
    """

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.wrist_enabled = True
        self._last_wall = time.monotonic()

        self.joint_name_to_id: dict[str, int] = {}
        for j in range(model.njnt):
            jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
            if jname:
                self.joint_name_to_id[jname] = j

        # Diagnostic au démarrage des 6 articulations de poignets dans le XML MuJoCo
        for side in ("left", "right"):
            info = []
            for suffix in ("wrist_roll_joint", "wrist_pitch_joint", "wrist_yaw_joint"):
                jname = f"{side}_{suffix}"
                jid = self.joint_name_to_id.get(jname, -1)
                if jid >= 0:
                    ax = np.round(model.jnt_axis[jid], 2).tolist()
                    rng = np.round(model.jnt_range[jid], 2).tolist()
                    info.append(f"{suffix}:ax={ax},rng={rng}")
                else:
                    info.append(f"{suffix}:ABSENT")
            print(f"[LEAP-WRIST {side.upper()}] " + " | ".join(info), flush=True)

        self.smoothed_curls = {"left": [0.0, 0.0, 0.0], "right": [0.0, 0.0, 0.0]}
        self.smoothed_wrists = {"left": [0.0, 0.0, 0.0], "right": [0.0, 0.0, 0.0]}

        if not rclpy.ok():
            rclpy.init()
        self.ros_node = LeapTeleopSubscriber()
        self.ros_thread = threading.Thread(target=rclpy.spin, args=(self.ros_node,), daemon=True)
        self.ros_thread.start()

        print("[LEAP] En écoute sur /leap_motion/{left,right}/{fingers,wrist_pose}...", flush=True)
        print("[LEAP] Touches : 'O' ouvert | 'F' fermé | 'N' neutre | 'W' poignets | 'B' verrou bras", flush=True)

    def on_key(self, keycode: int) -> None:
        if keycode in (ord("O"), ord("o")):
            self.ros_node.schedule_calibration("open")
        elif keycode in (ord("F"), ord("f")):
            self.ros_node.schedule_calibration("closed")
        elif keycode in (ord("N"), ord("n")):
            self.ros_node.schedule_calibration("neutral")
        elif keycode in (ord("W"), ord("w")):
            self.wrist_enabled = not self.wrist_enabled
            etat = "ACTIF" if self.wrist_enabled else "COUPÉ (policy RL seule)"
            print(f"\n[LEAP] Pilotage poignets Leap Motion : {etat}", flush=True)

    def _compute_finger_targets(self, side: str, curls: list[float]) -> dict[str, float]:
        thumb_curl, index_curl, middle_curl = curls
        sign_opp = 1.0 if side == "left" else -1.0

        explicit_map = {
            f"{side}_hand_thumb_0_joint": sign_opp * THUMB_0_FIXED_ANGLE,
        }
        curl_by_joint = {
            f"{side}_hand_thumb_1_joint": thumb_curl,
            f"{side}_hand_thumb_2_joint": thumb_curl,
            f"{side}_hand_index_0_joint": index_curl,
            f"{side}_hand_index_1_joint": index_curl,
            f"{side}_hand_middle_0_joint": middle_curl,
            f"{side}_hand_middle_1_joint": middle_curl,
        }

        out: dict[str, float] = {}
        for jname, val in explicit_map.items():
            jnt_id = self.joint_name_to_id.get(jname)
            if jnt_id is not None:
                out[jname] = _clamp_to_joint_range(self.model, jnt_id, val)
        for jname, frac in curl_by_joint.items():
            jnt_id = self.joint_name_to_id.get(jname)
            if jnt_id is not None:
                out[jname] = _get_closed_angle(self.model, jnt_id, frac)
        return out

    def step(self, log: bool = False) -> tuple[dict[str, list[float]], dict[str, float]]:
        now = time.monotonic()
        dt_wall = float(np.clip(now - self._last_wall, 0.005, 0.10))
        self._last_wall = now

        cal_status = self.ros_node.process_pending_calibration()
        target_curls, target_wrists, seen_ever, active = self.ros_node.get_state()

        max_finger_delta = MAX_CURL_RATE * dt_wall
        max_wrist_delta = MAX_WRIST_RATE * dt_wall

        wrist_overrides: dict[str, list[float]] = {}
        finger_targets: dict[str, float] = {}

        for side in ("left", "right"):
            for i in range(3):
                diff_f = target_curls[side][i] - self.smoothed_curls[side][i]
                self.smoothed_curls[side][i] += float(np.clip(diff_f, -max_finger_delta, max_finger_delta))

                diff_w = wrap_angle(target_wrists[side][i] - self.smoothed_wrists[side][i])
                self.smoothed_wrists[side][i] += float(np.clip(diff_w, -max_wrist_delta, max_wrist_delta))

            finger_targets.update(self._compute_finger_targets(side, self.smoothed_curls[side]))

            if self.wrist_enabled and seen_ever[side]:
                wrist_overrides[side] = list(self.smoothed_wrists[side])

        if log:
            l_c = [round(v, 2) for v in self.smoothed_curls["left"]]
            r_c = [round(v, 2) for v in self.smoothed_curls["right"]]
            l_w = [round(v, 2) for v in self.smoothed_wrists["left"]]
            r_w = [round(v, 2) for v in self.smoothed_wrists["right"]]
            l_st = "ACT" if active["left"] else "FIG"
            r_st = "ACT" if active["right"] else "FIG"
            cal_tag = f" | CAL:{cal_status}" if cal_status else ""
            print(f"[LEAP] G[{l_st}] C:{l_c} W:{l_w} | D[{r_st}] C:{r_c} W:{r_w}{cal_tag}", flush=True)

        return wrist_overrides, finger_targets

    def close(self) -> None:
        self.ros_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()