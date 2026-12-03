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
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node

from utils.math_tools import (
    matrix_to_xyz_euler,
    quat_to_robot_hand_matrix,
    wrap_angle,
)


# Écartement (en mètres) entre la pulpe du pouce (pose 0) et les 4 autres doigts (poses 1..4)
DEFAULT_GAP_OPEN_M = 0.115    # Main ouverte (~11.5 cm entre pouce et doigts)
DEFAULT_GAP_CLOSED_M = 0.024  # Pince fermée (~2.4 cm centre-à-centre au contact des pulpes)
CALIBRATION_DELAY_SEC = 3.0

PINCH_GAMMA = 0.90
PINCH_GAIN = 1.08

WRIST_ROLL_GAIN = 1.0
WRIST_PITCH_GAIN = 1.0
WRIST_YAW_GAIN = 1.0

# Réglages haute réactivité (horloge réelle)
GRIPPER_EMA_ALPHA = 0.65
GRIPPER_DEADBAND = 0.005
MAX_CLOSURE_RATE = 18.0    # unités/s (0.0 = ouvert, 1.0 = fermé)

WRIST_EMA_ALPHA = 0.50
WRIST_DEADBAND = 0.012     # rad (~0.7 deg)
MAX_WRIST_RATE = 10.0      # rad/s

SIGNAL_WARN_SEC = 0.30

_NON_GRIPPER_KEYWORDS = (
    "shoulder", "elbow", "wrist", "wheel", "base",
    "torso", "head", "waist", "hip", "knee", "ankle", "canette",
)
_GRIPPER_KEYWORDS = (
    "gripper", "jaw", "finger", "hand", "pince", "clamp", "dex1",
)


class LeapDex1Subscriber(Node):
    """Nœud ROS 2 : poignets + espacement Playmobil (pouce vs 4 doigts) pour pinces Dex1."""

    def __init__(self):
        super().__init__("mujoco_leap_dex1_controller")
        self.lock = threading.Lock()

        # 0.0 = pince ouverte, 1.0 = pince complètement fermée
        self.closure = {"left": 0.0, "right": 0.0}
        self.raw_gap_m = {"left": DEFAULT_GAP_OPEN_M, "right": DEFAULT_GAP_OPEN_M}
        self.cal = {
            side: {"open_m": DEFAULT_GAP_OPEN_M, "closed_m": DEFAULT_GAP_CLOSED_M}
            for side in ("left", "right")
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

    @staticmethod
    def _compute_playmobil_gap(poses) -> float:
        """Distance effective (en m) entre le pouce (mâchoire 1) et les 4 doigts (mâchoire 2)."""
        thumb = np.array([poses[0].position.x, poses[0].position.y, poses[0].position.z], dtype=np.float64)
        n_fingers = min(len(poses), 5)
        dists = []
        for idx in range(1, n_fingers):
            tip = np.array([poses[idx].position.x, poses[idx].position.y, poses[idx].position.z], dtype=np.float64)
            dists.append(float(np.linalg.norm(tip - thumb)))
        if not dists:
            return DEFAULT_GAP_OPEN_M
        return 0.75 * min(dists) + 0.25 * (sum(dists) / len(dists))

    def _gap_to_closure(self, side: str, gap_m: float) -> float:
        c = self.cal[side]
        span = c["open_m"] - c["closed_m"]
        if span <= 1e-4:
            return 0.0
        linear = float(np.clip((c["open_m"] - gap_m) / span, 0.0, 1.0))
        amplified = (linear ** PINCH_GAMMA) * PINCH_GAIN
        return float(np.clip(amplified, 0.0, 1.0))

    def _on_fingers(self, side: str, msg: PoseArray) -> None:
        if len(msg.poses) < 2:
            return
        now = time.monotonic()
        gap_m = self._compute_playmobil_gap(msg.poses)
        with self.lock:
            self.raw_gap_m[side] = gap_m
            target_closure = self._gap_to_closure(side, gap_m)
            delta = target_closure - self.closure[side]
            if abs(delta) >= GRIPPER_DEADBAND or target_closure in (0.0, 1.0):
                self.closure[side] += GRIPPER_EMA_ALPHA * delta
            self.last_seen[side] = now

    def _on_wrist(self, side: str, msg: PoseStamped) -> None:
        now = time.monotonic()
        R_cur = quat_to_robot_hand_matrix(msg.pose.orientation, side)
        with self.lock:
            self.latest_R[side] = R_cur
            R_rel = self.neutral_R_inv[side] @ R_cur
            target_rpy = matrix_to_xyz_euler(
                R_rel, WRIST_ROLL_GAIN, WRIST_PITCH_GAIN, WRIST_YAW_GAIN
            )
            for i in range(3):
                curr = self.wrist_rpy[side][i]
                delta = wrap_angle(target_rpy[i] - curr)
                if abs(delta) >= WRIST_DEADBAND:
                    self.wrist_rpy[side][i] = curr + WRIST_EMA_ALPHA * delta
            self.last_seen[side] = now

    def schedule_calibration(self, mode: str) -> None:
        labels = {
            "open": "MAINS OUVERTES (PINCE OUVERTE)",
            "closed": "POUCE + DOIGTS EN CONTACT (PINCE FERMÉE)",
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
                if self.last_seen[side] > 0.0 and (now - self.last_seen[side]) < 0.8:
                    if mode == "open":
                        self.cal[side]["open_m"] = max(self.raw_gap_m[side] - 0.004, self.cal[side]["closed_m"] + 0.025)
                    elif mode == "closed":
                        open_m = self.cal[side]["open_m"]
                        closed_m = self.raw_gap_m[side] + 0.003
                        self.cal[side]["closed_m"] = min(open_m - 0.025, closed_m)
                    elif mode == "neutral":
                        self.neutral_R_inv[side] = self.latest_R[side].T
                    updated.append(side)

            if updated:
                print(f"\n[LEAP-CAL {label}] OK ! Enregistrée pour : {updated}", flush=True)
            else:
                print(f"\n[LEAP-CAL {label}] Échec : aucune main détectée au-dessus du capteur.", flush=True)
            return None

    def get_state(self):
        now = time.monotonic()
        with self.lock:
            closure_copy = dict(self.closure)
            gaps_copy = dict(self.raw_gap_m)
            wrists_copy = {"left": list(self.wrist_rpy["left"]), "right": list(self.wrist_rpy["right"])}
            seen_ever = {side: (self.last_seen[side] > 0.0) for side in ("left", "right")}
            active = {
                side: (self.last_seen[side] > 0.0 and (now - self.last_seen[side]) <= SIGNAL_WARN_SEC)
                for side in ("left", "right")
            }
        return closure_copy, gaps_copy, wrists_copy, seen_ever, active


class HandsLeapController:
    """
    Contrôleur des pinces Dex1 (logique Playmobil : espacement pouce <-> 4 doigts)
    et des poignets (6 DDL) via Leap Motion.
    """

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.wrist_enabled = True
        self.invert_gripper = os.environ.get("DEX1_INVERT", "0") == "1"
        self._last_wall = time.monotonic()

        self.gripper_joints: dict[str, list[tuple[str, int, float, float]]] = {"left": [], "right": []}
        self._discover_dex1_joints()

        self.smoothed_closure = {"left": 0.0, "right": 0.0}
        self.smoothed_wrists = {"left": [0.0, 0.0, 0.0], "right": [0.0, 0.0, 0.0]}

        if not rclpy.ok():
            rclpy.init()
        self.ros_node = LeapDex1Subscriber()
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self.ros_node)
        self.ros_thread = threading.Thread(target=self._spin_loop, daemon=True)
        self.ros_thread.start()

        print(
            f"[LEAP-DEX1] Pinces détectées : G={[j[0] for j in self.gripper_joints['left']]} | "
            f"D={[j[0] for j in self.gripper_joints['right']]}",
            flush=True,
        )
        print(
            "[LEAP-DEX1] Touches : 'O' pince ouverte | 'F' pince fermée | 'N' poignets neutres | "
            "'W' poignets ON/OFF | 'I' inverser sens pince",
            flush=True,
        )

    def _spin_loop(self) -> None:
        try:
            self._executor.spin()
        except Exception:
            pass

    def _discover_dex1_joints(self) -> None:
        """Détecte automatiquement les joints de mâchoires Dex1 gauche et droite dans le modèle MuJoCo."""
        passive_mimic_jnts: set[int] = set()
        for eq_id in range(self.model.neq):
            if self.model.eq_type[eq_id] == mujoco.mjtEq.mjEQ_JOINT and self.model.eq_active0[eq_id]:
                passive_mimic_jnts.add(int(self.model.eq_obj1id[eq_id]))

        for j in range(self.model.njnt):
            jname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
            low_name = jname.lower()
            if not low_name:
                continue
            if any(bad in low_name for bad in _NON_GRIPPER_KEYWORDS):
                continue
            if not any(kw in low_name for kw in _GRIPPER_KEYWORDS):
                continue

            if "left" in low_name or low_name.startswith("l_"):
                side = "left"
            elif "right" in low_name or low_name.startswith("r_"):
                side = "right"
            else:
                continue

            # Ignore les mâchoires esclaves pilotées par contrainte <equality> si un joint maître existe
            if j in passive_mimic_jnts:
                continue

            j_min, j_max = float(self.model.jnt_range[j, 0]), float(self.model.jnt_range[j, 1])
            if j_min >= j_max:
                j_min, j_max = 0.0, 0.04

            # Convention par défaut : 0 (ou borne la plus proche de 0) = ouvert, borne opposée = fermé
            if abs(j_min) <= abs(j_max):
                open_pos, closed_pos = j_min, j_max
            else:
                open_pos, closed_pos = j_max, j_min

            self.gripper_joints[side].append((jname, j, open_pos, closed_pos))

    def on_key(self, keycode: int) -> None:
        if keycode in (ord("O"), ord("o")):
            self.ros_node.schedule_calibration("open")
        elif keycode in (ord("F"), ord("f")):
            self.ros_node.schedule_calibration("closed")
        elif keycode in (ord("N"), ord("n")):
            self.ros_node.schedule_calibration("neutral")
        elif keycode in (ord("W"), ord("w")):
            self.wrist_enabled = not self.wrist_enabled
            etat = "ACTIF" if self.wrist_enabled else "COUPÉ"
            print(f"\n[LEAP-DEX1] Pilotage poignets : {etat}", flush=True)
        elif keycode in (ord("I"), ord("i")):
            self.invert_gripper = not self.invert_gripper
            print(f"\n[LEAP-DEX1] Sens pince inversé : {self.invert_gripper}", flush=True)

    def _compute_dex1_targets(self, side: str, closure: float) -> dict[str, float]:
        eff_closure = (1.0 - closure) if self.invert_gripper else closure
        out: dict[str, float] = {}
        for jname, _, open_pos, closed_pos in self.gripper_joints[side]:
            out[jname] = float(open_pos + eff_closure * (closed_pos - open_pos))
        return out

    def step(self, log: bool = False) -> tuple[dict[str, list[float]], dict[str, float]]:
        now = time.monotonic()
        dt_wall = float(np.clip(now - self._last_wall, 0.005, 0.10))
        self._last_wall = now

        cal_status = self.ros_node.process_pending_calibration()
        target_closure, raw_gaps, target_wrists, seen_ever, active = self.ros_node.get_state()

        max_closure_delta = MAX_CLOSURE_RATE * dt_wall
        max_wrist_delta = MAX_WRIST_RATE * dt_wall

        wrist_overrides: dict[str, list[float]] = {}
        gripper_targets: dict[str, float] = {}

        for side in ("left", "right"):
            diff_c = target_closure[side] - self.smoothed_closure[side]
            self.smoothed_closure[side] += float(np.clip(diff_c, -max_closure_delta, max_closure_delta))

            for i in range(3):
                diff_w = wrap_angle(target_wrists[side][i] - self.smoothed_wrists[side][i])
                self.smoothed_wrists[side][i] += float(np.clip(diff_w, -max_wrist_delta, max_wrist_delta))

            gripper_targets.update(self._compute_dex1_targets(side, self.smoothed_closure[side]))

            if self.wrist_enabled and seen_ever[side]:
                wrist_overrides[side] = list(self.smoothed_wrists[side])

        if log:
            l_st = "ACT" if active["left"] else "FIG"
            r_st = "ACT" if active["right"] else "FIG"
            cal_tag = f" | CAL:{cal_status}" if cal_status else ""
            print(
                f"[LEAP-DEX1] G[{l_st}] ferm={self.smoothed_closure['left']*100:3.0f}% (gap={raw_gaps['left']*100:.1f}cm) | "
                f"D[{r_st}] ferm={self.smoothed_closure['right']*100:3.0f}% (gap={raw_gaps['right']*100:.1f}cm){cal_tag}",
                flush=True,
            )

        return wrist_overrides, gripper_targets

    def close(self) -> None:
        try:
            self._executor.shutdown(timeout_sec=0.5)
        except Exception:
            pass
        try:
            self.ros_node.destroy_node()
        except Exception:
            pass