import math
import os
import sys
import threading
import time

for _ros_path in (
    "/opt/ros/humble/local/lib/python3.10/dist-packages",
    "/opt/ros/humble/lib/python3.10/dist-packages",
):
    if os.path.isdir(_ros_path) and _ros_path not in sys.path:
        sys.path.append(_ros_path)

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
DEFAULT_GAP_OPEN_M = 0.115
DEFAULT_GAP_CLOSED_M = 0.024

PINCH_GAMMA = 0.90
PINCH_GAIN = 1.08

GRIPPER_EMA_ALPHA = 0.65
GRIPPER_DEADBAND = 0.005

# Paramètres des 3 axes élémentaires du poignet : [roll (rotation), pitch (haut/bas), yaw (gauche/droite)]
WRIST_GAINS = [0.90, 0.90, 0.90]
WRIST_SIGNS = [1.0, 1.0, 1.0]
WRIST_LIMITS = [0.85, 0.75, 0.75]   # rad max par axe
WRIST_DEADBAND = 0.015              # rad (~0.85 deg) filtre le tremblement statique

# Filtre 2e ordre amorti (trajectoire C1 sans à-coup)
WRIST_OMEGA = 14.0                  # rad/s
WRIST_ZETA = 1.05                   # léger sur-amortissement (zéro rebond)


def _rot_to_rpy(R_rel: np.ndarray) -> list[float]:
    try:
        rpy = matrix_to_xyz_euler(R_rel, 1.0, 1.0, 1.0)
    except TypeError:
        rpy = matrix_to_xyz_euler(R_rel)
    return [float(rpy[0]), float(rpy[1]), float(rpy[2])]


class _LeapDex1Node(Node):
    """Nœud ROS 2 écoutant /leap_motion/{left,right}/{wrist_pose,fingers}."""

    def __init__(self):
        super().__init__("g1d_leap_playmobil_node")
        self.lock = threading.Lock()

        self.pos = {
            "left": np.zeros(3, dtype=np.float64),
            "right": np.zeros(3, dtype=np.float64),
        }
        self.pos_neutral: dict[str, np.ndarray | None] = {
            "left": None,
            "right": None,
        }
        self.R_cur = {
            "left": np.eye(3, dtype=np.float64),
            "right": np.eye(3, dtype=np.float64),
        }
        self.R_neutral: dict[str, np.ndarray | None] = {
            "left": None,
            "right": None,
        }
        self._awaiting_neutral = {"left": True, "right": True}
        self.raw_target_rpy = {
            "left": [0.0, 0.0, 0.0],
            "right": [0.0, 0.0, 0.0],
        }
        self.signs = list(WRIST_SIGNS)

        # 0.0 = pince ouverte, 1.0 = pince complètement fermée
        self.closure = {"left": 0.0, "right": 0.0}
        self.raw_gap_m = {"left": DEFAULT_GAP_OPEN_M, "right": DEFAULT_GAP_OPEN_M}
        self.cal = {
            side: {"open_m": DEFAULT_GAP_OPEN_M, "closed_m": DEFAULT_GAP_CLOSED_M}
            for side in ("left", "right")
        }
        self.invert = os.environ.get("DEX1_INVERT", "0") == "1"

        self.last_wrist_seen = {"left": 0.0, "right": 0.0}
        self.last_fingers_seen = {"left": 0.0, "right": 0.0}

        self.create_subscription(
            PoseStamped, "/leap_motion/left/wrist_pose", lambda m: self._on_wrist("left", m), 10
        )
        self.create_subscription(
            PoseStamped, "/leap_motion/right/wrist_pose", lambda m: self._on_wrist("right", m), 10
        )
        self.create_subscription(
            PoseArray, "/leap_motion/left/fingers", lambda m: self._on_fingers("left", m), 10
        )
        self.create_subscription(
            PoseArray, "/leap_motion/right/fingers", lambda m: self._on_fingers("right", m), 10
        )

    @staticmethod
    def _compute_playmobil_gap(poses) -> float:
        """Distance effective (m) entre le pouce (pose 0) et les 4 autres doigts (poses 1..4)."""
        t = poses[0].position
        thumb = np.array([float(t.x), float(t.y), float(t.z)], dtype=np.float64)
        n_fingers = min(len(poses), 5)
        dists = []
        for idx in range(1, n_fingers):
            p = poses[idx].position
            tip = np.array([float(p.x), float(p.y), float(p.z)], dtype=np.float64)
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
        val = float(np.clip((linear ** PINCH_GAMMA) * PINCH_GAIN, 0.0, 1.0))
        return (1.0 - val) if self.invert else val

    def _on_wrist(self, side: str, msg: PoseStamped) -> None:
        now = time.monotonic()
        p = msg.pose.position
        pos_new = np.array([float(p.x), float(p.y), float(p.z)], dtype=np.float64)
        R_hand = quat_to_robot_hand_matrix(msg.pose.orientation, side)

        with self.lock:
            self.pos[side] = pos_new
            self.R_cur[side] = R_hand

            # Verrouille la pose neutre au démarrage ou dès que la main revient après un countdown N
            if self.R_neutral[side] is None or self._awaiting_neutral[side]:
                self.R_neutral[side] = R_hand.copy()
                self.pos_neutral[side] = pos_new.copy()
                self._awaiting_neutral[side] = False
                self.raw_target_rpy[side] = [0.0, 0.0, 0.0]

            R_rel = self.R_neutral[side].T @ R_hand
            rpy = _rot_to_rpy(R_rel)

            for i in range(3):
                val = self.signs[i] * WRIST_GAINS[i] * wrap_angle(rpy[i])
                val = float(np.clip(val, -WRIST_LIMITS[i], WRIST_LIMITS[i]))
                if abs(val - self.raw_target_rpy[side][i]) >= WRIST_DEADBAND:
                    self.raw_target_rpy[side][i] = val

            self.last_wrist_seen[side] = now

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
            self.last_fingers_seen[side] = now


class LeapInput:
    """Pont Leap Motion -> G1-D (poignets 3 axes RPY fluides + pince Dex1 + calibration countdown)."""

    def __init__(self, gripper: bool = True):
        self.gripper = bool(gripper)
        self.wrist_enabled = True

        # État du filtre 2e ordre [position, vitesse] par côté et par axe
        self._q = {"left": np.zeros(3, dtype=np.float64), "right": np.zeros(3, dtype=np.float64)}
        self._qd = {"left": np.zeros(3, dtype=np.float64), "right": np.zeros(3, dtype=np.float64)}

        # État du compte à rebours de calibration : (mode, deadline, last_announced_sec)
        self._calib_job: tuple[str, float, int] | None = None

        if not rclpy.ok():
            rclpy.init()

        self.node = _LeapDex1Node()
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()
        print("[LeapInput] En ecoute sur /leap_motion/{left,right}/{wrist_pose,fingers}", flush=True)

    def _spin(self) -> None:
        while not self._stop_event.is_set() and rclpy.ok():
            try:
                self.executor.spin_once(timeout_sec=0.02)
            except Exception:
                time.sleep(0.01)

    def sample(self, side: str, timeout: float):
        now = time.monotonic()
        with self.node.lock:
            last_t = max(self.node.last_wrist_seen[side], self.node.last_fingers_seen[side])
            if last_t <= 0.0 or (now - last_t) > float(timeout):
                return None
            pos = self.node.pos[side].copy()
            R = self.node.R_cur[side].copy()
            raw_gap_m = float(self.node.raw_gap_m[side])
            closure = float(self.node.closure[side])

        curls = [closure] * 5
        return pos, R, raw_gap_m, curls

    def start_calibration(self, mode: str, duration: float = 3.0) -> None:
        """Démarre un compte à rebours avant de capturer 'neutral', 'open' ou 'closed'."""
        sec = max(1, int(math.ceil(duration)))
        labels = {
            "neutral": "Pose neutre (2 mains paralleles au-dessus du capteur)",
            "open": "Pince OUVERTE (ecarter les doigts)",
            "closed": "Pince FERMEE (pincer pouce-index)",
        }
        label = labels.get(mode, mode)
        self._calib_job = (mode, time.monotonic() + float(duration), sec)
        print(f"[Calib] {label} -> capture dans {sec}...", flush=True)

    def poll_calibration(self) -> str | None:
        """Gère l'affichage du décompte et exécute la capture à t=0. Retourne le mode capturé ou None."""
        if self._calib_job is None:
            return None

        mode, deadline, last_sec = self._calib_job
        now = time.monotonic()
        rem = deadline - now

        if rem > 0.0:
            cur_sec = int(math.ceil(rem))
            if cur_sec < last_sec:
                self._calib_job = (mode, deadline, cur_sec)
                print(f"[Calib] {cur_sec}...", flush=True)
            return None

        self._calib_job = None

        if mode == "neutral":
            status = {}
            with self.node.lock:
                for side in ("left", "right"):
                    seen_recently = (
                        self.node.last_wrist_seen[side] > 0.0
                        and (now - self.node.last_wrist_seen[side]) < 1.5
                    )
                    if seen_recently:
                        self.node.R_neutral[side] = self.node.R_cur[side].copy()
                        self.node.pos_neutral[side] = self.node.pos[side].copy()
                        self.node._awaiting_neutral[side] = False
                        status[side] = "OK"
                    else:
                        self.node.R_neutral[side] = None
                        self.node.pos_neutral[side] = None
                        self.node._awaiting_neutral[side] = True
                        status[side] = "en attente main"
                    # Ramène les consignes poignets vers la pose parallèle par défaut [0, 0, 0]
                    self.node.raw_target_rpy[side] = [0.0, 0.0, 0.0]

            print(
                f"[Calib] Neutre capture ! Mains paralleles = pose par defaut "
                f"(G: {status['left']}, D: {status['right']})",
                flush=True,
            )
            return "neutral"

        if mode in ("open", "closed"):
            msgs = []
            with self.node.lock:
                for side in ("left", "right"):
                    seen_recently = (
                        self.node.last_fingers_seen[side] > 0.0
                        and (now - self.node.last_fingers_seen[side]) < 1.5
                    )
                    if not seen_recently:
                        msgs.append(f"{side}: main non detectee")
                        continue
                    raw_gap_m = float(self.node.raw_gap_m[side])
                    if mode == "open":
                        self.node.cal[side]["open_m"] = max(
                            raw_gap_m - 0.004, self.node.cal[side]["closed_m"] + 0.025
                        )
                    else:
                        self.node.cal[side]["closed_m"] = min(
                            self.node.cal[side]["open_m"] - 0.025, raw_gap_m + 0.003
                        )
                    o_cm = self.node.cal[side]["open_m"] * 100.0
                    c_cm = self.node.cal[side]["closed_m"] * 100.0
                    msgs.append(f"{side}: open={o_cm:.1f}cm closed={c_cm:.1f}cm")
            print(f"[Calib] Pince ({mode}) -> " + " | ".join(msgs), flush=True)
            return mode

        return None

    def reset_calibration(self) -> None:
        """Réinitialise le neutre et les seuils de pince aux valeurs par défaut (touche R)."""
        self._calib_job = None
        with self.node.lock:
            self.node.signs = list(WRIST_SIGNS)
            self.node.invert = False
            for side in ("left", "right"):
                self.node.cal[side] = {
                    "open_m": DEFAULT_GAP_OPEN_M,
                    "closed_m": DEFAULT_GAP_CLOSED_M,
                }
                self.node.R_neutral[side] = None
                self.node.pos_neutral[side] = None
                self.node._awaiting_neutral[side] = True
                self.node.raw_target_rpy[side] = [0.0, 0.0, 0.0]
        print("[Calib] Reinitialisation complete (neutre + seuils pince + axes)", flush=True)

    def step_wrists(self, dt: float) -> dict[str, list[float]]:
        """Intègre le filtre 2e ordre amorti sur dt pour obtenir des consignes C1 sans à-coup."""
        dt_safe = float(np.clip(dt, 0.001, 0.05))
        w2 = WRIST_OMEGA * WRIST_OMEGA
        two_zw = 2.0 * WRIST_ZETA * WRIST_OMEGA

        out = {}
        with self.node.lock:
            targets = {
                side: np.array(
                    self.node.raw_target_rpy[side] if self.wrist_enabled else [0.0, 0.0, 0.0],
                    dtype=np.float64,
                )
                for side in ("left", "right")
            }

        for side in ("left", "right"):
            q = self._q[side]
            qd = self._qd[side]
            q_des = targets[side]
            qdd = w2 * (q_des - q) - two_zw * qd
            qd_new = qd + qdd * dt_safe
            q_new = q + qd_new * dt_safe
            self._qd[side] = qd_new
            self._q[side] = q_new
            out[side] = q_new.tolist()
        return out

    def toggle_axis_sign(self, axis_idx: int) -> float:
        with self.node.lock:
            self.node.signs[axis_idx] *= -1.0
            return self.node.signs[axis_idx]

    def toggle_wrists(self) -> bool:
        self.wrist_enabled = not self.wrist_enabled
        return self.wrist_enabled

    def get_closure(self, side: str) -> float:
        with self.node.lock:
            return float(self.node.closure[side])

    def toggle_invert(self) -> bool:
        with self.node.lock:
            self.node.invert = not self.node.invert
            return self.node.invert

    def close(self) -> None:
        self._stop_event.set()
        try:
            self._thread.join(timeout=0.5)
        except Exception:
            pass
        try:
            self.executor.remove_node(self.node)
            self.executor.shutdown()
        except Exception:
            pass
        try:
            self.node.destroy_node()
        except Exception:
            pass