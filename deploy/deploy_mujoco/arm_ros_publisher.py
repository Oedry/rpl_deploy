#!/usr/bin/env python3
"""
arm_ros_publisher.py — Nœud ROS 2 publiant les angles des épaules et coudes (8 DDL)
extraits via MediaPipe Pose sur la webcam, avec calibration de gradient vertical (A / Q).

Topics publiés :
  - /arm_pose/left/joints   (std_msgs/Float64MultiArray : [pitch, roll, yaw, elbow] en rad)
  - /arm_pose/right/joints  (std_msgs/Float64MultiArray : [pitch, roll, yaw, elbow] en rad)
  - /arm_pose/joint_states  (sensor_msgs/JointState)

Topic souscrit :
  - /arm_pose/calibrate     (std_msgs/String : "high" ou "low")
"""

import argparse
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

import cv2
import mediapipe as mp
import numpy as np
import rclpy
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_CANDIDATES = [
    os.path.join(SCRIPT_DIR, "pose_landmarker_full.task"),
    os.path.join(SCRIPT_DIR, "pose_landmark_full.task"),
    os.path.join(SCRIPT_DIR, "dev", "pose_landmarker_full.task"),
    os.path.join(SCRIPT_DIR, "dev", "pose_landmark_full.task"),
]

IDX = {
    "L_SH": 11, "R_SH": 12,
    "L_EL": 13, "R_EL": 14,
    "L_WR": 15, "R_WR": 16,
    "L_HIP": 23, "R_HIP": 24,
}

BONES = [
    ("L_SH", "R_SH"),
    ("L_SH", "L_HIP"),
    ("R_SH", "R_HIP"),
    ("L_HIP", "R_HIP"),
    ("L_SH", "L_EL"),
    ("L_EL", "L_WR"),
    ("R_SH", "R_EL"),
    ("R_EL", "R_WR"),
]

ARM_JOINT_NAMES = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
]

# Butées sécurisées (rad) : empêche les bras de croiser devant le torse
# - left_shoulder_roll  >= 0.0 (abduction vers la gauche uniquement)
# - right_shoulder_roll <= 0.0 (abduction vers la droite uniquement)
JOINT_LIMITS = {
    "left": [
        (-2.80, 1.20),    # shoulder_pitch
        (0.00, 1.90),     # shoulder_roll (bloque le croisement vers la droite)
        (-0.22, 1.40),    # shoulder_yaw  (limite la rotation interne)
        (0.00, 2.20),     # elbow
    ],
    "right": [
        (-2.80, 1.20),    # shoulder_pitch
        (-1.90, 0.00),    # shoulder_roll (bloque le croisement vers la gauche)
        (-1.40, 0.22),    # shoulder_yaw  (limite la rotation interne)
        (0.00, 2.20),     # elbow
    ],
}

# Plage d'élévation normalisée par le gradient calibré (par rapport à l'horizontale)
# 0° = bras horizontal devant le robot (sh_pitch = -90° = -pi/2)
# 45° = bras levé à 45° au-dessus de l'horizontale (sh_pitch = -135° = -3*pi/4)
MIN_ELEVATION_DEG = 0.0
MAX_ELEVATION_DEG = 45.0
CALIBRATION_DELAY_SEC = 3.0
MIN_HEIGHT_SPAN = 0.05

# Valeurs par défaut de hauteur normalisée (avant calibration Q / A)
DEFAULT_HEIGHT_CAL = {
    "left":  {"low": -0.35, "high": 0.15},
    "right": {"low": -0.35, "high": 0.15},
}

# Posture neutre initiale : bras horizontaux (0° d'élévation = -pi/2)
NEUTRAL_ARM_POSE = {
    "left":  [-0.5 * math.pi, 0.05, 0.0, 0.20],
    "right": [-0.5 * math.pi, -0.05, 0.0, 0.20],
}

MIN_LANDMARK_VISIBILITY = 0.45
PRE_SMOOTH_ALPHA = 0.45

# Zone morte coude (bras tendu = 0.0 rad) et zone morte latérale (bras parallèles devant)
ELBOW_DEADZONE_RAD = math.radians(22.0)
ELBOW_MAX_RAW_RAD = math.radians(145.0)
ROLL_DEADBAND_RAD = math.radians(5.0)


def find_model_path() -> str:
    for path in MODEL_CANDIDATES:
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(
        "Modèle MediaPipe introuvable. Place 'pose_landmarker_full.task' "
        f"(ou 'pose_landmark_full.task') dans : {SCRIPT_DIR}"
    )


def open_webcam(preferred_idx: int | None = None) -> tuple[cv2.VideoCapture, int]:
    indices = [preferred_idx] if preferred_idx is not None else list(range(10))
    for idx in indices:
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                return cap, idx
        cap.release()
    raise RuntimeError(
        "Aucune webcam disponible (/dev/video0..9). Vérifie qu'aucun onglet navigateur ne l'utilise."
    )


def _norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else np.zeros_like(v)


def _remap_elbow_angle(raw_elbow: float) -> float:
    """Force 0.0 rad quand le bras est tendu (< 22°) et remappe linéairement au-delà."""
    if raw_elbow <= ELBOW_DEADZONE_RAD:
        return 0.0
    scale = ELBOW_MAX_RAW_RAD / max(ELBOW_MAX_RAW_RAD - ELBOW_DEADZONE_RAD, 1e-3)
    return (raw_elbow - ELBOW_DEADZONE_RAD) * scale


def extract_arm_features(lms_2d, world_lms) -> dict[str, dict | None]:
    """
    Extrait les angles bruts [pitch, roll, yaw, elbow] ainsi que la hauteur normalisée
    du poignet par rapport à l'épaule (`height_norm` dans [-1, +1]) dans le repère du buste.
    """
    pts = {
        name: np.array([world_lms[i].x, world_lms[i].y, world_lms[i].z], dtype=np.float64)
        for name, i in IDX.items()
    }
    vis = {
        name: float(getattr(lms_2d[i], "visibility", 1.0))
        for name, i in IDX.items()
    }

    if min(vis["L_SH"], vis["R_SH"]) < MIN_LANDMARK_VISIBILITY:
        return {"left": None, "right": None}

    hips_in_frame = (
        min(vis["L_HIP"], vis["R_HIP"]) > 0.70
        and max(lms_2d[IDX["L_HIP"]].y, lms_2d[IDX["R_HIP"]].y) < 0.94
    )
    if hips_in_frame:
        mid_sh = 0.5 * (pts["L_SH"] + pts["R_SH"])
        mid_hip = 0.5 * (pts["L_HIP"] + pts["R_HIP"])
        z_body = _norm(mid_sh - mid_hip)
    else:
        z_body = np.array([0.0, -1.0, 0.0], dtype=np.float64)

    y_raw = pts["L_SH"] - pts["R_SH"]
    y_body = _norm(y_raw - np.dot(y_raw, z_body) * z_body)
    x_body = np.cross(y_body, z_body)

    if np.linalg.norm(x_body) < 1e-5:
        return {"left": None, "right": None}

    R_body = np.vstack([x_body, y_body, z_body])
    out: dict[str, dict | None] = {"left": None, "right": None}

    for side, sh_k, el_k, wr_k in (
        ("left", "L_SH", "L_EL", "L_WR"),
        ("right", "R_SH", "R_EL", "R_WR"),
    ):
        if min(vis[sh_k], vis[el_k], vis[wr_k]) < MIN_LANDMARK_VISIBILITY:
            continue

        vec_upper = pts[el_k] - pts[sh_k]
        vec_fore = pts[wr_k] - pts[el_k]
        arm_len = max(float(np.linalg.norm(vec_upper) + np.linalg.norm(vec_fore)), 0.15)

        # Hauteur normalisée du poignet par rapport à l'épaule (dans [-1, 1])
        wrist_rel_body = R_body @ (pts[wr_k] - pts[sh_k])
        height_norm = float(np.clip(wrist_rel_body[2] / arm_len, -1.0, 1.0))

        u = R_body @ _norm(vec_upper)
        f = R_body @ _norm(vec_fore)

        # 1. Flexion du coude (0.0 rad = parfaitement droit)
        raw_elbow = math.acos(float(np.clip(np.dot(u, f), -1.0, 1.0)))
        elbow = _remap_elbow_angle(raw_elbow)

        # 2. Pitch & Roll de l'épaule avec zone morte anti-convergence
        sh_pitch = math.atan2(-float(u[0]), -float(u[2]))
        if sh_pitch > 1.5:
            sh_pitch -= 2.0 * math.pi

        raw_roll = math.asin(float(np.clip(u[1], -1.0, 1.0)))
        if abs(raw_roll) < ROLL_DEADBAND_RAD:
            sh_roll = 0.0
        else:
            sh_roll = math.copysign(abs(raw_roll) - ROLL_DEADBAND_RAD, raw_roll)

        # 3. Yaw de l'épaule (uniquement si coude plié > 28°)
        cp, sp = math.cos(sh_pitch), math.sin(sh_pitch)
        cr, sr = math.cos(sh_roll), math.sin(sh_roll)
        R_sh = np.array(
            [
                [cp, sp * sr, sp * cr],
                [0.0, cr, -sr],
                [-sp, cp * sr, cp * cr],
            ],
            dtype=np.float64,
        )
        f_sh = R_sh.T @ f
        bend_weight = float(np.clip((elbow - 0.48) / 0.45, 0.0, 1.0))
        sh_yaw = bend_weight * math.atan2(float(f_sh[1]), float(f_sh[0]))

        out[side] = {
            "raw_angles": [sh_pitch, sh_roll, sh_yaw, elbow],
            "height_norm": height_norm,
        }

    return out


class ArmRosPublisher(Node):
    def __init__(self):
        super().__init__("webcam_arm_pose_publisher")
        self.pub_left = self.create_publisher(Float64MultiArray, "/arm_pose/left/joints", 10)
        self.pub_right = self.create_publisher(Float64MultiArray, "/arm_pose/right/joints", 10)
        self.pub_joint_states = self.create_publisher(JointState, "/arm_pose/joint_states", 10)
        self.create_subscription(String, "/arm_pose/calibrate", self._on_cal_msg, 10)

        self.gradient_enabled = True
        self.cal = {
            side: dict(DEFAULT_HEIGHT_CAL[side]) for side in ("left", "right")
        }
        self.raw_heights = {
            "left": DEFAULT_HEIGHT_CAL["left"]["low"],
            "right": DEFAULT_HEIGHT_CAL["right"]["low"],
        }
        self.norm_alpha = {"left": 0.0, "right": 0.0}
        self.pending_cal = None

        self.smoothed = {
            "left": list(NEUTRAL_ARM_POSE["left"]),
            "right": list(NEUTRAL_ARM_POSE["right"]),
        }
        self.tracked = {"left": False, "right": False}
        self.last_seen = {"left": 0.0, "right": 0.0}

    def _on_cal_msg(self, msg: String) -> None:
        cmd = msg.data.strip().lower()
        if cmd in ("high", "low"):
            self.schedule_calibration(cmd)

    def schedule_calibration(self, mode: str) -> None:
        labels = {
            "high": f"POSITION HAUTE (+{int(MAX_ELEVATION_DEG)} deg)",
            "low":  f"POSITION BASSE ({int(MIN_ELEVATION_DEG)} deg horizontal)",
        }
        now = time.monotonic()
        self.pending_cal = {
            "mode": mode,
            "label": labels[mode],
            "trigger_time": now + CALIBRATION_DELAY_SEC,
            "last_sec": int(math.ceil(CALIBRATION_DELAY_SEC)) + 1,
        }
        print(f"\n[ARM-CAL {labels[mode]}] Place tes bras en position...", flush=True)

    def process_pending_calibration(self) -> str | None:
        if self.pending_cal is None:
            return None

        now = time.monotonic()
        remaining = self.pending_cal["trigger_time"] - now
        if remaining > 0.0:
            sec_left = int(math.ceil(remaining))
            if sec_left < self.pending_cal["last_sec"]:
                self.pending_cal["last_sec"] = sec_left
                print(f"[ARM-CAL {self.pending_cal['label']}] Capture dans {sec_left}s...", flush=True)
            return f"{self.pending_cal['label']} ({sec_left}s)"

        mode = self.pending_cal["mode"]
        label = self.pending_cal["label"]
        self.pending_cal = None

        updated = []
        for side in ("left", "right"):
            if self.last_seen[side] > 0.0 and (now - self.last_seen[side]) < 1.0:
                h_val = self.raw_heights[side]
                if mode == "low":
                    self.cal[side]["low"] = h_val
                    if self.cal[side]["high"] <= h_val + MIN_HEIGHT_SPAN:
                        self.cal[side]["high"] = h_val + 0.25
                elif mode == "high":
                    self.cal[side]["high"] = max(self.cal[side]["low"] + MIN_HEIGHT_SPAN, h_val)
                updated.append(f"{side}:{h_val:+.2f}")

        if updated:
            print(f"[ARM-CAL {label}] OK ! Valeurs enregistrées : {updated}", flush=True)
        else:
            print(f"[ARM-CAL {label}] Échec : aucun bras détecté devant la webcam.", flush=True)
        return None

    def reset_smoothing(self) -> None:
        self.smoothed = {
            "left": list(NEUTRAL_ARM_POSE["left"]),
            "right": list(NEUTRAL_ARM_POSE["right"]),
        }

    def _compute_gradient_pitch(self, side: str, h_val: float) -> tuple[float, float]:
        low_v = self.cal[side]["low"]
        high_v = self.cal[side]["high"]
        span = max(high_v - low_v, MIN_HEIGHT_SPAN)
        alpha = float(np.clip((h_val - low_v) / span, 0.0, 1.0))
        elev_deg = MIN_ELEVATION_DEG + alpha * (MAX_ELEVATION_DEG - MIN_ELEVATION_DEG)
        # Sur Unitree G1 : -pi/2 = horizontal (0°), -3*pi/4 = +45° au-dessus de l'horizontale
        sh_pitch = -0.5 * math.pi - math.radians(elev_deg)
        return sh_pitch, alpha

    def update_and_publish(self, features: dict[str, dict | None]) -> None:
        now = time.monotonic()
        for side in ("left", "right"):
            feat = features[side]
            if feat is not None:
                self.tracked[side] = True
                self.last_seen[side] = now
                self.raw_heights[side] = feat["height_norm"]

                angles = list(feat["raw_angles"])
                grad_pitch, alpha = self._compute_gradient_pitch(side, feat["height_norm"])
                self.norm_alpha[side] = alpha

                if self.gradient_enabled:
                    angles[0] = grad_pitch

                limits = JOINT_LIMITS[side]
                clamped = [
                    float(np.clip(angles[i], limits[i][0], limits[i][1]))
                    for i in range(4)
                ]
                for i in range(4):
                    self.smoothed[side][i] += PRE_SMOOTH_ALPHA * (clamped[i] - self.smoothed[side][i])
            else:
                self.tracked[side] = False

        self.pub_left.publish(Float64MultiArray(data=list(self.smoothed["left"])))
        self.pub_right.publish(Float64MultiArray(data=list(self.smoothed["right"])))

        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = list(ARM_JOINT_NAMES)
        js.position = list(self.smoothed["left"]) + list(self.smoothed["right"])
        self.pub_joint_states.publish(js)


def main() -> None:
    parser = argparse.ArgumentParser(description="Publisher ROS 2 des bras via MediaPipe Pose.")
    parser.add_argument("--camera", type=int, default=None, help="Index webcam (/dev/videoX)")
    parser.add_argument("--no-gui", action="store_true", help="Désactive l'aperçu vidéo OpenCV")
    args = parser.parse_args()

    model_path = find_model_path()
    cap, cam_idx = open_webcam(args.camera)

    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    detector = vision.PoseLandmarker.create_from_options(options)

    rclpy.init()
    node = ArmRosPublisher()

    print(f"[ARM-PUB] Modèle chargé : {os.path.basename(model_path)}", flush=True)
    print(f"[ARM-PUB] Webcam ouverte sur /dev/video{cam_idx}", flush=True)
    print("[ARM-PUB] Touches : [Q] cal. basse (0 deg) | [A] cal. haute (+45 deg) | [G] gradient | [R] reset | [Echap] quitter", flush=True)

    t0 = time.monotonic()
    prev_t = t0

    try:
        while rclpy.ok():
            ok, frame = cap.read()
            if not ok:
                continue

            now = time.monotonic()
            fps = 1.0 / max(now - prev_t, 1e-4)
            prev_t = now
            timestamp_ms = int((now - t0) * 1000.0)

            cal_status = node.process_pending_calibration()

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect_for_video(mp_image, timestamp_ms)

            if result.pose_landmarks and result.pose_world_landmarks:
                lms_2d = result.pose_landmarks[0]
                lms_3d = result.pose_world_landmarks[0]
                features = extract_arm_features(lms_2d, lms_3d)
                node.update_and_publish(features)
            else:
                lms_2d = None
                node.update_and_publish({"left": None, "right": None})

            rclpy.spin_once(node, timeout_sec=0.0)

            if not args.no_gui:
                disp = cv2.flip(frame, 1)
                h, w, _ = disp.shape

                if lms_2d is not None:
                    for a_name, b_name in BONES:
                        ia, ib = IDX[a_name], IDX[b_name]
                        pa = (w - int(lms_2d[ia].x * w), int(lms_2d[ia].y * h))
                        pb = (w - int(lms_2d[ib].x * w), int(lms_2d[ib].y * h))
                        cv2.line(disp, pa, pb, (0, 220, 120), 2)

                    for name, idx in IDX.items():
                        px = w - int(lms_2d[idx].x * w)
                        py = int(lms_2d[idx].y * h)
                        v = getattr(lms_2d[idx], "visibility", 1.0)
                        color = (0, 255, 0) if name.startswith("L_") else (0, 165, 255)
                        if v < MIN_LANDMARK_VISIBILITY:
                            color = (0, 0, 255)
                        cv2.circle(disp, (px, py), 6, color, -1)

                l_a = node.smoothed["left"]
                r_a = node.smoothed["right"]
                l_tag = "OK" if node.tracked["left"] else "FIGE"
                r_tag = "OK" if node.tracked["right"] else "FIGE"
                l_elev = -90.0 - math.degrees(l_a[0])
                r_elev = -90.0 - math.degrees(r_a[0])
                mode_tag = "GRAD[0..45]" if node.gradient_enabled else "DIRECT"

                cv2.putText(
                    disp,
                    f"G[{l_tag}] Elev:{l_elev:+4.1f}deg ({int(node.norm_alpha['left']*100)}%) R:{math.degrees(l_a[1]):+4.1f} Coude:{math.degrees(l_a[3]):4.1f}",
                    (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 0), 2,
                )
                cv2.putText(
                    disp,
                    f"D[{r_tag}] Elev:{r_elev:+4.1f}deg ({int(node.norm_alpha['right']*100)}%) R:{math.degrees(r_a[1]):+4.1f} Coude:{math.degrees(r_a[3]):4.1f}",
                    (10, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 165, 255), 2,
                )
                cv2.putText(
                    disp,
                    f"{mode_tag} | FPS:{fps:.1f} | [Q]bas [A]haut [G]mode [Echap]quit",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2,
                )

                if cal_status:
                    cv2.putText(
                        disp,
                        f"CALIBRATION : {cal_status}",
                        (10, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2,
                    )

                cv2.imshow("arm_ros_publisher (Webcam -> ROS 2)", disp)

                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("x"), ord("X")):
                    break
                elif key in (ord("a"), ord("A")):
                    node.schedule_calibration("high")
                elif key in (ord("q"), ord("Q")):
                    node.schedule_calibration("low")
                elif key in (ord("g"), ord("G")):
                    node.gradient_enabled = not node.gradient_enabled
                    print(f"\n[ARM-PUB] Mode gradient : {'ACTIF (0..45 deg)' if node.gradient_enabled else 'COUPÉ (direct)'}", flush=True)
                elif key in (ord("r"), ord("R")):
                    node.reset_smoothing()
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        detector.close()
        if not args.no_gui:
            cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()