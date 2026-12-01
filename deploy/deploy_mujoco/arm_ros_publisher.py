#!/usr/bin/env python3
"""
arm_ros_publisher.py — Suivi direct des bras (pitch épaule + flexion coude)
par reconstitution géométrique 2D à partir des mensurations réelles en cm.
"""

import glob
import math
import os
import sys
import time
import urllib.request

for _ros_path in (
    "/opt/ros/humble/local/lib/python3.10/dist-packages",
    "/opt/ros/humble/lib/python3.10/site-packages",
):
    if os.path.isdir(_ros_path) and _ros_path not in sys.path:
        sys.path.append(_ros_path)

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray


# Mensurations utilisateur (en cm)
LARGEUR_EPAULES_CM = 41.0
LONGUEUR_BRAS_CM = 28.0
LONGUEUR_AVANT_BRAS_CM = 25.0

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)

UPPER_BODY_EDGES = (
    (11, 12), (11, 23), (12, 24), (23, 24),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
)


def _resolve_pose_model() -> str:
    env_model = os.environ.get("POSE_MODEL_PATH", "").strip()
    if env_model and os.path.exists(env_model):
        return env_model

    search_dirs = [
        SCRIPT_DIR,
        os.path.join(SCRIPT_DIR, "models"),
        os.path.expanduser("~/rpl_deploy/unitree_rl_gym/deploy/deploy_mujoco"),
    ]
    for folder in search_dirs:
        matches = sorted(glob.glob(os.path.join(folder, "pose_landmarker*.task")))
        if matches:
            return matches[0]

    target_path = os.path.join(SCRIPT_DIR, "pose_landmarker_lite.task")
    print(f"[ARM-PUB] Téléchargement de pose_landmarker_lite.task -> {target_path}...", flush=True)
    urllib.request.urlretrieve(MODEL_URL, target_path)
    return target_path


def _draw_upper_skeleton(frame: np.ndarray, norm_lm) -> None:
    h, w = frame.shape[:2]
    pts: dict[int, tuple[int, int]] = {}
    for idx in (11, 12, 13, 14, 15, 16, 23, 24):
        lm = norm_lm[idx]
        if getattr(lm, "visibility", 1.0) > 0.35 and 0.0 <= lm.y <= 1.0:
            pts[idx] = (int(lm.x * w), int(lm.y * h))

    for a, b in UPPER_BODY_EDGES:
        if a in pts and b in pts:
            cv2.line(frame, pts[a], pts[b], (0, 230, 0), 2)

    for idx, pt in pts.items():
        color = (0, 255, 0) if idx in (11, 13, 15, 23) else (0, 165, 255)
        cv2.circle(frame, pt, 5, color, -1)


class ArmPosePublisher(Node):
    def __init__(self):
        super().__init__("arm_pose_publisher")
        self.pub_left = self.create_publisher(Float64MultiArray, "/arm_pose/left/joints", 10)
        self.pub_right = self.create_publisher(Float64MultiArray, "/arm_pose/right/joints", 10)

    def _compute_torso_down_2d(self, norm_lm, img_w: int, img_h: int) -> np.ndarray:
        """Axe vertical du buste dans le plan image (invariant à l'inclinaison du dos)."""
        hips_in_frame = (
            min(getattr(norm_lm[23], "visibility", 1.0), getattr(norm_lm[24], "visibility", 1.0)) > 0.5
            and 0.02 < norm_lm[23].y < 0.96
            and 0.02 < norm_lm[24].y < 0.96
        )
        if hips_in_frame:
            sx = 0.5 * (norm_lm[11].x + norm_lm[12].x) * img_w
            sy = 0.5 * (norm_lm[11].y + norm_lm[12].y) * img_h
            hx = 0.5 * (norm_lm[23].x + norm_lm[24].x) * img_w
            hy = 0.5 * (norm_lm[23].y + norm_lm[24].y) * img_h
            v = np.array([hx - sx, hy - sy], dtype=np.float64)
            n = float(np.linalg.norm(v))
            if n > 10.0:
                return v / n
        return np.array([0.0, 1.0], dtype=np.float64)

    def _compute_g1_arm_angles(
        self,
        norm_lm,
        side: str,
        img_w: int,
        img_h: int,
        cm_per_px: float,
        u_down_2d: np.ndarray,
    ) -> tuple[float, float] | None:
        if side == "left":
            idx_s, idx_e, idx_w = 11, 13, 15
        else:
            idx_s, idx_e, idx_w = 12, 14, 16

        min_vis = min(
            getattr(norm_lm[idx_s], "visibility", 1.0),
            getattr(norm_lm[idx_e], "visibility", 1.0),
            getattr(norm_lm[idx_w], "visibility", 1.0),
        )
        if min_vis < 0.35:
            return None

        s, e, w = norm_lm[idx_s], norm_lm[idx_e], norm_lm[idx_w]

        # 1. Bras (épaule -> coude) : composante le long du buste + avancée sagittale par Pythagore
        v_u_cm = np.array(
            [(e.x - s.x) * img_w * cm_per_px, (e.y - s.y) * img_h * cm_per_px],
            dtype=np.float64,
        )
        dy_u = float(np.clip(np.dot(v_u_cm, u_down_2d), -LONGUEUR_BRAS_CM, LONGUEUR_BRAS_CM))
        fwd_u = math.sqrt(max(0.0, LONGUEUR_BRAS_CM ** 2 - dy_u ** 2))
        theta_upper = math.atan2(fwd_u, dy_u)  # 0 = bras le long du corps, +pi/2 = horizontal devant

        # 2. Avant-bras (coude -> poignet)
        v_f_cm = np.array(
            [(w.x - e.x) * img_w * cm_per_px, (w.y - e.y) * img_h * cm_per_px],
            dtype=np.float64,
        )
        dy_f = float(np.clip(np.dot(v_f_cm, u_down_2d), -LONGUEUR_AVANT_BRAS_CM, LONGUEUR_AVANT_BRAS_CM))
        fwd_f = math.sqrt(max(0.0, LONGUEUR_AVANT_BRAS_CM ** 2 - dy_f ** 2))
        theta_fore = math.atan2(fwd_f, dy_f)

        # 3. Flexion du coude (0 = bras tendu, +pi/2 = coude plié à 90°)
        phi_elbow = float(np.clip(theta_fore - theta_upper, 0.0, 0.90 * math.pi))

        # Convention articulaire Unitree G1 :
        # - shoulder_pitch : 0 = bras en bas, -pi/2 = bras horizontal devant
        # - elbow_joint    : 0 = coude plié à 90°, +pi/2 = bras tendu
        shoulder_pitch = -theta_upper
        elbow_joint = (0.5 * math.pi) - phi_elbow

        return shoulder_pitch, elbow_joint

    def process_landmarks(
        self, norm_lm, world_lm, img_w: int, img_h: int
    ) -> dict[str, tuple[float, float]]:
        s_left, s_right = norm_lm[11], norm_lm[12]
        if min(getattr(s_left, "visibility", 1.0), getattr(s_right, "visibility", 1.0)) < 0.4:
            return {}

        d_shoulders_px = math.hypot(
            (s_right.x - s_left.x) * img_w,
            (s_right.y - s_left.y) * img_h,
        )
        if d_shoulders_px < 20.0:
            return {}

        # Compensation du léger angle de rotation du buste face à la caméra
        cos_yaw = 1.0
        if world_lm is not None:
            dx_w = world_lm[12].x - world_lm[11].x
            dz_w = world_lm[12].z - world_lm[11].z
            cos_yaw = float(np.clip(abs(dx_w) / max(math.hypot(dx_w, dz_w), 1e-4), 0.70, 1.0))

        cm_per_px = (LARGEUR_EPAULES_CM * cos_yaw) / d_shoulders_px
        u_down_2d = self._compute_torso_down_2d(norm_lm, img_w, img_h)

        results_deg: dict[str, tuple[float, float]] = {}
        for side, pub in (("left", self.pub_left), ("right", self.pub_right)):
            angles = self._compute_g1_arm_angles(norm_lm, side, img_w, img_h, cm_per_px, u_down_2d)
            if angles is None:
                continue

            sh_pitch, el_angle = angles
            results_deg[side] = (math.degrees(sh_pitch), math.degrees(el_angle))

            msg = Float64MultiArray()
            msg.data = [float(sh_pitch), 0.0, 0.0, float(el_angle)]
            pub.publish(msg)

        return results_deg


def main() -> None:
    rclpy.init()
    node = ArmPosePublisher()

    model_path = _resolve_pose_model()
    base_options = mp_python.BaseOptions(model_asset_path=model_path)
    options = mp_vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.6,
        min_pose_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    landmarker = mp_vision.PoseLandmarker.create_from_options(options)

    cam_idx = int(os.environ.get("ARM_CAM_INDEX", "0"))
    cap = cv2.VideoCapture(cam_idx)
    if not cap.isOpened():
        print(f"[ARM-PUB] ERREUR : impossible d'ouvrir la caméra {cam_idx}", flush=True)
        sys.exit(1)

    print(
        f"[ARM-PUB] Suivi géométrique actif (épaules={LARGEUR_EPAULES_CM}cm, "
        f"bras={LONGUEUR_BRAS_CM}cm, avant-bras={LONGUEUR_AVANT_BRAS_CM}cm).",
        flush=True,
    )

    last_ts_ms = 0
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.0)
            ok, frame = cap.read()
            if not ok:
                continue

            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = max(int(time.monotonic() * 1000), last_ts_ms + 1)
            last_ts_ms = ts_ms

            res = landmarker.detect_for_video(mp_image, ts_ms)

            angles_deg = {}
            if res.pose_landmarks:
                _draw_upper_skeleton(frame, res.pose_landmarks[0])
                world_lm = res.pose_world_landmarks[0] if res.pose_world_landmarks else None
                angles_deg = node.process_landmarks(res.pose_landmarks[0], world_lm, w, h)

            if "left" in angles_deg and "right" in angles_deg:
                lp, le = angles_deg["left"]
                rp, re = angles_deg["right"]
                info = f"G: pitch={lp:.0f} coude={le:.0f} | D: pitch={rp:.0f} coude={re:.0f}"
                cv2.putText(frame, info, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

            cv2.imshow("Arm Pose (41/28/25 cm)", frame)
            if (cv2.waitKey(1) & 0xFF) == 27:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()