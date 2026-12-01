#!/usr/bin/env python3
"""
arm_ros_publisher.py — Téléopération 3D des bras (position cible du poignet dans le repère torse)
via MediaPipe PoseLandmarker + filtre One-Euro + amplification d'espace de travail (compatible Leap Motion).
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


# Mensurations opérateur (en cm)
LARGEUR_EPAULES_CM = 41.0
LONGUEUR_BRAS_CM = 28.0
LONGUEUR_AVANT_BRAS_CM = 25.0
LONGUEUR_TOTALE_BRAS_CM = LONGUEUR_BRAS_CM + LONGUEUR_AVANT_BRAS_CM

# Gains d'espace de travail (permettent d'atteindre loin/haut en restant au-dessus du Leap Motion)
WORKSPACE_GAIN_X = 1.65    # Profondeur vers l'avant (+X G1)
WORKSPACE_GAIN_Y = 1.15    # Écartement latéral (+Y G1)
WORKSPACE_GAIN_Z = 1.25    # Hauteur (+Z G1)
WORKSPACE_OFFSET_X = -0.10 # Compense le biais avant naturel de MediaPipe quand les bras sont relâchés

# Paramètres du filtre One-Euro (stabilité à l'arrêt + réactivité en mouvement)
FILTER_MIN_CUTOFF = 1.2
FILTER_BETA = 2.5
FILTER_D_CUTOFF = 1.0

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/1/pose_landmarker_full.task"
)

UPPER_BODY_EDGES = (
    (11, 12), (11, 23), (12, 24), (23, 24),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
)


class OneEuroFilter3D:
    """Filtre passe-bas adaptatif One-Euro pour vecteur 3D."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 2.5, d_cutoff: float = 1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_prev: np.ndarray | None = None
        self.dx_prev: np.ndarray | None = None
        self.t_prev: float | None = None

    @staticmethod
    def _alpha(dt: float, cutoff: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def reset(self) -> None:
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    def filter(self, x: np.ndarray, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self.x_prev is None or self.t_prev is None:
            self.x_prev = x.copy()
            self.dx_prev = np.zeros_like(x)
            self.t_prev = t
            return x.copy()

        dt = max(t - self.t_prev, 1e-3)
        self.t_prev = t

        a_d = self._alpha(dt, self.d_cutoff)
        dx = (x - self.x_prev) / dt
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev

        speed = float(np.linalg.norm(dx_hat))
        cutoff = self.min_cutoff + self.beta * speed
        a = self._alpha(dt, cutoff)

        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev = x_hat.copy()
        self.dx_prev = dx_hat.copy()
        return x_hat


def _open_camera(preferred_idx: int) -> tuple[cv2.VideoCapture, int]:
    candidates = [preferred_idx] + [i for i in range(10) if i != preferred_idx]
    for idx in candidates:
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                return cap, idx
        cap.release()
    raise RuntimeError(f"Aucune webcam fonctionnelle détectée (index testés : {candidates})")


def _resolve_pose_model() -> str:
    env_model = os.environ.get("POSE_MODEL_PATH", "").strip()
    if env_model and os.path.exists(env_model):
        return env_model

    search_dirs = [
        SCRIPT_DIR,
        os.path.join(SCRIPT_DIR, "models"),
        os.path.expanduser("~/unitree/unitree_rl_gym/deploy/deploy_mujoco"),
    ]
    for pattern in ("pose_landmarker_full*.task", "pose_landmarker_heavy*.task", "pose_landmarker*.task"):
        for folder in search_dirs:
            matches = sorted(glob.glob(os.path.join(folder, pattern)))
            if matches:
                return matches[0]

    target_path = os.path.join(SCRIPT_DIR, "pose_landmarker_full.task")
    print(f"[ARM-PUB] Téléchargement de pose_landmarker_full.task -> {target_path}...", flush=True)
    urllib.request.urlretrieve(MODEL_URL, target_path)
    return target_path


def _draw_upper_skeleton(frame: np.ndarray, norm_lm) -> None:
    h, w = frame.shape[:2]
    pts: dict[int, tuple[int, int]] = {}
    for idx in (11, 12, 13, 14, 15, 16, 23, 24):
        lm = norm_lm[idx]
        if getattr(lm, "visibility", 1.0) > 0.30 and -0.05 <= lm.x <= 1.05 and -0.05 <= lm.y <= 1.15:
            pts[idx] = (int(np.clip(lm.x, 0.0, 1.0) * w), int(np.clip(lm.y, 0.0, 1.0) * h))

    for a, b in UPPER_BODY_EDGES:
        if a in pts and b in pts:
            cv2.line(frame, pts[a], pts[b], (0, 230, 0), 2)

    # Vecteur direct épaule -> poignet
    for s_idx, w_idx, col in ((11, 15, (255, 220, 0)), (12, 16, (0, 200, 255))):
        if s_idx in pts and w_idx in pts:
            cv2.line(frame, pts[s_idx], pts[w_idx], col, 1, cv2.LINE_AA)

    for idx, pt in pts.items():
        color = (0, 255, 0) if idx in (11, 13, 15, 23) else (0, 165, 255)
        cv2.circle(frame, pt, 5, color, -1)


class ArmPosePublisher(Node):
    def __init__(self):
        super().__init__("arm_pose_publisher")
        self.pub_left = self.create_publisher(Float64MultiArray, "/arm_pose/left/target_xyz", 10)
        self.pub_right = self.create_publisher(Float64MultiArray, "/arm_pose/right/target_xyz", 10)

        self.filters = {
            "left": OneEuroFilter3D(FILTER_MIN_CUTOFF, FILTER_BETA, FILTER_D_CUTOFF),
            "right": OneEuroFilter3D(FILTER_MIN_CUTOFF, FILTER_BETA, FILTER_D_CUTOFF),
        }

    def reset_filters(self) -> None:
        for f in self.filters.values():
            f.reset()

    def _compute_torso_basis_2d(
        self, norm_lm, img_w: int, img_h: int
    ) -> tuple[np.ndarray, np.ndarray, float] | None:
        s_left, s_right = norm_lm[11], norm_lm[12]
        if min(getattr(s_left, "visibility", 1.0), getattr(s_right, "visibility", 1.0)) < 0.45:
            return None

        v_lr = np.array(
            [(s_left.x - s_right.x) * img_w, (s_left.y - s_right.y) * img_h],
            dtype=np.float64,
        )
        d_shoulders_px = float(np.linalg.norm(v_lr))
        if d_shoulders_px < 25.0:
            return None

        u_left_2d = v_lr / d_shoulders_px

        u_up_2d = np.array([u_left_2d[1], -u_left_2d[0]], dtype=np.float64)
        if u_up_2d[1] > 0.0:
            u_up_2d = -u_up_2d

        hips_in_frame = (
            min(getattr(norm_lm[23], "visibility", 1.0), getattr(norm_lm[24], "visibility", 1.0)) > 0.55
            and 0.02 < norm_lm[23].y < 0.96
            and 0.02 < norm_lm[24].y < 0.96
        )
        if hips_in_frame:
            sx = 0.5 * (s_left.x + s_right.x) * img_w
            sy = 0.5 * (s_left.y + s_right.y) * img_h
            hx = 0.5 * (norm_lm[23].x + norm_lm[24].x) * img_w
            hy = 0.5 * (norm_lm[23].y + norm_lm[24].y) * img_h
            v_up = np.array([sx - hx, sy - hy], dtype=np.float64)
            v_up -= np.dot(v_up, u_left_2d) * u_left_2d
            n_up = float(np.linalg.norm(v_up))
            if n_up > 15.0:
                u_up_2d = v_up / n_up

        return u_left_2d, u_up_2d, d_shoulders_px

    def _compute_torso_basis_3d(self, world_lm) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p_sl = np.array([world_lm[11].x, world_lm[11].y, world_lm[11].z], dtype=np.float64)
        p_sr = np.array([world_lm[12].x, world_lm[12].y, world_lm[12].z], dtype=np.float64)

        v_left = p_sl - p_sr
        n_left = float(np.linalg.norm(v_left))
        e_left = v_left / max(n_left, 1e-5)

        hips_vis = min(getattr(world_lm[23], "visibility", 1.0), getattr(world_lm[24], "visibility", 1.0)) > 0.5
        if hips_vis:
            p_hl = np.array([world_lm[23].x, world_lm[23].y, world_lm[23].z], dtype=np.float64)
            p_hr = np.array([world_lm[24].x, world_lm[24].y, world_lm[24].z], dtype=np.float64)
            v_up = 0.5 * (p_sl + p_sr) - 0.5 * (p_hl + p_hr)
        else:
            v_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)

        v_up -= np.dot(v_up, e_left) * e_left
        e_up = v_up / max(float(np.linalg.norm(v_up)), 1e-5)

        e_fwd = np.cross(e_left, e_up)
        e_fwd /= max(float(np.linalg.norm(e_fwd)), 1e-5)
        return e_fwd, e_left, e_up

    def _compute_normalized_wrist_target(
        self,
        norm_lm,
        world_lm,
        side: str,
        img_w: int,
        img_h: int,
        cm_per_px: float,
        u_left_2d: np.ndarray,
        u_up_2d: np.ndarray,
        basis_3d: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    ) -> np.ndarray | None:
        if side == "left":
            idx_s, idx_e, idx_w = 11, 13, 15
        else:
            idx_s, idx_e, idx_w = 12, 14, 16

        s, e, w = norm_lm[idx_s], norm_lm[idx_e], norm_lm[idx_w]
        min_vis = min(
            getattr(s, "visibility", 1.0),
            getattr(e, "visibility", 1.0),
            getattr(w, "visibility", 1.0),
        )
        if min_vis < 0.30:
            return None

        # 1. Déplacements latéral (+Y) et vertical (+Z) calibrés en cm depuis la 2D
        v_sw_px = np.array([(w.x - s.x) * img_w, (w.y - s.y) * img_h], dtype=np.float64)
        dy_cm = float(np.dot(v_sw_px, u_left_2d)) * cm_per_px
        dz_cm = float(np.dot(v_sw_px, u_up_2d)) * cm_per_px

        ny = dy_cm / LONGUEUR_TOTALE_BRAS_CM
        nz = dz_cm / LONGUEUR_TOTALE_BRAS_CM

        # 2. Profondeur vers l'avant (+X) extraite du squelette 3D normalisé par la longueur du bras 3D
        nx = 0.35
        if basis_3d is not None and world_lm is not None:
            e_fwd, _, _ = basis_3d
            ws = np.array([world_lm[idx_s].x, world_lm[idx_s].y, world_lm[idx_s].z], dtype=np.float64)
            we = np.array([world_lm[idx_e].x, world_lm[idx_e].y, world_lm[idx_e].z], dtype=np.float64)
            ww = np.array([world_lm[idx_w].x, world_lm[idx_w].y, world_lm[idx_w].z], dtype=np.float64)

            len_3d = float(np.linalg.norm(we - ws) + np.linalg.norm(ww - we))
            if len_3d > 0.15:
                v_sw_3d = ww - ws
                nx_raw = float(np.dot(v_sw_3d, e_fwd)) / len_3d

                u_arm = (we - ws) / max(float(np.linalg.norm(we - ws)), 1e-5)
                u_fore = (ww - we) / max(float(np.linalg.norm(ww - we)), 1e-5)
                straightness = float(np.clip(np.dot(u_arm, u_fore), 0.0, 1.0))
                if nx_raw > 0.15:
                    nx_raw *= 1.0 + 0.22 * straightness
                nx = nx_raw

        # 3. Application des gains d'espace de travail et bornage dans la sphère atteignable
        target = np.array(
            [
                nx * WORKSPACE_GAIN_X + WORKSPACE_OFFSET_X,
                ny * WORKSPACE_GAIN_Y,
                nz * WORKSPACE_GAIN_Z,
            ],
            dtype=np.float64,
        )
        target[0] = float(np.clip(target[0], -0.25, 0.98))

        norm_r = float(np.linalg.norm(target))
        if norm_r > 0.96:
            target *= 0.96 / norm_r

        return target

    def process_landmarks(
        self, norm_lm, world_lm, img_w: int, img_h: int, now_sec: float
    ) -> dict[str, np.ndarray]:
        basis_2d = self._compute_torso_basis_2d(norm_lm, img_w, img_h)
        if basis_2d is None:
            return {}

        u_left_2d, u_up_2d, d_shoulders_px = basis_2d

        cos_yaw = 1.0
        basis_3d = None
        if world_lm is not None:
            dx_w = world_lm[12].x - world_lm[11].x
            dz_w = world_lm[12].z - world_lm[11].z
            cos_yaw = float(np.clip(abs(dx_w) / max(math.hypot(dx_w, dz_w), 1e-4), 0.75, 1.0))
            basis_3d = self._compute_torso_basis_3d(world_lm)

        cm_per_px = (LARGEUR_EPAULES_CM * cos_yaw) / d_shoulders_px

        results: dict[str, np.ndarray] = {}
        for side, pub in (("left", self.pub_left), ("right", self.pub_right)):
            raw_xyz = self._compute_normalized_wrist_target(
                norm_lm, world_lm, side, img_w, img_h, cm_per_px, u_left_2d, u_up_2d, basis_3d
            )
            if raw_xyz is None:
                continue

            smooth_xyz = self.filters[side].filter(raw_xyz, now_sec)
            norm_r = float(np.linalg.norm(smooth_xyz))
            if norm_r > 0.96:
                smooth_xyz *= 0.96 / norm_r

            results[side] = smooth_xyz

            msg = Float64MultiArray()
            msg.data = [float(smooth_xyz[0]), float(smooth_xyz[1]), float(smooth_xyz[2])]
            pub.publish(msg)

        return results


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
    try:
        cap, active_idx = _open_camera(cam_idx)
        print(f"[ARM-PUB] Caméra ouverte sur /dev/video{active_idx}", flush=True)
    except RuntimeError as e:
        print(f"[ARM-PUB] ERREUR : {e}", flush=True)
        sys.exit(1)

    print(
        f"[ARM-PUB] Suivi 3D cartésien actif (modèle={os.path.basename(model_path)}, "
        f"gains=({WORKSPACE_GAIN_X}, {WORKSPACE_GAIN_Y}, {WORKSPACE_GAIN_Z})).",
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

            now_mono = time.monotonic()
            ts_ms = max(int(now_mono * 1000), last_ts_ms + 1)
            last_ts_ms = ts_ms

            res = landmarker.detect_for_video(mp_image, ts_ms)

            targets_xyz = {}
            if res.pose_landmarks:
                _draw_upper_skeleton(frame, res.pose_landmarks[0])
                world_lm = res.pose_world_landmarks[0] if res.pose_world_landmarks else None
                targets_xyz = node.process_landmarks(res.pose_landmarks[0], world_lm, w, h, now_mono)

            if "left" in targets_xyz:
                lx, ly, lz = targets_xyz["left"]
                cv2.putText(
                    frame,
                    f"G[OK] X:{lx:+.2f} Y:{ly:+.2f} Z:{lz:+.2f}",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )
            else:
                cv2.putText(frame, "G[FIG]", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 120, 255), 2)

            if "right" in targets_xyz:
                rx, ry, rz = targets_xyz["right"]
                cv2.putText(
                    frame,
                    f"D[OK] X:{rx:+.2f} Y:{ry:+.2f} Z:{rz:+.2f}",
                    (15, 58),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 200, 255),
                    2,
                )
            else:
                cv2.putText(frame, "D[FIG]", (15, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 120, 255), 2)

            cv2.imshow("Arm Pose 3D (repere torse)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            elif key in (ord("r"), ord("R")):
                node.reset_filters()
                print("[ARM-PUB] Filtres One-Euro réinitialisés.", flush=True)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()