#!/usr/bin/env python3
"""
phone_ros_publisher.py — Nœud ROS 2 caméra latérale / 3-4 (Smartphone Wi-Fi/USB) :
Mesure la profondeur vers l'avant (nx) et la hauteur (nz) du poignet ET du coude
dans le plan sagittal calibré (28 cm bras, 25 cm avant-bras) et publie sur
/arm_pose/cam_side/{left,right}.
"""

import argparse
import glob
import math
import os
import sys
import threading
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


DEFAULT_PHONE_URL = "http://10.115.180.183:8080/video"

LONGUEUR_BRAS_CM = 28.0
LONGUEUR_AVANT_BRAS_CM = 25.0
LONGUEUR_TOTALE_BRAS_CM = LONGUEUR_BRAS_CM + LONGUEUR_AVANT_BRAS_CM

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


class LatestFrameReader:
    """Lit le flux réseau OpenCV dans un thread dédié en jetant les images en retard."""

    def __init__(self, source: int | str):
        self.cap = cv2.VideoCapture(source)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._frame_id: int = 0
        self._stopped = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        if self.cap.isOpened():
            self._thread.start()

    def is_opened(self) -> bool:
        return self.cap.isOpened()

    def _loop(self) -> None:
        while not self._stopped:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                time.sleep(0.002)
                continue
            with self._lock:
                self._frame = frame
                self._frame_id += 1

    def read_latest(self) -> tuple[int, np.ndarray | None]:
        with self._lock:
            if self._frame is None:
                return 0, None
            return self._frame_id, self._frame.copy()

    def release(self) -> None:
        self._stopped = True
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self.cap.release()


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
    print(f"[PHONE-PUB] Téléchargement de pose_landmarker_full.task -> {target_path}...", flush=True)
    urllib.request.urlretrieve(MODEL_URL, target_path)
    return target_path


def _draw_side_overlay(
    frame: np.ndarray,
    norm_lm,
    u_fwd_2d: np.ndarray | None,
    u_up_2d: np.ndarray | None,
) -> None:
    h, w = frame.shape[:2]
    pts: dict[int, tuple[int, int]] = {}
    for idx in (0, 11, 12, 13, 14, 15, 16, 23, 24):
        lm = norm_lm[idx]
        if getattr(lm, "visibility", 1.0) > 0.30 and -0.05 <= lm.x <= 1.05 and -0.05 <= lm.y <= 1.15:
            pts[idx] = (int(np.clip(lm.x, 0.0, 1.0) * w), int(np.clip(lm.y, 0.0, 1.0) * h))

    for a, b in UPPER_BODY_EDGES:
        if a in pts and b in pts:
            cv2.line(frame, pts[a], pts[b], (0, 230, 0), 2)

    for idx, pt in pts.items():
        if idx == 0:
            continue
        color = (0, 255, 0) if idx in (11, 13, 15, 23) else (0, 165, 255)
        cv2.circle(frame, pt, 5, color, -1)

    if u_fwd_2d is not None and u_up_2d is not None and 11 in pts and 12 in pts:
        cx = int(0.5 * (pts[11][0] + pts[12][0]))
        cy = int(0.5 * (pts[11][1] + pts[12][1]))
        p_fwd = (int(cx + u_fwd_2d[0] * 55), int(cy + u_fwd_2d[1] * 55))
        p_up = (int(cx + u_up_2d[0] * 55), int(cy + u_up_2d[1] * 55))
        cv2.arrowedLine(frame, (cx, cy), p_fwd, (255, 255, 0), 2, tipLength=0.25)
        cv2.arrowedLine(frame, (cx, cy), p_up, (0, 255, 255), 2, tipLength=0.25)


class PhoneSidePublisher(Node):
    def __init__(self, phone_side: str = "auto"):
        super().__init__("phone_side_publisher")
        self.pub_left = self.create_publisher(Float64MultiArray, "/arm_pose/cam_side/left", 10)
        self.pub_right = self.create_publisher(Float64MultiArray, "/arm_pose/cam_side/right", 10)
        self.phone_side = phone_side
        self._facing_sign: float = 1.0
        self._cm_per_px_ema: float | None = None

    def _compute_sagittal_basis_2d(
        self, norm_lm, world_lm, img_w: int, img_h: int
    ) -> tuple[np.ndarray, np.ndarray] | None:
        s_left, s_right = norm_lm[11], norm_lm[12]
        if min(getattr(s_left, "visibility", 1.0), getattr(s_right, "visibility", 1.0)) < 0.35:
            return None

        sx = 0.5 * (s_left.x + s_right.x) * img_w
        sy = 0.5 * (s_left.y + s_right.y) * img_h

        grav_up = np.array([0.0, -1.0], dtype=np.float64)
        hips_in_frame = (
            min(getattr(norm_lm[23], "visibility", 1.0), getattr(norm_lm[24], "visibility", 1.0)) > 0.45
            and 0.02 < norm_lm[23].y < 0.96
            and 0.02 < norm_lm[24].y < 0.96
        )
        if hips_in_frame:
            hx = 0.5 * (norm_lm[23].x + norm_lm[24].x) * img_w
            hy = 0.5 * (norm_lm[23].y + norm_lm[24].y) * img_h
            v_torso = np.array([sx - hx, sy - hy], dtype=np.float64)
            n_t = float(np.linalg.norm(v_torso))
            if n_t > 15.0:
                v_blended = 0.80 * grav_up + 0.20 * (v_torso / n_t)
                u_up_2d = v_blended / float(np.linalg.norm(v_blended))
            else:
                u_up_2d = grav_up
        else:
            u_up_2d = grav_up

        u_fwd_cand = np.array([-u_up_2d[1], u_up_2d[0]], dtype=np.float64)
        if u_fwd_cand[0] < 0.0:
            u_fwd_cand = -u_fwd_cand

        if self.phone_side == "right":
            self._facing_sign = 1.0
        elif self.phone_side == "left":
            self._facing_sign = -1.0
        else:
            score = 0.0
            nose = norm_lm[0]
            if getattr(nose, "visibility", 0.0) > 0.50:
                dx_nose_px = (nose.x * img_w) - sx
                score += float(np.clip(dx_nose_px / 25.0, -2.0, 2.0))

            if world_lm is not None:
                p_sl = np.array([world_lm[11].x, world_lm[11].y, world_lm[11].z], dtype=np.float64)
                p_sr = np.array([world_lm[12].x, world_lm[12].y, world_lm[12].z], dtype=np.float64)
                v_left = p_sl - p_sr
                v_up_3d = np.array([0.0, -1.0, 0.0], dtype=np.float64)
                e_fwd_3d = np.cross(v_left, v_up_3d)
                n_f = float(np.linalg.norm(e_fwd_3d))
                if n_f > 1e-4:
                    score += float(e_fwd_3d[0] / n_f)

            if score > 0.35:
                self._facing_sign = 1.0
            elif score < -0.35:
                self._facing_sign = -1.0

        u_fwd_2d = self._facing_sign * u_fwd_cand
        return u_fwd_2d, u_up_2d

    def _update_metric_scale(self, norm_lm, img_w: int, img_h: int) -> float | None:
        candidates: list[float] = []
        for idx_s, idx_e, idx_w in ((11, 13, 15), (12, 14, 16)):
            s, e, w = norm_lm[idx_s], norm_lm[idx_e], norm_lm[idx_w]
            if min(getattr(s, "visibility", 1.0), getattr(e, "visibility", 1.0)) > 0.60:
                len_u_px = math.hypot((e.x - s.x) * img_w, (e.y - s.y) * img_h)
                if len_u_px > 25.0:
                    candidates.append(LONGUEUR_BRAS_CM / len_u_px)
            if min(getattr(e, "visibility", 1.0), getattr(w, "visibility", 1.0)) > 0.60:
                len_f_px = math.hypot((w.x - e.x) * img_w, (w.y - e.y) * img_h)
                if len_f_px > 25.0:
                    candidates.append(LONGUEUR_AVANT_BRAS_CM / len_f_px)

        if not candidates:
            return self._cm_per_px_ema

        sorted_c = sorted(candidates)
        best_slice = sorted_c[: max(1, (len(sorted_c) + 1) // 2)]
        inst_scale = float(np.clip(np.median(best_slice), 0.10, 1.50))

        if self._cm_per_px_ema is None:
            self._cm_per_px_ema = inst_scale
        else:
            self._cm_per_px_ema += 0.12 * (inst_scale - self._cm_per_px_ema)

        return self._cm_per_px_ema

    def process_landmarks(
        self, norm_lm, world_lm, img_w: int, img_h: int, now_sec: float
    ) -> tuple[dict[str, tuple[float, float, float]], np.ndarray | None, np.ndarray | None]:
        basis = self._compute_sagittal_basis_2d(norm_lm, world_lm, img_w, img_h)
        if basis is None:
            return {}, None, None

        u_fwd_2d, u_up_2d = basis
        cm_per_px = self._update_metric_scale(norm_lm, img_w, img_h)
        if cm_per_px is None:
            return {}, u_fwd_2d, u_up_2d

        results: dict[str, tuple[float, float, float]] = {}
        for side, pub, (idx_s, idx_e, idx_w) in (
            ("left", self.pub_left, (11, 13, 15)),
            ("right", self.pub_right, (12, 14, 16)),
        ):
            s, e, w = norm_lm[idx_s], norm_lm[idx_e], norm_lm[idx_w]
            vis_s = float(getattr(s, "visibility", 1.0))
            vis_e = float(getattr(e, "visibility", 1.0))
            vis_w = float(getattr(w, "visibility", 1.0))
            if min(vis_s, vis_e, vis_w) < 0.25:
                continue

            # Poignet relatif à l'épaule
            v_sw_px = np.array([(w.x - s.x) * img_w, (w.y - s.y) * img_h], dtype=np.float64)
            dx_cm = float(np.dot(v_sw_px, u_fwd_2d)) * cm_per_px
            dz_cm = float(np.dot(v_sw_px, u_up_2d)) * cm_per_px
            nx = float(np.clip(dx_cm / LONGUEUR_TOTALE_BRAS_CM, -0.45, 1.0))
            nz = float(np.clip(dz_cm / LONGUEUR_TOTALE_BRAS_CM, -1.0, 1.0))

            # Coude relatif à l'épaule (normalisé par la même portée totale 53 cm)
            v_se_px = np.array([(e.x - s.x) * img_w, (e.y - s.y) * img_h], dtype=np.float64)
            dx_e_cm = float(np.dot(v_se_px, u_fwd_2d)) * cm_per_px
            dz_e_cm = float(np.dot(v_se_px, u_up_2d)) * cm_per_px
            nx_e = float(np.clip(dx_e_cm / LONGUEUR_TOTALE_BRAS_CM, -0.45, 0.65))
            nz_e = float(np.clip(dz_e_cm / LONGUEUR_TOTALE_BRAS_CM, -0.65, 0.65))

            results[side] = (nx, nz, min(vis_s, vis_e, vis_w))

            msg = Float64MultiArray()
            msg.data = [nx, 0.0, nz, vis_s, vis_e, vis_w, float(now_sec), nx_e, 0.0, nz_e]
            pub.publish(msg)

        return results, u_fwd_2d, u_up_2d


def _parse_source(raw: str) -> int | str:
    raw = raw.strip()
    return int(raw) if raw.isdigit() else raw


def main() -> None:
    parser = argparse.ArgumentParser(description="Publisher ROS 2 caméra latérale téléphone")
    parser.add_argument("--url", type=str, default=os.environ.get("PHONE_CAM_SOURCE", DEFAULT_PHONE_URL))
    parser.add_argument(
        "--side",
        type=str,
        default=os.environ.get("PHONE_SIDE", "auto"),
        choices=["auto", "right", "left"],
        help="Côté où est placé le téléphone par rapport à l'opérateur (auto, right, left)",
    )
    parser.add_argument("--headless", action="store_true", help="Désactive l'affichage OpenCV")
    args = parser.parse_args()

    source = _parse_source(args.url)

    rclpy.init()
    node = PhoneSidePublisher(phone_side=args.side)

    model_path = _resolve_pose_model()
    base_options = mp_python.BaseOptions(model_asset_path=model_path)
    options = mp_vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.55,
        min_pose_presence_confidence=0.55,
        min_tracking_confidence=0.55,
    )
    landmarker = mp_vision.PoseLandmarker.create_from_options(options)

    print(f"[PHONE-PUB] Connexion au flux téléphone : {source} (side={args.side})...", flush=True)
    reader = LatestFrameReader(source)
    if not reader.is_opened():
        print(f"[PHONE-PUB] ERREUR : impossible d'ouvrir '{source}'.", flush=True)
        sys.exit(1)

    print("[PHONE-PUB] Flux téléphone connecté (sans buffer).", flush=True)

    last_ts_ms = 0
    last_frame_id = 0
    prev_t = time.monotonic()
    fps_ema = 0.0

    win_name = "Phone Side Cam (Profondeur X/Z)"
    if not args.headless:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.moveWindow(win_name, 720, 60)

    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.0)

            frame_id, frame = reader.read_latest()
            if frame is None or frame_id == last_frame_id:
                time.sleep(0.002)
                continue
            last_frame_id = frame_id

            now_mono = time.monotonic()
            dt = max(now_mono - prev_t, 1e-4)
            prev_t = now_mono
            fps_ema = (1.0 / dt) if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * (1.0 / dt))

            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = max(int(now_mono * 1000), last_ts_ms + 1)
            last_ts_ms = ts_ms

            res = landmarker.detect_for_video(mp_image, ts_ms)

            obs_map = {}
            u_fwd_2d = None
            u_up_2d = None
            if res.pose_landmarks:
                world_lm = res.pose_world_landmarks[0] if res.pose_world_landmarks else None
                obs_map, u_fwd_2d, u_up_2d = node.process_landmarks(
                    res.pose_landmarks[0], world_lm, w, h, now_mono
                )

            if not args.headless:
                if res.pose_landmarks:
                    _draw_side_overlay(frame, res.pose_landmarks[0], u_fwd_2d, u_up_2d)

                cv2.putText(
                    frame,
                    f"SIDE ({args.side}) | {w}x{h} | {fps_ema:.1f} FPS",
                    (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2,
                )

                if "left" in obs_map:
                    lx, lz, lv = obs_map["left"]
                    cv2.putText(
                        frame,
                        f"SIDE G[v={lv:.2f}] X:{lx:+.2f} Z:{lz:+.2f}",
                        (12, 52),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 0),
                        2,
                    )
                if "right" in obs_map:
                    rx, rz, rv = obs_map["right"]
                    cv2.putText(
                        frame,
                        f"SIDE D[v={rv:.2f}] X:{rx:+.2f} Z:{rz:+.2f}",
                        (12, 78),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 200, 255),
                        2,
                    )

                cv2.imshow("Phone Side Cam (Profondeur X/Z)", frame)
                if (cv2.waitKey(1) & 0xFF) in (27, ord("q"), ord("Q")):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        reader.release()
        if not args.headless:
            cv2.destroyAllWindows()
        landmarker.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()