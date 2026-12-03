#!/usr/bin/env python3
"""
webcam_ros_publisher.py — Nœud ROS 2 caméra frontale (Webcam PC) :
Mesure les coordonnées métriques dans le plan du torse (dy_torso_cm, dz_torso_cm)
calibrées sur la largeur d'épaules (38 cm) et estime la distance caméra-torse (d_front_cm)
pour permettre la triangulation perspective exacte dans conjugate_ros.py.
"""

import argparse
import glob
import math
import os
import sys
import time
import urllib.request

for _ros_path in (
    "/opt/ros/humble/local/lib/python3.10/dist-packages",
    "/opt/ros/humble/lib/python3.10/dist-packages",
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


LARGEUR_EPAULES_CM = 38.0
HAUTEUR_BUSTE_CM = 48.0
LONGUEUR_TOTALE_BRAS_CM = 53.0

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
    print(f"[WEBCAM-PUB] Téléchargement de pose_landmarker_full.task -> {target_path}...", flush=True)
    urllib.request.urlretrieve(MODEL_URL, target_path)
    return target_path


def _open_working_camera(preferred_index: int) -> tuple[cv2.VideoCapture | None, int]:
    """Teste preferred_index puis scanne 0..5 en vérifiant qu'une vraie image RGB est lue."""
    candidates = [preferred_index] + [i for i in range(6) if i != preferred_index]
    backends = [cv2.CAP_V4L2, cv2.CAP_ANY] if os.name != "nt" else [cv2.CAP_ANY]

    for idx in candidates:
        for backend in backends:
            cap = cv2.VideoCapture(idx, backend)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

            got_frame = False
            for _ in range(12):
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    got_frame = True
                    break
                time.sleep(0.03)

            if got_frame:
                return cap, idx
            cap.release()

    return None, -1


def _draw_front_overlay(frame: np.ndarray, norm_lm) -> None:
    h, w = frame.shape[:2]
    pts: dict[int, tuple[int, int]] = {}
    for idx in (11, 12, 13, 14, 15, 16, 23, 24):
        lm = norm_lm[idx]
        if getattr(lm, "visibility", 1.0) > 0.30 and -0.05 <= lm.x <= 1.05 and -0.05 <= lm.y <= 1.15:
            pts[idx] = (int(np.clip(lm.x, 0.0, 1.0) * w), int(np.clip(lm.y, 0.0, 1.0) * h))

    for a, b in UPPER_BODY_EDGES:
        if a in pts and b in pts:
            cv2.line(frame, pts[a], pts[b], (0, 230, 0), 2)

    for idx, pt in pts.items():
        color = (0, 255, 0) if idx in (11, 13, 15, 23) else (0, 165, 255)
        cv2.circle(frame, pt, 5, color, -1)


class WebcamFrontPublisher(Node):
    def __init__(self):
        super().__init__("webcam_front_publisher")
        self.pub_left = self.create_publisher(Float64MultiArray, "/arm_pose/cam_front/left", 10)
        self.pub_right = self.create_publisher(Float64MultiArray, "/arm_pose/cam_front/right", 10)
        self._cm_per_px_ema: float | None = None

    def _update_torso_scale(self, norm_lm, img_w: int, img_h: int) -> float | None:
        s_left, s_right = norm_lm[11], norm_lm[12]
        if min(getattr(s_left, "visibility", 1.0), getattr(s_right, "visibility", 1.0)) < 0.45:
            return self._cm_per_px_ema

        candidates: list[float] = []
        sh_w_px = math.hypot((s_left.x - s_right.x) * img_w, (s_left.y - s_right.y) * img_h)
        if sh_w_px > 40.0:
            candidates.append(LARGEUR_EPAULES_CM / sh_w_px)

        h_left, h_right = norm_lm[23], norm_lm[24]
        if (
            min(getattr(h_left, "visibility", 1.0), getattr(h_right, "visibility", 1.0)) > 0.50
            and 0.05 < h_left.y < 0.98
            and 0.05 < h_right.y < 0.98
        ):
            sx = 0.5 * (s_left.x + s_right.x) * img_w
            sy = 0.5 * (s_left.y + s_right.y) * img_h
            hx = 0.5 * (h_left.x + h_right.x) * img_w
            hy = 0.5 * (h_left.y + h_right.y) * img_h
            torso_h_px = math.hypot(sx - hx, sy - hy)
            if torso_h_px > 50.0:
                candidates.append(HAUTEUR_BUSTE_CM / torso_h_px)

        if not candidates:
            return self._cm_per_px_ema

        inst_scale = float(np.clip(np.median(candidates), 0.10, 0.85))
        if self._cm_per_px_ema is None:
            self._cm_per_px_ema = inst_scale
        else:
            self._cm_per_px_ema += 0.12 * (inst_scale - self._cm_per_px_ema)
        return self._cm_per_px_ema

    def process_landmarks(
        self, norm_lm, world_lm, img_w: int, img_h: int, now_sec: float
    ) -> dict[str, tuple[float, float, float, float]]:
        cm_per_px = self._update_torso_scale(norm_lm, img_w, img_h)
        if cm_per_px is None:
            return {}

        focal_px = 0.88 * float(img_w)
        d_front_cm = float(np.clip(focal_px * cm_per_px, 60.0, 300.0))

        results: dict[str, tuple[float, float, float, float]] = {}
        for side, pub, (idx_s, idx_e, idx_w) in (
            ("left", self.pub_left, (11, 13, 15)),
            ("right", self.pub_right, (12, 14, 16)),
        ):
            s, e, w = norm_lm[idx_s], norm_lm[idx_e], norm_lm[idx_w]
            vis_s = float(getattr(s, "visibility", 1.0))
            vis_e = float(getattr(e, "visibility", 1.0))
            vis_w = float(getattr(w, "visibility", 1.0))
            if min(vis_s, vis_e, vis_w) < 0.30:
                continue

            dy_torso_cm = ((w.x - s.x) * img_w) * cm_per_px
            dz_torso_cm = -((w.y - s.y) * img_h) * cm_per_px

            dy_elbow_cm = ((e.x - s.x) * img_w) * cm_per_px
            dz_elbow_cm = -((e.y - s.y) * img_h) * cm_per_px

            nx_est = 0.15
            if world_lm is not None:
                dz_w = float(world_lm[idx_s].z - world_lm[idx_w].z)
                nx_est = float(np.clip(dz_w / 0.55, -0.25, 0.95))

            ny_norm = float(np.clip(dy_torso_cm / LONGUEUR_TOTALE_BRAS_CM, -1.0, 1.0))
            nz_norm = float(np.clip(dz_torso_cm / LONGUEUR_TOTALE_BRAS_CM, -1.0, 1.0))

            results[side] = (nx_est, ny_norm, nz_norm, min(vis_s, vis_e, vis_w))

            msg = Float64MultiArray()
            msg.data = [
                nx_est,
                ny_norm,
                nz_norm,
                vis_s,
                vis_e,
                vis_w,
                float(now_sec),
                float(dy_torso_cm),
                float(dz_torso_cm),
                float(d_front_cm),
                float(dy_elbow_cm),
                float(dz_elbow_cm),
            ]
            pub.publish(msg)

        return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Publisher ROS 2 caméra frontale webcam PC")
    parser.add_argument("--cam-index", type=int, default=int(os.environ.get("ARM_CAM_INDEX", "0")))
    parser.add_argument("--headless", action="store_true", help="Désactive l'affichage OpenCV")
    args = parser.parse_args()

    rclpy.init()
    node = WebcamFrontPublisher()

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

    cap, active_idx = _open_working_camera(args.cam_index)
    if cap is None:
        print(
            f"[WEBCAM-PUB] ERREUR : aucune webcam fonctionnelle trouvée (demandé={args.cam_index}, scanné 0..5).",
            flush=True,
        )
        sys.exit(1)

    print(f"[WEBCAM-PUB] Webcam /dev/video{active_idx} connectée.", flush=True)

    win_name = "Webcam Front (PC)"
    if not args.headless:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.moveWindow(win_name, 40, 60)

    last_ts_ms = 0
    empty_reads = 0

    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.0)
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                empty_reads += 1
                if empty_reads % 200 == 0:
                    print(f"[WEBCAM-PUB] Attention : aucune image reçue depuis /dev/video{active_idx}...", flush=True)
                if not args.headless:
                    cv2.waitKey(1)
                time.sleep(0.005)
                continue
            empty_reads = 0

            now_mono = time.monotonic()
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = max(int(now_mono * 1000), last_ts_ms + 1)
            last_ts_ms = ts_ms

            res = landmarker.detect_for_video(mp_image, ts_ms)
            obs_map = {}
            if res.pose_landmarks:
                world_lm = res.pose_world_landmarks[0] if res.pose_world_landmarks else None
                obs_map = node.process_landmarks(res.pose_landmarks[0], world_lm, w, h, now_mono)

            if not args.headless:
                if res.pose_landmarks:
                    _draw_front_overlay(frame, res.pose_landmarks[0])

                if "left" in obs_map:
                    lx, ly, lz, lv = obs_map["left"]
                    cv2.putText(
                        frame,
                        f"FRONT G[v={lv:.2f}] X:{lx:+.2f} Y:{ly:+.2f} Z:{lz:+.2f}",
                        (12, 26),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 0),
                        2,
                    )
                if "right" in obs_map:
                    rx, ry, rz, rv = obs_map["right"]
                    cv2.putText(
                        frame,
                        f"FRONT D[v={rv:.2f}] X:{rx:+.2f} Y:{ry:+.2f} Z:{rz:+.2f}",
                        (12, 52),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 200, 255),
                        2,
                    )

                cv2.imshow(win_name, frame)
                if (cv2.waitKey(1) & 0xFF) in (27, ord("q"), ord("Q")):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()
        landmarker.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()