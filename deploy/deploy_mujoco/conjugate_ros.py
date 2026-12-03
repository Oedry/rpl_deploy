#!/usr/bin/env python3
"""
conjugate_ros.py — Superviseur et fusion stéréo par triangulation perspective :
  - Profondeur X mesurée par la caméra latérale téléphone (phone_ros_publisher.py)
  - Latéral Y et Hauteur Z corrigés de la perspective frontale (webcam_ros_publisher.py)
  - Publie poignet + coude 3D [wx, wy, wz, ex, ey, ez] sur /arm_pose/{left,right}/real_xyz_m
"""

import argparse
import math
import os
import signal
import subprocess
import sys
import time

for _ros_path in (
    "/opt/ros/humble/local/lib/python3.10/dist-packages",
    "/opt/ros/humble/lib/python3.10/site-packages",
):
    if os.path.isdir(_ros_path) and _ros_path not in sys.path:
        sys.path.append(_ros_path)

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

LONGUEUR_BRAS_M = 0.28
LONGUEUR_AVANT_BRAS_M = 0.25
LONGUEUR_TOTALE_BRAS_M = LONGUEUR_BRAS_M + LONGUEUR_AVANT_BRAS_M  # 0.53 m
LONGUEUR_TOTALE_BRAS_CM = 53.0

WORKSPACE_GAIN_X = 1.65
WORKSPACE_GAIN_Y = 1.10
WORKSPACE_GAIN_Z = 1.05

FILTER_MIN_CUTOFF = 1.3
FILTER_BETA = 2.8
FILTER_D_CUTOFF = 1.0

MAX_MSG_AGE_SEC = 0.85
SIDE_VIS_MIN = 0.52
SIDE_VIS_FULL = 0.80
FUSION_HZ = 50.0


class OneEuroFilter3D:
    """Filtre passe-bas adaptatif One-Euro pour vecteur 3D."""

    def __init__(self, min_cutoff: float = 1.3, beta: float = 2.8, d_cutoff: float = 1.0):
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


class ConjugateArmNode(Node):
    def __init__(self, child_procs: list[tuple[str, subprocess.Popen]] | None = None):
        super().__init__("conjugate_arm_node")
        self.child_procs = child_procs or []
        self._dead_reported: set[str] = set()

        self.pub_real = {
            "left": self.create_publisher(Float64MultiArray, "/arm_pose/left/real_xyz_m", 10),
            "right": self.create_publisher(Float64MultiArray, "/arm_pose/right/real_xyz_m", 10),
        }
        self.pub_target = {
            "left": self.create_publisher(Float64MultiArray, "/arm_pose/left/target_xyz", 10),
            "right": self.create_publisher(Float64MultiArray, "/arm_pose/right/target_xyz", 10),
        }

        self.front_obs: dict[str, dict | None] = {"left": None, "right": None}
        self.side_obs: dict[str, dict | None] = {"left": None, "right": None}

        self.create_subscription(
            Float64MultiArray, "/arm_pose/cam_front/left", lambda m: self._on_obs("front", "left", m), 10
        )
        self.create_subscription(
            Float64MultiArray, "/arm_pose/cam_front/right", lambda m: self._on_obs("front", "right", m), 10
        )
        self.create_subscription(
            Float64MultiArray, "/arm_pose/cam_side/left", lambda m: self._on_obs("side", "left", m), 10
        )
        self.create_subscription(
            Float64MultiArray, "/arm_pose/cam_side/right", lambda m: self._on_obs("side", "right", m), 10
        )

        self.filters_wrist = {
            "left": OneEuroFilter3D(FILTER_MIN_CUTOFF, FILTER_BETA, FILTER_D_CUTOFF),
            "right": OneEuroFilter3D(FILTER_MIN_CUTOFF, FILTER_BETA, FILTER_D_CUTOFF),
        }
        self.filters_elbow = {
            "left": OneEuroFilter3D(FILTER_MIN_CUTOFF, FILTER_BETA, FILTER_D_CUTOFF),
            "right": OneEuroFilter3D(FILTER_MIN_CUTOFF, FILTER_BETA, FILTER_D_CUTOFF),
        }
        self._last_log_t = 0.0
        self.create_timer(1.0 / FUSION_HZ, self._fusion_step)

    def _on_obs(self, cam: str, side: str, msg: Float64MultiArray) -> None:
        if len(msg.data) < 6:
            return
        nx, ny, nz = float(msg.data[0]), float(msg.data[1]), float(msg.data[2])
        vis_s, vis_e, vis_w = float(msg.data[3]), float(msg.data[4]), float(msg.data[5])

        if cam == "front":
            dy_torso_cm = float(msg.data[7]) if len(msg.data) >= 10 else ny * LONGUEUR_TOTALE_BRAS_CM
            dz_torso_cm = float(msg.data[8]) if len(msg.data) >= 10 else nz * LONGUEUR_TOTALE_BRAS_CM
            d_front_cm = float(msg.data[9]) if len(msg.data) >= 10 else 135.0
            dy_elbow_cm = float(msg.data[10]) if len(msg.data) >= 12 else 0.52 * dy_torso_cm
            dz_elbow_cm = float(msg.data[11]) if len(msg.data) >= 12 else 0.52 * dz_torso_cm
            self.front_obs[side] = {
                "nx": nx,
                "ny": ny,
                "nz": nz,
                "dy_cm": dy_torso_cm,
                "dz_cm": dz_torso_cm,
                "d_cam_cm": d_front_cm,
                "dy_e_cm": dy_elbow_cm,
                "dz_e_cm": dz_elbow_cm,
                "vis": min(vis_s, vis_e, vis_w),
                "recv_t": time.monotonic(),
            }
        else:
            nx_e = float(msg.data[7]) if len(msg.data) >= 10 else 0.52 * nx
            nz_e = float(msg.data[9]) if len(msg.data) >= 10 else 0.52 * nz
            self.side_obs[side] = {
                "nx": nx,
                "nz": nz,
                "nx_e": nx_e,
                "nz_e": nz_e,
                "vis": min(vis_s, vis_e, vis_w),
                "recv_t": time.monotonic(),
            }

    def _fuse_side(self, side: str, now: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, str] | None:
        f = self.front_obs[side]
        s = self.side_obs[side]

        front_ok = f is not None and (now - f["recv_t"]) <= MAX_MSG_AGE_SEC and f["vis"] >= 0.35
        side_ok = s is not None and (now - s["recv_t"]) <= MAX_MSG_AGE_SEC and s["vis"] >= SIDE_VIS_MIN

        if not front_ok and not side_ok:
            return None

        y_out_sign = 1.0 if side == "left" else -1.0

        if front_ok and side_ok:
            alpha_side = float(np.clip((s["vis"] - SIDE_VIS_MIN) / (SIDE_VIS_FULL - SIDE_VIS_MIN), 0.0, 1.0))

            x_side_cm = s["nx"] * LONGUEUR_TOTALE_BRAS_CM
            x_front_cm = max(f["nx"] * LONGUEUR_TOTALE_BRAS_CM, 0.0)
            x_cm = alpha_side * x_side_cm + (1.0 - alpha_side) * x_front_cm

            k_persp = float(np.clip(1.0 - (x_cm / f["d_cam_cm"]), 0.45, 1.25))
            y_cm = f["dy_cm"] * k_persp
            z_front_cm = f["dz_cm"] * k_persp
            z_side_cm = s["nz"] * LONGUEUR_TOTALE_BRAS_CM
            z_cm = (0.65 * alpha_side) * z_side_cm + (1.0 - 0.65 * alpha_side) * z_front_cm

            xe_side_cm = s["nx_e"] * LONGUEUR_TOTALE_BRAS_CM
            xe_cm = alpha_side * xe_side_cm + (1.0 - alpha_side) * (0.52 * x_cm)
            k_persp_e = float(np.clip(1.0 - (xe_cm / f["d_cam_cm"]), 0.55, 1.20))
            ye_cm = f["dy_e_cm"] * k_persp_e + y_out_sign * 4.0
            ze_front_cm = f["dz_e_cm"] * k_persp_e
            ze_side_cm = s["nz_e"] * LONGUEUR_TOTALE_BRAS_CM
            ze_cm = (0.65 * alpha_side) * ze_side_cm + (1.0 - 0.65 * alpha_side) * ze_front_cm

            raw_wrist_m = np.array([x_cm, y_cm, z_cm], dtype=np.float64) / 100.0
            raw_elbow_m = np.array([xe_cm, ye_cm, ze_cm], dtype=np.float64) / 100.0
            mode = f"STEREO(a={alpha_side:.2f}|Xs={x_side_cm:+.0f},Yf={f['dy_cm']:+.0f},k={k_persp:.2f})"
        elif front_ok:
            x_cm = max(f["nx"] * LONGUEUR_TOTALE_BRAS_CM, 4.0)
            k_persp = float(np.clip(1.0 - (x_cm / f["d_cam_cm"]), 0.55, 1.15))
            y_cm = f["dy_cm"] * k_persp
            z_cm = f["dz_cm"] * k_persp
            raw_wrist_m = np.array([x_cm, y_cm, z_cm], dtype=np.float64) / 100.0
            raw_elbow_m = np.array(
                [0.52 * x_cm, f["dy_e_cm"] * k_persp + y_out_sign * 5.0, f["dz_e_cm"] * k_persp - 4.0],
                dtype=np.float64,
            ) / 100.0
            mode = "FRONT-ONLY"
        else:
            x_cm = s["nx"] * LONGUEUR_TOTALE_BRAS_CM
            y_cm = y_out_sign * 12.0
            z_cm = s["nz"] * LONGUEUR_TOTALE_BRAS_CM
            raw_wrist_m = np.array([x_cm, y_cm, z_cm], dtype=np.float64) / 100.0
            raw_elbow_m = np.array(
                [s["nx_e"] * LONGUEUR_TOTALE_BRAS_CM, y_out_sign * 16.0, s["nz_e"] * LONGUEUR_TOTALE_BRAS_CM],
                dtype=np.float64,
            ) / 100.0
            mode = "SIDE-ONLY"

        norm_w = float(np.linalg.norm(raw_wrist_m))
        if norm_w > LONGUEUR_TOTALE_BRAS_M:
            raw_wrist_m *= LONGUEUR_TOTALE_BRAS_M / norm_w

        norm_e = float(np.linalg.norm(raw_elbow_m))
        if norm_e > 1e-4:
            raw_elbow_m *= LONGUEUR_BRAS_M / norm_e

        smooth_wrist_m = self.filters_wrist[side].filter(raw_wrist_m, now)
        smooth_elbow_m = self.filters_elbow[side].filter(raw_elbow_m, now)

        norm_xyz = smooth_wrist_m / LONGUEUR_TOTALE_BRAS_M
        target_xyz = np.array(
            [
                float(np.clip(norm_xyz[0] * WORKSPACE_GAIN_X, -0.25, 0.98)),
                float(norm_xyz[1] * WORKSPACE_GAIN_Y),
                float(norm_xyz[2] * WORKSPACE_GAIN_Z),
            ],
            dtype=np.float64,
        )
        norm_t = float(np.linalg.norm(target_xyz))
        if norm_t > 0.96:
            target_xyz *= 0.96 / norm_t

        return smooth_wrist_m, smooth_elbow_m, target_xyz, mode

    def _fusion_step(self) -> None:
        now = time.monotonic()
        status_parts: list[str] = []

        for name, proc in self.child_procs:
            rc = proc.poll()
            if rc is not None and name not in self._dead_reported:
                self._dead_reported.add(name)
                print(f"[CONJUGATE] ALERTE : {name} s'est arrêté (code={rc}).", flush=True)

        for side in ("left", "right"):
            res = self._fuse_side(side, now)
            if res is None:
                continue

            wrist_m, elbow_m, target_xyz, mode = res

            msg_real = Float64MultiArray()
            msg_real.data = [
                float(wrist_m[0]), float(wrist_m[1]), float(wrist_m[2]),
                float(elbow_m[0]), float(elbow_m[1]), float(elbow_m[2]),
            ]
            self.pub_real[side].publish(msg_real)

            msg_tgt = Float64MultiArray()
            msg_tgt.data = [float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])]
            self.pub_target[side].publish(msg_tgt)

            tag = "G" if side == "left" else "D"
            status_parts.append(
                f"{tag}[{mode}] reel=({wrist_m[0]*100:+.0f},{wrist_m[1]*100:+.0f},{wrist_m[2]*100:+.0f})cm"
            )

        if now - self._last_log_t >= 1.0:
            self._last_log_t = now
            if status_parts:
                print("[CONJUGATE] " + " | ".join(status_parts), flush=True)
            else:
                print("[CONJUGATE] En attente des flux caméra...", flush=True)


def _terminate_children(procs: list[tuple[str, subprocess.Popen]]) -> None:
    for name, proc in procs:
        if proc.poll() is None:
            print(f"[CONJUGATE] Arrêt de {name} (PID {proc.pid})...", flush=True)
            try:
                proc.send_signal(signal.SIGINT)
            except Exception:
                pass

    deadline = time.monotonic() + 2.0
    for _, proc in procs:
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        if proc.poll() is None:
            proc.terminate()


def main() -> None:
    parser = argparse.ArgumentParser(description="Superviseur et fusion stéréo webcam + téléphone")
    parser.add_argument("--no-webcam", action="store_true", help="Ne pas lancer webcam_ros_publisher.py")
    parser.add_argument("--no-phone", action="store_true", help="Ne pas lancer phone_ros_publisher.py")
    parser.add_argument("--headless", action="store_true", help="Lance les caméras sans fenêtre OpenCV")
    parser.add_argument("--cam-index", type=int, default=int(os.environ.get("ARM_CAM_INDEX", "0")))
    parser.add_argument("--phone-url", type=str, default=os.environ.get("PHONE_CAM_SOURCE", "http://10.115.180.183:8080/video"))
    parser.add_argument("--phone-side", type=str, default=os.environ.get("PHONE_SIDE", "right"), choices=["auto", "right", "left"])
    args = parser.parse_args()

    child_procs: list[tuple[str, subprocess.Popen]] = []
    env = os.environ.copy()

    if not args.no_webcam:
        webcam_script = os.path.join(SCRIPT_DIR, "webcam_ros_publisher.py")
        cmd_webcam = [sys.executable, webcam_script, "--cam-index", str(args.cam_index)]
        if args.headless:
            cmd_webcam.append("--headless")
        print(f"[CONJUGATE] Lancement auto : {' '.join(cmd_webcam)}", flush=True)
        child_procs.append(("webcam_ros_publisher", subprocess.Popen(cmd_webcam, env=env)))

    if not args.no_phone:
        phone_script = os.path.join(SCRIPT_DIR, "phone_ros_publisher.py")
        cmd_phone = [sys.executable, phone_script, "--url", args.phone_url, "--side", args.phone_side]
        if args.headless:
            cmd_phone.append("--headless")
        print(f"[CONJUGATE] Lancement auto : {' '.join(cmd_phone)}", flush=True)
        child_procs.append(("phone_ros_publisher", subprocess.Popen(cmd_phone, env=env)))

    rclpy.init()
    node = ConjugateArmNode(child_procs=child_procs)
    print(
        "[CONJUGATE] Triangulation stéréo active -> /arm_pose/{left,right}/real_xyz_m",
        flush=True,
    )

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        _terminate_children(child_procs)


if __name__ == "__main__":
    main()