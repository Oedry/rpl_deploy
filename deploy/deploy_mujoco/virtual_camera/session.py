"""Orchestrateur hors ligne : liste de poses -> captures + keyframes (mode fichiers).

Pipeline par pose planifiée :
  1. capacités effectives + atteignabilité (carte LiDAR virtuelle uniquement) ;
  2. collision robot entier vs scène (marge paramétrable) sur la pose PLANIFIÉE ;
  3. perturbation d'arrivée (contrainte e) -> pose RÉELLE placée (jamais la pose
     planifiée) + collision re-vérifiée ;
  4. délai de stabilisation (paramètre, dérivé des mesures de la tâche C) ;
  5. rafale de N captures, netteté par frame, la meilleure est retenue ;
  6. keyframe écrit sur disque (keyframes.write_keyframe).

Le rendu passe par G1ROS2Sensors (import, aucune duplication du rendu) :
render_rgbd() — la MÊME méthode que la publication ROS appelle, donc sortie
identique à la sim complète à état égal (testé, contrainte a / tâche C.1).
Limitation documentée : le robot virtuel est cinématique (mj_forward), le
balancement dynamique post-arrêt de la sim complète n'est pas simulé ; le délai
de stabilisation est appliqué comme métadonnée (stamp capture = arrivée + délai).
"""

import itertools
import os
import time

import numpy as np

from .capabilities import load_capabilities, validate_cmd
from .collision import SceneCollisionChecker
from .keyframes import sharpness_laplacian, write_keyframe, write_session_meta
from .noise import DepthNoiseModel
from .occupancy import OccupancyGrid
from .perturbation import PosePerturber
from .reachability import validate_reachability
from .virtual_robot import VirtualRobot

DEFAULTS = {
    "settle_s": 2.0,        # délai avant capture (mesure C.2 : stabilisation 1.5-1.76 s)
    "burst": 3,             # taille de rafale
    "collision_margin_m": 0.02,
    "noise": None,          # dict d'overrides DepthNoiseModel ; None = bruit OFF
    "noise_seed": 0,
}


class VirtualCameraSession:
    def __init__(
        self,
        scene_xml: str,
        controller: str = "fastsac",
        seed: int = 0,
        render_fn=None,
        sensor=None,
        **options,
    ):
        self.scene_xml = scene_xml
        self.opts = dict(DEFAULTS)
        self.opts.update(options)
        self.robot = VirtualRobot(scene_xml, controller=controller)
        self.caps = load_capabilities()
        self.collision = SceneCollisionChecker(self.robot.m, self.opts["collision_margin_m"])
        self.perturber = PosePerturber(seed=seed)
        self.noise = DepthNoiseModel(seed=self.opts["noise_seed"], **(self.opts["noise"] or {}))
        self._kf_counter = itertools.count(0)

        if sensor is None:
            # Rendu/LiDAR : réutilisation de G1ROS2Sensors (aucun ROS requis ici).
            from ros2_sensors import G1ROS2Sensors

            sensor = G1ROS2Sensors(self.robot.m, self.robot.d)
            if not sensor.init_camera_offline():
                raise RuntimeError(
                    "rendu offscreen indisponible (EGL/OSMesa) : la caméra "
                    "virtuelle exige un environnement GL (utiliser le conteneur "
                    "g1_simulation ou une machine avec EGL)"
                )
        self.sensor = sensor
        self._render_fn = render_fn or self._render_from_sensor

        # Pose de départ = spawn du contrôleur (pose par défaut, au sol).
        self.robot.place(0.0, 0.0, 0.0, z=0.82)
        self.robot.settle_to_ground()
        self.start_pose = self.robot.robot_pose()
        self.grid = self._build_occupancy()

    # ------------------------------------------------------------- capteurs
    def _render_from_sensor(self):
        rgb, depth_m = self.sensor.render_rgbd()
        depth_mm = np.clip(depth_m * 1000.0, 0, 65535).astype(np.uint16)
        return rgb, depth_mm

    def _build_occupancy(self) -> OccupancyGrid:
        """Carte d'occupation UNIQUEMENT LiDAR (contrainte c), chemin synchrone."""
        pos, R = self.robot.mid360_pose_world()
        pts = self.sensor.lidar_points()
        return OccupancyGrid().build_from_points(pts, pos, R)

    # ------------------------------------------------------------ validation
    def check_pose(self, x: float, y: float, yaw: float,
                   cmd_vx: float | None = None) -> dict:
        """Validation complète SANS capture : {'ok': bool, 'reason': str, ...}."""
        ok, reason, info = validate_reachability(
            self.start_pose, (x, y, yaw), self.grid, caps=self.caps
        )
        if not ok:
            return {"ok": False, "reason": reason, "stage": "reachability", **info}

        self.robot.place(x, y, yaw, z=self.robot.d.qpos[2])
        coll_ok, coll_reason = self.collision.check(self.robot.d)
        if not coll_ok:
            return {"ok": False, "reason": coll_reason, "stage": "collision", **info}

        if cmd_vx is not None:
            cmd_ok, cmd_reason = validate_cmd([cmd_vx, 0.0, 0.0], self.caps)
            if not cmd_ok:
                return {"ok": False, "reason": cmd_reason, "stage": "capabilities", **info}
        return {"ok": True, "reason": "", **info}

    # --------------------------------------------------------------- capture
    def capture_pose(self, x: float, y: float, yaw: float,
                     out_dir: str | None = None) -> dict:
        """
        Valide, place la pose RÉELLE (perturbée), rafale, keyframe.
        Retour : dict résultat (ok, keyframe_dir, sharpness, poses, timings).
        """
        check = self.check_pose(x, y, yaw)
        result = {"planned": {"x": x, "y": y, "yaw": yaw}, "check": check,
                  "ok": bool(check["ok"]), "reason": check.get("reason", "")}
        if not check["ok"]:
            return result

        # Perturbation d'arrivée (e) -> pose réelle. Placement depuis 3 cm
        # au-dessus + descente au contact : la hauteur de base est imposée par
        # le contact (pose des jambes), comme en sim ; sur scénarios plats la
        # perturbation z ne déplace donc pas la base (limite documentée).
        z_now = float(self.robot.d.qpos[2])
        p = self.perturber.perturb(x, y, yaw, z=z_now)
        self.robot.place(p["x"], p["y"], p["yaw"], z=p.get("z", z_now) + 0.03)
        self.robot.settle_to_ground()
        coll_ok, coll_reason = self.collision.check(self.robot.d)
        result["collision_after_perturbation"] = {"ok": coll_ok, "reason": coll_reason}
        if not coll_ok:
            result["ok"] = False
            result["reason"] = "pose perturbée en collision : " + coll_reason
            return result

        settle = float(self.opts["settle_s"])
        burst_n = int(self.opts["burst"])
        frames = []
        t_capture = float(self.robot.d.time) + settle
        for _ in range(burst_n):
            rgb, depth_mm = self._render_fn()
            noisy = self.noise.apply(depth_mm, rgb=rgb)
            sharp = sharpness_laplacian(rgb)
            frames.append({"rgb": rgb, "depth_mm": noisy, "sharpness": sharp,
                           "stamp_sim": t_capture})

        best = max(frames, key=lambda f: f["sharpness"])
        cam_info = {
            "width": int(self.sensor.cam_width),
            "height": int(self.sensor.cam_height),
            "fx": float(self.sensor.cam_fx),
            "fy": float(self.sensor.cam_fy),
            "cx": float(self.sensor.cam_cx),
            "cy": float(self.sensor.cam_cy),
            "distortion_model": "plumb_bob",
            "distortion_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
            "frame_id": "d435_color_optical_frame",
        }
        pose_odom = self.robot.camera_pose_odom()

        result.update({
            "ok": True,
            "actual_pose": p,
            "camera_pose_odom": pose_odom,
            "sharpness": [f["sharpness"] for f in frames],
            "best_sharpness": best["sharpness"],
            "stamp_sim": t_capture,
        })

        if out_dir is not None:
            idx = next(self._kf_counter)
            kf_dir = write_keyframe(
                out_dir, idx, t_capture, best["rgb"], best["depth_mm"],
                cam_info, pose_odom, best["sharpness"],
            )
            result["keyframe_dir"] = kf_dir
        return result

    def occupancy_image(self):
        return self.grid.as_image()

    def write_session_meta(self, out_dir: str, poses: list) -> None:
        write_session_meta(out_dir, os.path.basename(self.scene_xml),
                           self.caps["controller"], poses)


def new_session_dir(export_root: str | None = None) -> str:
    root = export_root or os.path.join(
        os.path.dirname(__file__), "..", "..", "..", "reconstruction", "exports", "keyframes"
    )
    root = os.path.abspath(root)
    session = time.strftime("vc_%Y%m%d_%H%M%S")
    path = os.path.join(root, session)
    os.makedirs(path, exist_ok=True)
    return path
