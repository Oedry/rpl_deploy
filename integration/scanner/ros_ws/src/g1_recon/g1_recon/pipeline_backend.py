#!/usr/bin/env python3
from g1_recon.g1_paths import G1_SCANNER_ROOT  # intégration rpl_deploy (M5b)
import os
import sys
import time

import cv2
import mujoco
import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import (
    Pose,
    Quaternion,
    Transform,
    TransformStamped,
    Vector3,
)
from rclpy.node import Node
from geometry_msgs.msg import Twist
from rclpy.executors import ExternalShutdownException
from rclpy._rclpy_pybind11 import RCLError
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool, Header
from tf2_msgs.msg import TFMessage

from g1_recon.simulated_walker import SimulatedWalker, WalkerConfig


def matrix_to_quaternion(r):
    trace = float(np.trace(r))
    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def ros_stamp(ns):
    from builtin_interfaces.msg import Time
    return Time(sec=int(ns // 1_000_000_000),
                nanosec=int(ns % 1_000_000_000))


class PipelineBackend(Node):
    def __init__(self):
        super().__init__("g1_pipeline_mujoco_backend")
        os.environ.setdefault("MUJOCO_GL", "egl")
        with open(f"{G1_SCANNER_ROOT}/config/scan.yaml") as stream:
            self.scan_cfg = yaml.safe_load(stream)
        with open(f"{G1_SCANNER_ROOT}/config/recon.yaml") as stream:
            self.recon_cfg = yaml.safe_load(stream)
        with open(f"{G1_SCANNER_ROOT}/config/pipeline_backend.yaml") as stream:
            self.backend_cfg = yaml.safe_load(stream)
        self.motion_mode = str(
            self.scan_cfg.get("motion", {}).get("motion_backend", "walker")
        )
        self.width = int(self.recon_cfg["camera"]["width"])
        self.height = int(self.recon_cfg["camera"]["height"])
        self.simulation_time_s = 0.0
        self.sim_ns = 1_000_000_000
        self.walker_frozen = False
        self.last_cmd_wall_time = None

        self._load_scene()
        # V4: changement d'environnement depuis l'interface (registre des
        # scènes). std_srvs/Trigger : la scène cible voyage par le fichier
        # de sélection du registre, jamais par un chemin du navigateur.
        from std_srvs.srv import Trigger
        self.create_service(
            Trigger, "/g1_pipeline/switch_scene", self.on_switch_scene)
        self.pub_clock = self.create_publisher(Clock, "/clock", 10)
        self.pub_color = self.create_publisher(
            Image,
            "/camera/color/image_raw",
            10,
        )
        self.pub_depth = self.create_publisher(
            Image,
            "/camera/depth/image_rect_raw",
            10,
        )
        self.pub_color_info = self.create_publisher(
            CameraInfo,
            "/camera/color/camera_info",
            10,
        )
        self.pub_depth_info = self.create_publisher(
            CameraInfo,
            "/camera/depth/camera_info",
            10,
        )
        self.pub_tf = self.create_publisher(TFMessage, "/tf", 10)
        self.sub_pose = self.create_subscription(
            Pose,
            "/g1_pipeline/base_pose",
            self.base_pose_callback,
            10,
        )
        self.sub_cmd_vel = self.create_subscription(
            Twist,
            "/cmd_vel",
            self.cmd_vel_callback,
            10,
        )
        self.sub_freeze = self.create_subscription(
            Bool,
            "/g1_pipeline/freeze_motion",
            self.freeze_callback,
            10,
        )
        self.timer = self.create_timer(0.1, self.publish_frame)

    # -- chargement / changement de scène (V4) ------------------------------
    def _load_scene(self, scene_xml=None):
        """Charge une scène et tout l'état MuJoCo dérivé.

        Appelé au démarrage (scène résolue par le registre : env >
        sélection UI > défaut) et par /g1_pipeline/switch_scene. Le
        rechargement ne touche pas les compteurs de temps (TF monotones)
        ni les publishers ; en cas d'échec, l'état courant reste intact.
        """
        from g1_recon.scene_registry import DEFAULT_SCENE_XML
        from g1_recon.scene_registry import current_scene_xml

        if scene_xml is None:
            scene_xml, scene_source = current_scene_xml()
        else:
            scene_source = "switch"
        model = mujoco.MjModel.from_xml_path(str(scene_xml))
        data = mujoco.MjData(model)
        camera_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_CAMERA, "d435i_rgb_camera",
        )
        if camera_id < 0:
            raise RuntimeError("MJCF camera d435i_rgb_camera is missing")
        free_joint_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint",
        )
        if free_joint_id < 0:
            raise RuntimeError("MJCF joint floating_base_joint is missing")
        base_qpos_adr = int(model.jnt_qposadr[free_joint_id])
        initial_base = model.qpos0[base_qpos_adr:base_qpos_adr + 7]
        base_pose = (
            float(initial_base[0]),
            float(initial_base[1]),
            float(initial_base[2]),
            0.0,
        )
        walker = None
        if self.motion_mode == "walker":
            start_pose = dict(self.backend_cfg["start_pose"])
            for key, environment_key in (
                ("x", "G1_START_X_M"),
                ("y", "G1_START_Y_M"),
                ("yaw", "G1_START_YAW_RAD"),
            ):
                if environment_key in os.environ:
                    start_pose[key] = float(os.environ[environment_key])
            base_pose = (
                float(start_pose["x"]),
                float(start_pose["y"]),
                base_pose[2],
                float(start_pose["yaw"]),
            )
            walker_cfg = WalkerConfig(**self.backend_cfg["walker"])
            walker = SimulatedWalker(
                base_pose[:2] + (base_pose[3],),
                walker_cfg,
                seed=int(os.environ.get(
                    "G1_WALKER_SEED",
                    self.backend_cfg.get("random_seed", 0),
                )),
            )
        elif self.motion_mode != "teleport":
            raise ValueError(
                f"unsupported pipeline motion_backend: {self.motion_mode}"
            )
        # Override de l'objet de calibration : uniquement pour la scène
        # par défaut (les scènes composées portent leurs propres geoms).
        object_cfg = self.recon_cfg["object"]
        object_geom_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "pipeline_test_box",
        )
        if object_geom_id >= 0:
            model.geom_size[object_geom_id] = (
                np.asarray(object_cfg["size_xyz"], dtype=float) * 0.5
            )
            model.geom_pos[object_geom_id] = np.asarray(
                object_cfg["position_xyz"], dtype=float,
            )
            model.geom_rgba[object_geom_id] = np.asarray(
                object_cfg["red"], dtype=float,
            )
        elif str(scene_xml) == DEFAULT_SCENE_XML:
            raise RuntimeError("MJCF geom pipeline_test_box is missing")
        for geom_id in range(model.ngeom):
            if int(model.geom_bodyid[geom_id]) != 0:
                model.geom_group[geom_id] = 2
        width = self.width
        height = self.height
        render_option = mujoco.MjvOption()
        mujoco.mjv_defaultOption(render_option)
        render_option.geomgroup[:] = 0
        render_option.geomgroup[0] = 1
        color_renderer = mujoco.Renderer(
            model, height=height, width=width,
        )
        depth_renderer = mujoco.Renderer(
            model, height=height, width=width,
        )
        depth_renderer.enable_depth_rendering()
        # Validation faite : on publie le nouvel état d'un seul tenant.
        getattr(self, "color_renderer", None) and self.color_renderer.close()
        getattr(self, "depth_renderer", None) and self.depth_renderer.close()
        self.scene_xml = str(scene_xml)
        self.scene_source = scene_source
        self.model = model
        self.data = data
        self.camera_id = camera_id
        self.base_qpos_adr = base_qpos_adr
        self.base_pose = base_pose
        self.walker = walker
        self.render_option = render_option
        self.color_renderer = color_renderer
        self.depth_renderer = depth_renderer
        self.vfov = float(model.cam_fovy[camera_id])
        self.fx = self.fy = float(
            (height * 0.5) / np.tan(np.deg2rad(self.vfov) * 0.5)
        )
        self.cx = float((width - 1) * 0.5)
        self.cy = float((height - 1) * 0.5)
        self.near_plane = float(self.recon_cfg["render"]["near_plane_m"])
        self.far_plane = float(self.recon_cfg["render"]["far_plane_m"])
        noise_cfg = self.backend_cfg.get("depth_noise", {})
        self.depth_noise_enabled = bool(noise_cfg.get("enabled", False)) or (
            os.environ.get("G1_DEPTH_NOISE", "") == "1"
        )
        self.depth_noise_rng = np.random.default_rng(
            seed=int(noise_cfg.get("random_seed", 0))
        )
        self.depth_noise_sigma_scale = float(
            noise_cfg.get("sigma_scale_s2_per_m", 0.0025)
        )
        self.depth_noise_invalid_fraction = float(
            noise_cfg.get("invalid_pixel_fraction", 0.01)
        )
        self.depth_noise_edge_gradient = float(
            noise_cfg.get("edge_gradient_m", 0.05)
        )
        self.depth_noise_quantization = float(
            noise_cfg.get("quantization_m", 0.001)
        )
        self._build_ray_fan()
        self.depth_mode = self._select_depth_mode()
        self.get_logger().info(
            f"depth mode: {self.depth_mode} (G1_DEPTH_RAYCAST="
            f"{os.environ.get('G1_DEPTH_RAYCAST', 'auto')})"
        )

    def _build_ray_fan(self):
        """Rayons pixel → directions caméra MuJoCo (+x droite, +y haut,
        regard = -z), une fois par scène. Le filtre geomgroup[0] est le
        même que celui du rendu GL : le robot (déplacé en groupe 2 par
        _load_scene) est exclu des deux chemins."""
        height, width = self.height, self.width
        u, v = np.meshgrid(
            np.arange(width, dtype=np.float64),
            np.arange(height, dtype=np.float64),
        )
        dx = (u - self.cx) / self.fx
        dy = -(v - self.cy) / self.fy
        dirs = np.stack([dx, dy, -np.ones_like(dx)], axis=-1).reshape(-1, 3)
        # zfac = cos(angle rayon / axe optique), calculé sur les directions
        # BRUTES : la z-depth (convention du depth GL métrique et de la
        # reprojection TSDF) vaut dist * zfac.
        self._ray_zfac = (
            1.0 / np.linalg.norm(dirs, axis=1)
        ).reshape(height, width)
        # Vecteurs UNITAIRES : mj_multiRay retourne alors la distance
        # euclidienne t le long du rayon (dist * zfac = z-depth).
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        self._ray_dirs = np.ascontiguousarray(dirs)
        self._ray_geomid = np.zeros(dirs.shape[0], dtype=np.int32)
        self._ray_dist = np.zeros(dirs.shape[0], dtype=np.float64)
        self._ray_geomgroup = np.zeros(mujoco.mjNGROUP, dtype=np.uint8)
        self._ray_geomgroup[0] = 1
        # mj_multiRay >= 3.17 exige un argument `normal` (1D aplati,
        # 3*nray, récepteur des normales d'impact) absent en 3.3.x.
        self._ray_normal = np.ascontiguousarray(
            np.zeros(3 * dirs.shape[0], dtype=np.float64),
        )
        self._multiray_with_normal = None  # détecté au premier appel

    def _render_depth_raycast(self):
        """Profondeur métrique par lancer de rayons CPU (mj_multiRay).

        Contournement du depth EGL figé observé sur le driver amdgpu du
        poste opérateur : le z-buffer relu après mjr_render reste à la
        première pose rendue, toutes les frames suivantes publient une
        profondeur obsolète. mj_multiRay interroge le moteur de collision
        MuJoCo (validé pixel à pixel contre le premier rendu GL dans
        test_depth_raycast.py). La profondeur retournée est la distance
        le long de l'axe optique (z-depth), même convention que le depth
        GL métrique de MuJoCo.
        """
        data = self.data
        rot = data.cam_xmat[self.camera_id].reshape(3, 3)
        vec = np.ascontiguousarray(
            (rot @ self._ray_dirs.T).T,
        ).reshape(-1)
        # cutoff=mjMAXVAL : un cutoff fini décale les distances retournées
        # (mesuré : médiane 2,07 m pour des hits ≤ 2,0 m) ; le masquage
        # near/far de la profondeur publiée est fait dans _publish_frame.
        kwargs = dict(
            m=self.model,
            d=data,
            pnt=data.cam_xpos[self.camera_id],
            vec=vec,
            geomgroup=self._ray_geomgroup,
            flg_static=1,
            bodyexclude=-1,
            geomid=self._ray_geomid,
            dist=self._ray_dist,
            nray=self._ray_dirs.shape[0],
            cutoff=mujoco.mjMAXVAL,
        )
        if self._multiray_with_normal is None:
            # Détection unique de la signature : 3.17+ refuse l'appel sans
            # `normal` (TypeError), 3.3.x refuse l'appel avec.
            try:
                mujoco.mj_multiRay(normal=self._ray_normal, **kwargs)
                self._multiray_with_normal = True
            except TypeError:
                self._multiray_with_normal = False
        elif self._multiray_with_normal:
            mujoco.mj_multiRay(normal=self._ray_normal, **kwargs)
        else:
            mujoco.mj_multiRay(**kwargs)
        return (
            self._ray_dist.reshape(self.height, self.width)
            * self._ray_zfac
        )

    def _select_depth_mode(self):
        """Choix du chemin de profondeur.

        Défaut : raycast. Le depth EGL de ce poste peut se figer après
        plusieurs frames (RGB vivant, z-buffer obsolète) : une sonde au
        démarrage ne détecte pas ce gel tardif, et des données de
        profondeur silencieusement obsolètes invalident carte et
        reconstruction. Le raycast CPU (mj_multiRay, ~0,17 s/frame)
        réplique le depth GL au pixel près (test_depth_raycast.py).
        G1_DEPTH_RAYCAST=0 force le GL (machines au driver sain),
        =auto déclenche la sonde de gel au chargement.
        """
        mode = os.environ.get("G1_DEPTH_RAYCAST", "raycast").strip().lower()
        if mode in ("1", "true", "raycast", ""):
            return "raycast"
        if mode in ("0", "false", "gl"):
            return "gl"
        base = slice(self.base_qpos_adr, self.base_qpos_adr + 3)
        saved_qpos = self.data.qpos[self.base_qpos_adr:
                                    self.base_qpos_adr + 7].copy()
        frames = []
        try:
            for offset in (0.0, 0.3):
                self.data.qpos[base] = (
                    saved_qpos[0] + offset,
                    saved_qpos[1],
                    saved_qpos[2],
                )
                mujoco.mj_forward(self.model, self.data)
                self.depth_renderer.update_scene(
                    self.data,
                    camera=self.camera_id,
                    scene_option=self.render_option,
                )
                frames.append(self.depth_renderer.render().copy())
        finally:
            self.data.qpos[self.base_qpos_adr:self.base_qpos_adr + 7] = (
                saved_qpos
            )
            mujoco.mj_forward(self.model, self.data)
        if np.array_equal(frames[0], frames[1]):
            self.get_logger().warning(
                "depth EGL figé détecté (2 poses, 0 image différente) : "
                "bascule automatique en raycast CPU mj_multiRay"
            )
            return "raycast"
        return "gl"

    def on_switch_scene(self, request, response):
        """std_srvs/Trigger : recharge la scène choisie dans l'interface.

        Refus si la session est verrouillée (G1_SCENE_XML), si le robot
        bouge ou si la motion est figée (reconstruction/arrêt en cours).
        En cas d'échec de chargement, la scène courante reste servie et
        l'erreur est remontée explicitement (jamais de bascule silencieuse).
        """
        if os.environ.get("G1_SCENE_XML"):
            response.success = False
            response.message = (
                "scène imposée par G1_SCENE_XML (mode compatibilité) : "
                "changement refusé"
            )
            return response
        if self.walker is not None and self.walker_frozen:
            response.success = False
            response.message = (
                "motion figée (reconstruction ou arrêt en cours) : "
                "changement de scène refusé"
            )
            return response
        timeout_s = float(
            self.backend_cfg["walker"]["command_timeout_s"])
        if (self.walker is not None
                and self.last_cmd_wall_time is not None
                and time.monotonic() - self.last_cmd_wall_time <= timeout_s):
            response.success = False
            response.message = (
                "le robot est en mouvement : changement de scène refusé"
            )
            return response
        from g1_recon.scene_registry import current_scene_xml
        scene_xml, _source = current_scene_xml()
        if os.path.realpath(scene_xml) == os.path.realpath(self.scene_xml):
            response.success = True
            response.message = "scène déjà chargée"
            return response
        try:
            self._load_scene(scene_xml)
        except Exception as error:
            response.success = False
            response.message = (
                f"chargement impossible ({type(error).__name__}): {error}"
            )
            return response
        response.success = True
        response.message = self.scene_xml
        return response

    def base_pose_callback(self, pose):
        if self.motion_mode != "teleport":
            return
        self.base_pose = (
            float(pose.position.x),
            float(pose.position.y),
            float(pose.position.z),
            float(np.arctan2(
                2.0 * (pose.orientation.w * pose.orientation.z),
                1.0 - 2.0 * (pose.orientation.z * pose.orientation.z),
            )),
        )

    def cmd_vel_callback(self, command):
        if self.walker is None or self.walker_frozen:
            return
        self.last_cmd_wall_time = time.monotonic()
        self.walker.command(
            self.simulation_time_s,
            float(command.linear.x),
            float(command.angular.z),
        )

    def freeze_callback(self, message):
        self.walker_frozen = bool(message.data)
        if self.walker_frozen and self.walker is not None:
            self.walker.force_stop()

    def apply_depth_noise(self, depth):
        """D435i-style depth noise (mission 6): gaussian sigma ~ z^2, 1 %
        random dropouts, invalid where the depth gradient exceeds the edge
        threshold, then millimetre quantization."""
        if self.depth_noise_sigma_scale > 0.0:
            sigma = self.depth_noise_sigma_scale * depth ** 2
            depth = depth + self.depth_noise_rng.normal(
                0.0, 1.0, size=depth.shape
            ).astype(np.float32) * sigma.astype(np.float32)
        if self.depth_noise_invalid_fraction > 0.0:
            drop = self.depth_noise_rng.random(depth.shape) < (
                self.depth_noise_invalid_fraction
            )
            depth[drop] = 0.0
        if self.depth_noise_edge_gradient > 0.0:
            gy, gx = np.gradient(depth)
            edge = (np.abs(gy) + np.abs(gx)) > self.depth_noise_edge_gradient
            depth[edge] = 0.0
        if self.depth_noise_quantization > 0.0:
            depth = np.round(
                depth / self.depth_noise_quantization
            ) * self.depth_noise_quantization
        return depth.astype(np.float32)

    def publish_frame(self):
        try:
            self._publish_frame()
        except RCLError:
            if rclpy.ok():
                raise

    def _publish_frame(self):
        if self.walker is not None and not self.walker_frozen:
            if (
                self.last_cmd_wall_time is None
                or time.monotonic() - self.last_cmd_wall_time
                > self.backend_cfg["walker"]["command_timeout_s"]
            ):
                self.walker.force_stop()
            x, y, yaw = self.walker.step(
                self.simulation_time_s + 0.1,
                0.1,
            )
            self.base_pose = (x, y, self.base_pose[2], yaw)
        x, y, z, yaw = self.base_pose
        self.data.qpos[self.base_qpos_adr:self.base_qpos_adr + 7] = (
            x,
            y,
            z,
            np.cos(yaw * 0.5),
            0.0,
            0.0,
            np.sin(yaw * 0.5),
        )
        mujoco.mj_forward(self.model, self.data)
        self.color_renderer.update_scene(
            self.data,
            camera=self.camera_id,
            scene_option=self.render_option,
        )
        rgb = self.color_renderer.render().copy()
        if self.depth_mode == "raycast":
            depth = self._render_depth_raycast()
        else:
            self.depth_renderer.update_scene(
                self.data,
                camera=self.camera_id,
                scene_option=self.render_option,
            )
            depth = self.depth_renderer.render().copy()
        depth = np.where(
            (depth > self.near_plane) & (depth < self.far_plane),
            depth,
            0.0,
        ).astype(np.float32)
        if self.depth_noise_enabled:
            depth = self.apply_depth_noise(depth)
        camera_position = self.data.cam_xpos[self.camera_id].copy()
        mujoco_rotation = self.data.cam_xmat[self.camera_id].reshape(3, 3).copy()

        header = Header(
            stamp=ros_stamp(self.sim_ns),
            frame_id="camera_color_optical_frame",
        )
        self.pub_clock.publish(Clock(clock=ros_stamp(self.sim_ns)))

        ros_rotation = mujoco_rotation @ np.array([
            [1, 0, 0],
            [0, -1, 0],
            [0, 0, -1],
        ])
        ros_quaternion = matrix_to_quaternion(ros_rotation)
        transform = TransformStamped(
            header=Header(
                stamp=ros_stamp(self.sim_ns),
                frame_id="map",
            ),
            child_frame_id="camera_color_optical_frame",
            transform=Transform(
                translation=Vector3(
                    x=float(camera_position[0]),
                    y=float(camera_position[1]),
                    z=float(camera_position[2]),
                ),
                rotation=Quaternion(
                    x=float(ros_quaternion[1]),
                    y=float(ros_quaternion[2]),
                    z=float(ros_quaternion[3]),
                    w=float(ros_quaternion[0]),
                ),
            ),
        )
        base_transform = TransformStamped(
            header=Header(
                stamp=ros_stamp(self.sim_ns),
                frame_id="map",
            ),
            child_frame_id="pelvis",
            transform=Transform(
                translation=Vector3(x=x, y=y, z=z),
                rotation=Quaternion(
                    x=0.0,
                    y=0.0,
                    z=float(np.sin(yaw * 0.5)),
                    w=float(np.cos(yaw * 0.5)),
                ),
            ),
        )
        self.pub_tf.publish(
            TFMessage(transforms=[base_transform, transform])
        )

        color = Image(
            header=header,
            height=self.height,
            width=self.width,
            encoding="rgb8",
            is_bigendian=0,
            step=self.width * 3,
            data=rgb.astype(np.uint8).tobytes(),
        )
        self.pub_color.publish(color)
        depth_message = Image(
            header=header,
            height=self.height,
            width=self.width,
            encoding="32FC1",
            is_bigendian=0,
            step=self.width * 4,
            data=depth.tobytes(),
        )
        self.pub_depth.publish(depth_message)

        k = [self.fx, 0.0, self.cx, 0.0, self.fy, self.cy,
             0.0, 0.0, 1.0]
        r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        p = [self.fx, 0.0, self.cx, 0.0, 0.0, self.fy, self.cy,
             0.0, 0.0, 0.0, 1.0, 0.0]
        info = CameraInfo(
            header=header,
            height=self.height,
            width=self.width,
            distortion_model="plumb_bob",
            d=[],
            k=k,
            r=r,
            p=p,
            binning_x=0,
            binning_y=0,
        )
        self.pub_color_info.publish(info)
        self.pub_depth_info.publish(info)
        self.sim_ns += 100_000_000
        self.simulation_time_s += 0.1


def main():
    rclpy.init()
    node = PipelineBackend()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.color_renderer.close()
        node.depth_renderer.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
