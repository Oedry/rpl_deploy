# Pont ROS 2 M3 — publication de l'état du simulateur RPL dans ROS 2 Humble.
#
# Rôle : le simulateur rpl_deploy (run_sim.py) reste l'unique propriétaire de
# la physique et du contrôleur. Ce pont ne fait que COPIER l'état MuJoCo
# (snapshot verrouillé, jamais de référence partagée live) et le publier :
#
#   /clock                        rosgraph_msgs/Clock      (temps de simulation)
#   /joint_states                 sensor_msgs/JointState   (vraie qpos/qvel MuJoCo)
#   /tf                           tf2_msgs/TFMessage       (map→pelvis→torso_link→capteurs)
#   /imu/data                     sensor_msgs/Imu          (site "imu" du modèle RPL)
#   /camera/color/image_raw       sensor_msgs/Image        (rgb8, rendu GL)
#   /camera/depth/image_rect_raw  sensor_msgs/Image        (32FC1, mètres, raycast CPU)
#   /camera/{color,depth}/camera_info  sensor_msgs/CameraInfo
#   /livox/lidar (option)         sensor_msgs/PointCloud2  (diagnostique, OFF par défaut)
#
# Conventions (alignées sur le consommateur g1_scan/pipeline_backend.py) :
#   - profondeur = z-depth le long de l'axe optique (dist * zfac), 32FC1 en
#     mètres, 0.0 = pas de retour ;
#   - TF : repères optiques ROS (z avant, x droite, y bas) distincts du
#     repère caméra MuJoCo (-z avant, +y haut) ;
#   - horodatage = temps de simulation MuJoCo (aucun mélange avec l'horloge
#     système) ; les consommateurs doivent activer use_sim_time.
#
# Le rig D435i reste provisoire pour les scènes qui l'embarquent. RICO 43 DoF
# réutilise head_camera en RGB-D et les résolutions du contrat scanner.
from __future__ import annotations

import math
import os
import queue
import threading
import time as wall_time
from pathlib import Path

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = Path(
    os.environ.get(
        "PAD_INTEGRATION_CONFIG",
        str(REPO_ROOT / "integration" / "config" / "integrated_session.yaml"),
    )
)


def _load_config() -> dict:
    try:
        import yaml
    except ImportError:
        return {}
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH) as f:
            full = yaml.safe_load(f) or {}
        config = dict(full.get("m3_bridge", {}) or {})
        config["scanner_camera_resolution"] = (
            full.get("camera", {}).get("resolution", {}) or {})
        return config
    return {}


# ---------------------------------------------------------------- utilitaires
def quat_mul(a_wxyz: np.ndarray, b_wxyz: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a_wxyz
    bw, bx, by, bz = b_wxyz
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def quat_conj(q_wxyz: np.ndarray) -> np.ndarray:
    return np.array([q_wxyz[0], -q_wxyz[1], -q_wxyz[2], -q_wxyz[3]])


def quat_rotate(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    q_vec = q_wxyz[1:]
    t = 2.0 * np.cross(q_vec, v)
    return v + q_wxyz[0] * t + np.cross(q_vec, t)


def relative_transform(parent_pos, parent_quat_wxyz, child_pos, child_quat_wxyz):
    """T(parent<-child) depuis les poses monde des deux corps."""
    inv_q = quat_conj(parent_quat_wxyz)
    p_rel = quat_rotate(inv_q, np.asarray(child_pos) - np.asarray(parent_pos))
    q_rel = quat_mul(inv_q, np.asarray(child_quat_wxyz))
    return p_rel, q_rel


# Ropt<-mj : repère optique ROS depuis le repère caméra MuJoCo.
# x_o = x_m, y_o = -y_m, z_o = -z_m (rotation 180° autour de X).
OPT_FROM_MJ_WXYZ = np.array([0.0, 1.0, 0.0, 0.0])

# Ropt<-urdf : repère optique ROS depuis le lien RealSense URDF
# (+X avant, +Y gauche, +Z haut) : z_o = X_u, x_o = -Y_u, y_o = -Z_u.
# Matrice [[0,0,1],[-1,0,0],[0,-1,0]] -> quaternion (w,x,y,z) :
OPT_FROM_URDF_WXYZ = np.array([math.sqrt(0.5), -math.sqrt(0.5), 0.0, 0.0])


def _depth_dirs(width: int, height: int, fovy_deg: float):
    """Directions rayons unitaires dans le repère caméra MuJoCo + zfac.

    Mêmes conventions que g1_scan pipeline_backend._precompute_rays :
    dx=(u-cx)/fx, dy=-(v-cy)/fy, z=-1 ; dirs unitaires ; z-depth = dist*zfac.
    """
    fy = (height / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)
    fx = fy  # pixels carrés (pinhole MuJoCo)
    u, v = np.meshgrid(
        np.arange(width, dtype=np.float64),
        np.arange(height, dtype=np.float64),
    )
    dx = (u - width / 2.0) / fx
    dy = -(v - height / 2.0) / fy
    dirs = np.stack([dx, dy, -np.ones_like(dx)], axis=-1).reshape(-1, 3)
    norm = np.linalg.norm(dirs, axis=1)
    zfac = (1.0 / norm).reshape(height, width)
    dirs /= norm[:, None]
    return np.ascontiguousarray(dirs), zfac


def _builtin_time(stamp: float):
    from builtin_interfaces.msg import Time

    sec = int(math.floor(stamp))
    return Time(sec=sec, nanosec=int(round((stamp - sec) * 1e9)) % 1000000000)


def _header(stamp: float, frame_id: str):
    from std_msgs.msg import Header

    return Header(stamp=_builtin_time(stamp), frame_id=frame_id)


def _camera_info(width: int, height: int, fovy_deg: float, frame_id: str, stamp: float):
    from sensor_msgs.msg import CameraInfo

    fy = (height / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)
    fx = fy
    cx, cy = width / 2.0, height / 2.0
    k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
    p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
    return CameraInfo(
        header=_header(stamp, frame_id),
        height=height,
        width=width,
        distortion_model="plumb_bob",
        d=[],  # pinhole rectiligne MuJoCo : distorsion nulle (approximation)
        k=k,
        r=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        p=p,
        binning_x=0,
        binning_y=0,
    )


def _vec3(a):
    from geometry_msgs.msg import Vector3

    return Vector3(x=float(a[0]), y=float(a[1]), z=float(a[2]))


def _quat(q_wxyz):
    from geometry_msgs.msg import Quaternion

    q = np.asarray(q_wxyz)
    return Quaternion(x=float(q[1]), y=float(q[2]), z=float(q[3]), w=float(q[0]))


def _mat9_to_quat_wxyz(m9) -> np.ndarray:
    """Matrice 3x3 (aplatie 9) -> quaternion (w,x,y,z). Méthode Shepperd."""
    m = np.asarray(m9, dtype=np.float64).reshape(3, 3)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s,
                      (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s,
                      (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s,
                      0.25 * s, (m[1, 2] + m[2, 1]) / s])
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s,
                      (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    return q / np.linalg.norm(q)


def _pointcloud(pts: np.ndarray, frame: str, t: float):
    from sensor_msgs.msg import PointCloud2, PointField

    msg = PointCloud2()
    msg.header = _header(t, frame)
    msg.height = 1
    msg.width = int(pts.shape[0])
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = 12 * msg.width
    msg.data = pts.tobytes()
    msg.is_dense = True
    return msg


class M3RosBridge:
    """Pont état MuJoCo -> ROS 2. Créé par run_sim.py si PAD_ROS2_BRIDGE=1.

    tick(m, d) est appelé à chaque pas physique (thread simulateur) :
    snapshot léger sous verrou + capture caméra cadencée. Un thread ROS
    publie l'état ; un second consomme les captures (depth raycast CPU sur
    une copie de MjData — jamais sur les données live).
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData,
                 scene_path: str = ""):
        self._model = model
        self._cfg = _load_config()
        self._state_rate = float(self._cfg.get("state_pub_rate", 50.0))
        cam_cfg = self._cfg.get("camera", {})
        self._cam_fps = float(cam_cfg.get("fps", 15.0))
        self._depth_max = float(cam_cfg.get("depth_max_m", 10.0))
        color_camera = self._find_camera(
            model, ("d435_color", "head_camera"))
        if color_camera is None:
            raise RuntimeError(
                "caméra couleur absente (attendu d435_color ou head_camera)")
        self._cam_color_id, self._cam_color_name = color_camera
        depth_camera = self._find_camera(model, ("d435_depth",))
        if depth_camera is None:
            self._cam_depth_id = self._cam_color_id
            self._cam_depth_name = self._cam_color_name
        else:
            self._cam_depth_id, self._cam_depth_name = depth_camera
        # Le rig D435 porte ses résolutions dans le MJCF. Les scènes RICO
        # n'en portent pas : elles reprennent alors les résolutions du
        # contrat scanner dans integrated_session.yaml.
        scanner_resolution = self._cfg.get("scanner_camera_resolution", {})
        prefer_config = self._cam_color_name == "head_camera"
        self._rgb_wh = self._camera_resolution(
            model, self._cam_color_id, scanner_resolution.get("rgb"),
            prefer_config=prefer_config)
        self._depth_wh = self._camera_resolution(
            model, self._cam_depth_id, scanner_resolution.get("depth"),
            prefer_config=(self._cam_depth_name == "head_camera"))
        lidar_cfg = self._cfg.get("lidar", {})
        self._lidar_enabled = bool(lidar_cfg.get("enabled", False))
        self._lidar_rays = int(lidar_cfg.get("n_rays", 360))
        self._lidar_rate = float(lidar_cfg.get("rate", 5.0))

        # --- repères / capteurs du modèle
        self._body_pelvis = self._require_body(model, "pelvis")
        self._body_torso = self._require_body(model, "torso_link")
        self._body_d435 = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "d435_mount")
        if self._body_d435 < 0:
            # Compatibilité de frame historique : alias du corps portant la caméra.
            self._body_d435 = int(model.cam_bodyid[self._cam_color_id])
        self._imu_site_id = self._require_site(model, "imu")
        self._imu_sid = self._require_sensor(model, "imu_quat")
        self._gyro_sid = self._require_sensor(model, "imu_gyro")
        self._acc_sid = self._require_sensor(model, "imu_acc")

        # --- joints (hors joint libre)
        self._joint_names, self._joint_qpos_adr, self._joint_dof_adr = [], [], []
        for j in range(model.njnt):
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                continue
            self._joint_names.append(
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j))
            self._joint_qpos_adr.append(int(model.jnt_qposadr[j]))
            self._joint_dof_adr.append(int(model.jnt_dofadr[j]))

        # --- état partagé (snapshot verrouillé ; seules des COPIES passent
        # entre le thread simulateur et le thread ROS, jamais MjData live)
        self._lock = threading.Lock()
        self._snap = {
            "t": 0.0,
            "qpos": np.zeros(model.nq),
            "qvel": np.zeros(model.nv),
            "sensordata": np.zeros(model.nsensordata),
            "xpos": np.zeros((model.nbody, 3)),
            "xquat": np.zeros((model.nbody, 4)),
            "cam_xpos": np.zeros((model.ncam, 3)),
            "cam_xmat": np.zeros((model.ncam, 9)),
            "site_xpos": np.zeros((model.nsite, 3)),
            "site_xmat": np.zeros((model.nsite, 9)),
            "qfrc_actuator": np.zeros(model.nv),
        }
        self._steps = 0
        self._capture_every = max(
            1, int(round((1.0 / self._cam_fps) / model.opt.timestep)))

        # --- raycast depth (buffers préalloués, conventions pipeline_backend)
        self._depth_dirs, self._depth_zfac = _depth_dirs(
            self._depth_wh[0], self._depth_wh[1],
            float(model.cam_fovy[self._cam_depth_id]))
        self._ray_dist = np.zeros(self._depth_dirs.shape[0], dtype=np.float64)
        self._ray_geomid = np.zeros(self._depth_dirs.shape[0], dtype=np.int32)
        self._ray_normal = np.zeros(
            3 * self._depth_dirs.shape[0], dtype=np.float64)
        self._ray_group = np.zeros(mujoco.mjNGROUP, dtype=np.uint8)
        self._ray_group[0] = 1   # collisions robot + géométrie par défaut
        self._ray_group[2] = 1   # sol et obstacles de la scène RPL (group 2)
        self._depth_ray_group = self._depth_ray_group_for_camera(
            self._cam_depth_name, self._ray_group)
        self._multiray_with_normal = None  # signature détectée au 1er appel

        # --- rclpy
        import rclpy
        from rclpy.node import Node
        from tf2_ros import TransformBroadcaster

        # idempotent : le pont M4 peut avoir initialisé le contexte dans le
        # même process run_sim — même pattern que m4_cmd_bridge ; on ne
        # ferme que ce qu'on a ouvert (close()).
        self._we_initialized_rclpy = not rclpy.ok()
        if self._we_initialized_rclpy:
            rclpy.init(args=None)
        self._node = Node("m3_state_publisher")
        n = self._node
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import Imu, JointState, PointCloud2

        self._pub_clock = n.create_publisher(Clock, "/clock", 20)
        self._pub_js = n.create_publisher(JointState, "/joint_states", 20)
        self._pub_imu = n.create_publisher(Imu, "/imu/data", 20)
        from sensor_msgs.msg import CameraInfo, Image

        self._pub_color = n.create_publisher(Image, "/camera/color/image_raw", 5)
        self._pub_depth = n.create_publisher(
            Image, "/camera/depth/image_rect_raw", 5)
        self._pub_color_info = n.create_publisher(
            CameraInfo, "/camera/color/camera_info", 5)
        self._pub_depth_info = n.create_publisher(
            CameraInfo, "/camera/depth/camera_info", 5)
        # M5b : depth NATIVE (repère depth, intrinsics depth) pour diagnostic —
        # /camera/depth/image_rect_raw est la depth ALIGNÉE au repère couleur
        # (équivalent align_depth_to_color du driver RealSense), le contrat
        # attendu par la reconstruction (intrinsics couleur + pose couleur).
        self._pub_native_depth = None
        self._pub_native_depth_info = None
        if self._cfg.get("camera", {}).get("publish_native_depth", True):
            self._pub_native_depth = n.create_publisher(
                Image, "/camera/depth/image_rect_raw_native", 5)
            self._pub_native_depth_info = n.create_publisher(
                CameraInfo, "/camera/depth/camera_info_native", 5)
        from std_msgs.msg import String
        self._pub_loco = n.create_publisher(String, "/g1_pipeline/loco_state", 5)
        self._loco_provider = None  # câblé par run_sim (état contrôleur)
        self._pub_lidar = (
            n.create_publisher(PointCloud2, "/livox/lidar", 5)
            if self._lidar_enabled else None
        )
        self._tf_bc = TransformBroadcaster(n)

        self._q_cap: "queue.Queue[tuple]" = queue.Queue(maxsize=2)
        # pool de copies MjData (recyclées entre le thread simulateur et
        # le thread capture, une seule copie vivante par slot)
        self._dest_pool: "queue.Queue[mujoco.MjData]" = queue.Queue()
        for _ in range(3):
            self._dest_pool.put(mujoco.MjData(model))
        self._stop = threading.Event()
        self._renderer = None  # GL : créé paresseusement (thread simulateur)
        self._stats = {
            "rtf": 0.0, "step_hz": 0.0, "pub_hz": 0.0, "cam_hz": 0.0,
            "depth_ms": 0.0, "t_start": wall_time.time(), "n_frames": 0,
            "n_frames_pub": 0,
        }
        self._thr_ros = threading.Thread(
            target=self._ros_loop, name="m3-ros", daemon=True)
        self._thr_cap = threading.Thread(
            target=self._capture_loop, name="m3-capture", daemon=True)
        self._live_data = data  # copié avant tout usage hors thread simu
        self._thr_ros.start()
        self._thr_cap.start()
        print(
            f"[M3] pont ROS 2 actif : état {self._state_rate:.0f} Hz, "
            f"caméra cible {self._cam_fps:.0f} Hz (1/{self._capture_every} pas), "
            f"caméras {self._cam_color_name}/{self._cam_depth_name}, "
            f"RGB {self._rgb_wh[0]}x{self._rgb_wh[1]}, "
            f"depth {self._depth_wh[0]}x{self._depth_wh[1]}, "
            f"lidar={'ON' if self._lidar_enabled else 'OFF'}", flush=True)

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _find_camera(model, names: tuple[str, ...]) -> tuple[int, str] | None:
        for name in names:
            cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
            if cid >= 0:
                return cid, name
        return None

    @staticmethod
    def _camera_resolution(
        model, cam_id: int, configured, *, prefer_config: bool = False,
    ) -> tuple[int, int]:
        native = tuple(int(v) for v in model.cam_resolution[cam_id])
        if not prefer_config and len(native) == 2 and all(v > 0 for v in native):
            return native
        if configured is not None:
            fallback = tuple(int(v) for v in configured)
            if len(fallback) == 2 and all(v > 0 for v in fallback):
                return fallback
        if len(native) == 2 and all(v > 0 for v in native):
            return native
        raise RuntimeError(
            f"résolution caméra invalide pour "
            f"{mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_id)}")

    @staticmethod
    def _depth_ray_group_for_camera(
        camera_name: str, ray_group: np.ndarray,
    ) -> np.ndarray:
        group = ray_group.copy()
        if camera_name == "head_camera":
            # RICO: robot en groupes 0/1, scène visible/collision en groupes 2/3.
            group[0] = 0
            group[3] = 1
        return group

    @staticmethod
    def _require_body(model, name: str) -> int:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            raise RuntimeError(f"corps '{name}' absent du modèle M3")
        return bid

    @staticmethod
    def _require_site(model, name: str) -> int:
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
        if sid < 0:
            raise RuntimeError(f"site '{name}' absent du modèle M3")
        return sid

    @staticmethod
    def _require_sensor(model, name: str) -> int:
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        if sid < 0:
            raise RuntimeError(f"capteur '{name}' absent du modèle M3")
        return sid

    # -------------------------------------------------- thread simulateur
    def tick(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """À appeler à CHAQUE pas physique (thread simulateur). Coût : copies."""
        with self._lock:
            s = self._snap
            s["t"] = float(data.time)
            s["qpos"][:] = data.qpos
            s["qvel"][:] = data.qvel
            s["sensordata"][:] = data.sensordata
            s["xpos"][:] = data.xpos
            s["xquat"][:] = data.xquat
            s["cam_xpos"][:] = data.cam_xpos
            s["cam_xmat"][:] = data.cam_xmat
            s["site_xpos"][:] = data.site_xpos
            s["site_xmat"][:] = data.site_xmat
            s["qfrc_actuator"][:] = data.qfrc_actuator
        self._steps += 1
        dt_wall = wall_time.time() - self._stats["t_start"]
        if dt_wall > 0:
            self._stats["step_hz"] = self._steps / dt_wall
            self._stats["rtf"] = self._stats["step_hz"] * model.opt.timestep
        if self._steps % self._capture_every == 0:
            self._capture(model, data)

    def _capture(self, model, data) -> None:
        try:
            dcopy = self._dest_pool.get_nowait()
        except queue.Empty:
            return  # 3 captures en vol : on saute cette frame (jamais de blocage)
        mujoco.mj_copyData(dcopy, model, data)
        stamp = float(dcopy.time)
        rgb = self._render_rgb(model, dcopy)
        try:
            self._q_cap.put_nowait((dcopy, rgb, stamp))
            self._stats["n_frames"] += 1
        except queue.Full:
            # file bornée : on abandonne la frame la plus ancienne (jamais
            # de blocage de la physique) ; le buffer est recyclé
            try:
                old = self._q_cap.get_nowait()
                self._dest_pool.put(old[0])
                self._q_cap.put_nowait((dcopy, rgb, stamp))
            except (queue.Empty, queue.Full):
                self._dest_pool.put(dcopy)

    def _render_rgb(self, model, data):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                model, self._rgb_wh[1], self._rgb_wh[0])
        self._renderer.update_scene(data, camera=self._cam_color_id)
        return np.ascontiguousarray(self._renderer.render())

    # -------------------------------------------------- thread ROS (état)
    def _ros_loop(self) -> None:
        period = 1.0 / self._state_rate
        next_t = wall_time.time()
        pub_count, pub_t0 = 0, wall_time.time()
        last_lidar = -1.0
        while not self._stop.is_set():
            next_t += period
            with self._lock:
                t = self._snap["t"]
                js_msg = self._make_joint_states(t)
                tf_msgs = self._make_tf(t)
                imu_msg = self._make_imu(t)
            self._publish_clock(t)
            self._pub_js.publish(js_msg)
            self._tf_bc.sendTransform(tf_msgs)
            self._pub_imu.publish(imu_msg)
            loco_json = self._make_loco_state()
            if loco_json is not None:
                self._pub_loco.publish(loco_json)
            pub_count += 1
            now = wall_time.time()
            if now - pub_t0 >= 5.0:
                self._stats["pub_hz"] = pub_count / (now - pub_t0)
                pub_count, pub_t0 = 0, now
            if (self._lidar_enabled and self._pub_lidar is not None
                    and t - last_lidar >= 1.0 / self._lidar_rate):
                last_lidar = t
                self._publish_lidar(t)
            delay = next_t - wall_time.time()
            if delay > 0:
                wall_time.sleep(delay)
            else:
                next_t = wall_time.time()  # en retard : ne pas rattraper

    def _publish_clock(self, t: float) -> None:
        from rosgraph_msgs.msg import Clock

        self._pub_clock.publish(Clock(clock=_builtin_time(t)))

    def _make_joint_states(self, t: float):
        from sensor_msgs.msg import JointState

        s = self._snap
        msg = JointState()
        msg.header.stamp = _builtin_time(t)
        msg.name = list(self._joint_names)
        msg.position = [float(s["qpos"][a]) for a in self._joint_qpos_adr]
        msg.velocity = [float(s["qvel"][a]) for a in self._joint_dof_adr]
        msg.effort = [float(s["qfrc_actuator"][a]) for a in self._joint_dof_adr]
        return msg

    def _tf_transform(self, t, parent: str, child: str, p_rel, q_rel_wxyz):
        from geometry_msgs.msg import Transform, TransformStamped

        return TransformStamped(
            header=_header(t, parent),
            child_frame_id=child,
            transform=Transform(translation=_vec3(p_rel), rotation=_quat(q_rel_wxyz)),
        )

    def _make_tf(self, t: float):
        s = self._snap
        bp, bt, bd = self._body_pelvis, self._body_torso, self._body_d435
        pelvis_pos = s["xpos"][bp]
        pelvis_q = s["xquat"][bp]  # MuJoCo (w,x,y,z)
        msgs = [self._tf_transform(t, "map", "pelvis", pelvis_pos, pelvis_q)]
        for body_id, frame in ((bt, "torso_link"), (bd, "d435_link")):
            p_rel, q_rel = relative_transform(
                pelvis_pos, pelvis_q, s["xpos"][body_id], s["xquat"][body_id])
            msgs.append(self._tf_transform(t, "pelvis", frame, p_rel, q_rel))
        # torso_link -> imu_link : depuis le site IMU réel du modèle
        p_rel, q_rel = relative_transform(
            s["xpos"][bt], s["xquat"][bt],
            s["site_xpos"][self._imu_site_id],
            _mat9_to_quat_wxyz(s["site_xmat"][self._imu_site_id]))
        msgs.append(self._tf_transform(t, "torso_link", "imu_link", p_rel, q_rel))
        # repères optiques : CONTRAT SCANNER (production, hérité du backend
        # historique g1_scan) — pose COMPLÈTE dans map (translation map-frame,
        # convention optique ROS). Le scanner (scan_manager, reconstruct,
        # operator_ui) lit le transform dont child == camera_color_optical_
        # frame et interprète sa translation comme les coordonnées map de la
        # caméra. d435_link reste publié (pelvis→d435_link) pour l'introspection.
        for cam_id, frame in (
            (self._cam_color_id, "camera_color_optical_frame"),
            (self._cam_depth_id, "camera_depth_optical_frame"),
        ):
            q_opt = quat_mul(
                _mat9_to_quat_wxyz(s["cam_xmat"][cam_id]), OPT_FROM_MJ_WXYZ)
            msgs.append(self._tf_transform(t, "map", frame,
                                           s["cam_xpos"][cam_id], q_opt))
        return msgs

    def _make_imu(self, t: float):
        from sensor_msgs.msg import Imu

        s = self._snap
        msg = Imu()
        msg.header.stamp = _builtin_time(t)
        msg.header.frame_id = "imu_link"
        q = s["sensordata"][self._imu_sid:self._imu_sid + 4]  # framequat (wxyz)
        msg.orientation = _quat(q)
        msg.angular_velocity = _vec3(
            s["sensordata"][self._gyro_sid:self._gyro_sid + 3])
        # L'accéléromètre MuJoCo EXCLUT la gravité (mesure cinématique).
        # Une IMU réelle mesure la force spécifique f = a - g ; à l'arrêt
        # elle lit +9.81 selon z. On réinjecte g : f_site = acc_mj + R^T·(0,0,+9.81).
        q = s["sensordata"][self._imu_sid:self._imu_sid + 4]  # site (wxyz)
        g_up_site = quat_rotate(quat_conj(q), np.array([0.0, 0.0, 9.81]))
        msg.linear_acceleration = _vec3(
            s["sensordata"][self._acc_sid:self._acc_sid + 3] + g_up_site)
        msg.orientation_covariance[0] = -1.0  # covariance non calibrée
        msg.angular_velocity_covariance[0] = -1.0
        msg.linear_acceleration_covariance[0] = -1.0
        return msg

    # ------------------------------------------ thread capture (RGB-D, lidar)
    def _capture_loop(self) -> None:
        while not self._stop.is_set():
            try:
                dcopy, rgb, stamp = self._q_cap.get(timeout=0.5)
            except queue.Empty:
                continue
            t0 = wall_time.time()
            depth = self._render_depth(dcopy)
            self._stats["depth_ms"] = 1e3 * (wall_time.time() - t0)
            self._publish_images(rgb, depth, stamp, dcopy)
            self._stats["n_frames_pub"] += 1
            now = wall_time.time()
            dtw = now - self._stats["t_start"]
            if dtw > 0:
                self._stats["cam_hz"] = self._stats["n_frames_pub"] / dtw
            self._dest_pool.put(dcopy)

    def _render_depth(self, data: mujoco.MjData) -> np.ndarray:
        rot = data.cam_xmat[self._cam_depth_id].reshape(3, 3)
        vec = np.ascontiguousarray((rot @ self._depth_dirs.T).T).reshape(-1)
        kwargs = dict(
            m=self._model, d=data,
            pnt=data.cam_xpos[self._cam_depth_id],
            vec=vec, geomgroup=self._depth_ray_group, flg_static=1,
            bodyexclude=-1, geomid=self._ray_geomid, dist=self._ray_dist,
            nray=self._depth_dirs.shape[0], cutoff=mujoco.mjMAXVAL,
        )
        if self._multiray_with_normal is None:
            try:
                mujoco.mj_multiRay(normal=self._ray_normal, **kwargs)
                self._multiray_with_normal = True
            except TypeError:
                self._multiray_with_normal = False
        elif self._multiray_with_normal:
            mujoco.mj_multiRay(normal=self._ray_normal, **kwargs)
        else:
            mujoco.mj_multiRay(**kwargs)
        depth = self._ray_dist.reshape(
            self._depth_wh[1], self._depth_wh[0]) * self._depth_zfac
        depth[depth < 0] = 0.0  # pas de retour : invalide (0.0)
        depth[depth > self._depth_max] = 0.0
        return depth.astype(np.float32)

    # --------------------------------------- alignement depth -> couleur (M5b)
    def _intrinsics(
        self, cam_id: int, resolution: tuple[int, int],
    ) -> tuple[float, float, float, float]:
        w, h = resolution
        f = (h / 2.0) / math.tan(math.radians(
            float(self._model.cam_fovy[cam_id])) / 2.0)
        return f, f, w / 2.0, h / 2.0

    def _align_depth_to_color(self, depth: np.ndarray, data: mujoco.MjData) -> np.ndarray:
        """Reprojette la depth native (repère depth) dans le repère optique
        couleur (intrinsics couleur) via l'extrinsèque RGB-depth du modèle.
        Équivalent align_depth_to_color du driver RealSense. Le splat garde la
        profondeur minimale (z-buffer). Retour : 1280x720 float32 (0 = invalide).
        """
        fx_d, fy_d, cx_d, cy_d = self._intrinsics(
            self._cam_depth_id, self._depth_wh)
        fx_c, fy_c, cx_c, cy_c = self._intrinsics(
            self._cam_color_id, self._rgb_wh)
        w_c, h_c = self._rgb_wh
        # T_color<-depth : pose du repère optique depth dans le repère optique
        # couleur (deux repères optiques ROS, quaternions wxyz)
        q_d = quat_mul(_mat9_to_quat_wxyz(data.cam_xmat[self._cam_depth_id]),
                       OPT_FROM_MJ_WXYZ)
        q_c = quat_mul(_mat9_to_quat_wxyz(data.cam_xmat[self._cam_color_id]),
                       OPT_FROM_MJ_WXYZ)
        t_cd, q_cd = relative_transform(
            data.cam_xpos[self._cam_color_id], q_c,
            data.cam_xpos[self._cam_depth_id], q_d)
        h_d, w_d = depth.shape
        us, vs = np.meshgrid(np.arange(w_d), np.arange(h_d))
        valid = depth > 0.0
        z = depth[valid]
        u, v = us[valid], vs[valid]
        # points 3D dans le repère optique depth, puis dans le repère couleur
        p = np.stack([(u - cx_d) / fx_d * z, (v - cy_d) / fy_d * z, z], axis=-1)
        pc = quat_rotate(q_cd, p) + t_cd
        front = pc[:, 2] > 1e-6
        pc = pc[front]
        uc = np.rint(fx_c * pc[:, 0] / pc[:, 2] + cx_c).astype(np.int64)
        vc = np.rint(fy_c * pc[:, 1] / pc[:, 2] + cy_c).astype(np.int64)
        inb = (uc >= 1) & (uc < w_c - 1) & (vc >= 1) & (vc < h_c - 1)
        # splat z-buffer (min) : buffer à +inf puis 0 = invalide (un buffer
        # initialisé à 0 resterait à 0 avec np.minimum.at). Splat 3x3 borné :
        # la depth native (848x480) a ~2.3x moins de pixels que le flux
        # couleur (1280x720), un splat point à point laisserait ~50-80% de
        # trous. Équivalent approximatif du remplissage de trous du driver
        # RealSense (dilatation locale, z-depth conservé le long de l'axe
        # optique couleur).
        aligned = np.full((h_c, w_c), np.inf, dtype=np.float32)
        zc = pc[inb, 2].astype(np.float32)
        ub, vb = uc[inb], vc[inb]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                np.minimum.at(aligned, (vb + dy, ub + dx), zc)
        aligned[~np.isfinite(aligned)] = 0.0
        return aligned

    def _publish_images(self, rgb, depth, stamp: float, data: mujoco.MjData) -> None:
        from sensor_msgs.msg import Image

        self._pub_color.publish(Image(
            header=_header(stamp, "camera_color_optical_frame"),
            height=self._rgb_wh[1], width=self._rgb_wh[0],
            encoding="rgb8", is_bigendian=0, step=self._rgb_wh[0] * 3,
            data=rgb.astype(np.uint8).tobytes(),
        ))
        self._pub_color_info.publish(_camera_info(
            self._rgb_wh[0], self._rgb_wh[1],
            float(self._model.cam_fovy[self._cam_color_id]),
            "camera_color_optical_frame", stamp))
        # depth ALIGNÉE au repère couleur (contrat scanner : intrinsics
        # couleur, frame optique couleur, stamps synchronisés) — M5b.
        aligned = self._align_depth_to_color(depth, data)
        self._pub_depth.publish(Image(
            header=_header(stamp, "camera_color_optical_frame"),
            height=self._rgb_wh[1], width=self._rgb_wh[0],
            encoding="32FC1", is_bigendian=0, step=self._rgb_wh[0] * 4,
            data=aligned.tobytes(),
        ))
        self._pub_depth_info.publish(_camera_info(
            self._rgb_wh[0], self._rgb_wh[1],
            float(self._model.cam_fovy[self._cam_color_id]),
            "camera_color_optical_frame", stamp))
        # depth native (diagnostic : repère + intrinsics depth réels du rig)
        if self._pub_native_depth is not None:
            self._pub_native_depth.publish(Image(
                header=_header(stamp, "camera_depth_optical_frame"),
                height=self._depth_wh[1], width=self._depth_wh[0],
                encoding="32FC1", is_bigendian=0, step=self._depth_wh[0] * 4,
                data=depth.tobytes(),
            ))
            self._pub_native_depth_info.publish(_camera_info(
                self._depth_wh[0], self._depth_wh[1],
                float(self._model.cam_fovy[self._cam_depth_id]),
                "camera_depth_optical_frame", stamp))

    def _publish_lidar(self, t: float) -> None:
        # Diagnostique uniquement : anneau horizontal de rayons depuis le
        # repère MID-360 provisoire (= montage d435). PAS une simulation
        # fidèle du motif Livox. Copie de MjData avant usage.
        data_copy = mujoco.MjData(self._model)
        try:
            mujoco.mj_copyData(data_copy, self._model, self._live_data)
            pts = self._lidar_ring(data_copy)
            if pts.size and self._pub_lidar is not None:
                self._pub_lidar.publish(_pointcloud(pts, "mid360_link", t))
        finally:
            del data_copy

    def _lidar_ring(self, data) -> np.ndarray:
        n = self._lidar_rays
        yaw = np.linspace(0, 2 * np.pi, n, endpoint=False)
        dirs = np.stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)], axis=-1)
        origin = data.cam_xpos[self._cam_color_id]
        geomid = np.zeros(n, dtype=np.int32)
        dist = np.zeros(n)
        normal = np.zeros(3 * n)
        try:
            mujoco.mj_multiRay(
                m=self._model, d=data, pnt=origin,
                vec=np.ascontiguousarray(dirs.reshape(-1)),
                geomgroup=self._ray_group, flg_static=1, bodyexclude=-1,
                geomid=geomid, dist=dist, normal=normal, nray=n,
                cutoff=mujoco.mjMAXVAL)
        except TypeError:
            mujoco.mj_multiRay(
                m=self._model, d=data, pnt=origin,
                vec=np.ascontiguousarray(dirs.reshape(-1)),
                geomgroup=self._ray_group, flg_static=1, bodyexclude=-1,
                geomid=geomid, dist=dist, nray=n, cutoff=mujoco.mjMAXVAL)
        hit = (dist > 0) & (dist < 20.0)
        pts = origin + dirs * dist[:, None]
        return pts[hit].astype(np.float32)

    # -------------------------------------------------------------- divers
    def set_loco_provider(self, provider) -> None:
        """M5b : câble un fournisseur d'état locomotion (callable -> dict ou
        None), lu par le thread ROS uniquement (jamais dans la boucle 500 Hz).
        run_sim passe lambda: {"stand": loco.rpl_lane.stand_command,
        "stand_forced": loco._stand_forced, ...}."""
        self._loco_provider = provider

    def _make_loco_state(self) -> "String | None":
        import json as _json
        from std_msgs.msg import String
        if self._loco_provider is None:
            return None
        try:
            state = self._loco_provider()
        except Exception:
            return None
        if not state:
            return None
        # P6.A : champs corps (contacts des deux pieds, attitude, hauteur,
        # gyro, gardien) copiés à 50 Hz par _snapshot_body_state ; absents
        # si le snapshot n'a pas encore tourné -> omis (fail-safe côté gate).
        body_keys = (
            "body_z", "roll", "pitch", "wx", "wy", "wz",
            "ncon_L", "fz_L", "ncon_R", "fz_R", "guardian_active",
        )
        payload = {
            "stand_command": float(state.get("stand_command", 0.0)),
            "stand_forced": bool(state.get("stand_forced", False)),
            "cmd": [float(v) for v in state.get("cmd", (0.0, 0.0, 0.0))],
            "auto_mode": str(state.get("auto_mode", "-")),
            "watchdog": str(state.get("watchdog", "-")),
        }
        for key in body_keys:
            if key in state:
                payload[key] = state[key]
        with self._lock:
            payload["sim_t"] = float(self._snap["t"])
        return String(data=_json.dumps(payload))

    def stats(self) -> dict:
        s = dict(self._stats)
        with self._lock:
            s["sim_time"] = self._snap["t"]
        return s

    def close(self) -> None:
        self._stop.set()
        self._thr_ros.join(timeout=2.0)
        self._thr_cap.join(timeout=2.0)
        if self._renderer is not None:
            self._renderer.close()
        try:
            self._node.destroy_node()
        except Exception:
            pass  # contexte rclpy déjà fermé (ex. pont de commande M4 arrêté avant)
        import rclpy

        if getattr(self, "_we_initialized_rclpy", False):
            try:
                rclpy.shutdown()
            except Exception:
                pass
        print("[M3] pont ROS 2 arrêté.", flush=True)
