#!/usr/bin/env python3

"""
ROS 2 sensor bridge for the MuJoCo G1 simulation.

Publishes:
    /g1/mid360/points
    /tf
    /g1/d435i/color/image_raw, /g1/d435i/depth/image_raw,
    /g1/d435i/color/camera_info (si SIM_D435_ENABLE=1)

The simulated MID360 is implemented with MuJoCo ray casting.
The point cloud is expressed in the `mid360_link` frame.

Variables d'environnement :
    SIM_ROS2_SENSORS      1 : active le bridge (lu par run_sim.py)
    SIM_USE_SIM_TIME      1 : stamps = temps simulé (d.time), /clock publiée,
                            cadences en temps simulé (défaut 0 : horloge murale)
    SIM_PUBLISH_ODOM      1 : TF odom -> base_link en vérité terrain (défaut 0)
    SIM_ODOM_NOISE        écart-type (m, rad) du biais odom + dérive (défaut 0)
    SIM_ODOM_SEED         graine du bruit odom (défaut 0)
    SIM_CAM_TF_AT_RENDER  1 : TF d435 publié au stamp exact de l'image (défaut :
                            ON en SIM_USE_SIM_TIME=1, OFF sinon)
    SIM_MID360_TOPIC      topic du nuage (/g1/mid360/points)
    SIM_MID360_RATE       fréquence de publication LiDAR (10.0 Hz)
    SIM_MID360_H_SAMPLES  rayons horizontaux sur 360° (180)
    SIM_MID360_V_SAMPLES  rayons verticaux (48)
    SIM_MID360_V_FOV_MIN  bas du FOV vertical, repère capteur (-7.0 deg)
    SIM_MID360_V_FOV_MAX  haut du FOV vertical, repère capteur (52.0 deg)
    SIM_MID360_MAX_RANGE  portée max des rayons (40.0 m)
    SIM_MID360_DEBUG      1 : logs de rayons de debug
    SIM_MID360_WORKER     1 : publie le LiDAR depuis un thread dédié
                          (défaut) ; 0 : chemin synchrone historique
    SIM_D435_ENABLE       1 : caméra RGB-D simulée
    SIM_D435_RATE         fréquence caméra (10.0 Hz)
    SIM_D435_WIDTH/HEIGHT résolution rendu (640x480)
    SIM_D435_CAM          caméra MuJoCo utilisée (head_camera)

Modèle de concurrence : la publication LiDAR (raycast + TF + DDS) tourne
dans un thread dédié travaillant sur des COPIES PRIVÉES de MjModel/MjData
(la scène statique y est figée, les geoms du robot y sont exclus en
permanence). La boucle physique ne fait que déposer un instantané des
poses sous verrou : aucun accès concurrent à self.m / self.d.
"""

import copy
import math
import os
import threading
import time

import mujoco
import numpy as np


class G1ROS2Sensors:
    def __init__(
        self,
        model,
        data,
        lidar_topic="/g1/mid360/points",
        publish_rate_hz=10.0,
        horizontal_samples=180,
        vertical_samples=48,
        vertical_fov_min_deg=-7.0,
        vertical_fov_max_deg=52.0,
        max_range=40.0,
    ):
        self.m = model
        self.d = data

        # Géoms du robot (sous-arbre de 'pelvis') : à exclure du raycast, le
        # MID360 étant à l'intérieur du maillage du torse (voir
        # _generate_lidar_points).
        self.robot_geom_ids = self._robot_geom_ids()

        self.lidar_topic = lidar_topic
        self.publish_period = 1.0 / publish_rate_hz

        self.horizontal_samples = horizontal_samples
        self.vertical_samples = vertical_samples
        # FOV vertical asymétrique, exprimé dans le repère capteur
        # (gabarit réel du Livox MID360 : -7° (bas) .. +52° (haut)).
        self.vertical_fov_min = math.radians(vertical_fov_min_deg)
        self.vertical_fov_max = math.radians(vertical_fov_max_deg)
        self.max_range = max_range

        self.last_publish_time = 0.0

        # Bruit odom (biais fixe + dérive linéaire) : généré paresseusement au
        # premier publish, graine fixée pour des runs reproductibles.
        self._odom_rng = np.random.default_rng(
            int(os.environ.get("SIM_ODOM_SEED", "0"))
        )
        self._odom_bias = None

        self.ros_ok = False

        # Thread de publication LiDAR (voir _start_lidar_worker).
        self.worker_mode = False

        # ------------------------------------------------------------------
        # Caméra RGB-D simulée (abstraction D435i rendue par une caméra MuJoCo
        # existante, head_camera par défaut). Config via variables
        # d'environnement, lue ici pour ne pas toucher à run_sim.py :
        #   SIM_D435_ENABLE (1), SIM_D435_RATE (10), SIM_D435_WIDTH (640),
        #   SIM_D435_HEIGHT (480), SIM_D435_CAM (head_camera)
        # ------------------------------------------------------------------
        self.cam_enabled = os.environ.get("SIM_D435_ENABLE", "1") == "1"
        self.cam_rate_hz = float(os.environ.get("SIM_D435_RATE", "10.0"))
        self.cam_width = int(os.environ.get("SIM_D435_WIDTH", "640"))
        self.cam_height = int(os.environ.get("SIM_D435_HEIGHT", "480"))
        self.cam_name = os.environ.get("SIM_D435_CAM", "head_camera")
        self.cam_last_time = 0.0
        self.renderer = None
        self.cam_id = -1
        self.cam_ok = False

        # ------------------------------------------------------------------
        # Horloge de simulation (additif, défaut OFF : comportement mural
        # inchangé). SIM_USE_SIM_TIME=1 :
        #   - stamps de TOUS les messages et TF = temps simulé d.time ;
        #   - /clock (rosgraph_msgs/Clock) publiée au rythme LiDAR ;
        #   - cadences caméra/LiDAR gérées en temps simulé (à RTF < 1, la
        #     cadence publie bien `rate` messages par seconde SIMULÉE).
        # ------------------------------------------------------------------
        self.sim_time = os.environ.get("SIM_USE_SIM_TIME", "0") == "1"

        # TF odom -> base_link en vérité terrain (additif, défaut OFF).
        # odom = repère monde MuJoCo ; pose du body 'pelvis'. SIM_ODOM_NOISE
        # ajoute un biais fixe (graine SIM_ODOM_SEED, défaut 0) + une dérive
        # linéaire (voir _odom_transform).
        self.publish_odom = os.environ.get("SIM_PUBLISH_ODOM", "0") == "1"
        self.odom_noise = float(os.environ.get("SIM_ODOM_NOISE", "0"))

        # TF torso_link -> d435_link recalculé depuis le MÊME état que le
        # rendu de l'image (supprime le décalage rendu/TF-lié-instantané-LiDAR
        # quand le robot bouge). Actif par défaut UNIQUEMENT en mode
        # SIM_USE_SIM_TIME=1 (le stamp du TF = stamp de l'image) ; sinon OFF.
        # Le TF LiDAR-rate reste publié (les deux coexistent dans tf2).
        if os.environ.get("SIM_CAM_TF_AT_RENDER", "") != "":
            self.cam_tf_at_render = os.environ.get("SIM_CAM_TF_AT_RENDER") == "1"
        else:
            self.cam_tf_at_render = self.sim_time

        try:
            import rclpy
            from rclpy.node import Node

            from builtin_interfaces.msg import Time as TimeMsg
            from geometry_msgs.msg import TransformStamped
            from sensor_msgs.msg import CameraInfo, Image, PointCloud2
            from sensor_msgs_py import point_cloud2
            from std_msgs.msg import Header
            import tf2_ros

            self.rclpy = rclpy
            self.TransformStamped = TransformStamped
            self.Header = Header
            self.Image = Image
            self.CameraInfo = CameraInfo
            self.point_cloud2 = point_cloud2
            self.TimeMsg = TimeMsg

            if not rclpy.ok():
                rclpy.init()

            self.node = Node("g1_mujoco_sensor_bridge")

            self.cloud_pub = self.node.create_publisher(
                PointCloud2,
                self.lidar_topic,
                10,
            )

            self.tf_broadcaster = tf2_ros.TransformBroadcaster(
                self.node
            )

            # /clock (temps simulé) : publiée seulement en SIM_USE_SIM_TIME=1,
            # au rythme LiDAR (publish_period), depuis update().
            self.clock_pub = None
            if self.sim_time:
                from rosgraph_msgs.msg import Clock
                self.ClockMsg = Clock
                self.clock_pub = self.node.create_publisher(Clock, "/clock", 10)
                print("[ROS2 SENSOR] SIM_USE_SIM_TIME=1 : stamps = temps simulé "
                      "(d.time), /clock publiée à 10 Hz simulées", flush=True)

            # TF odom -> base_link (vérité terrain) : publié au rythme LiDAR,
            # chemin synchrone ET worker (pose dans l'instantané).
            self.odom_pub_ready = False
            if self.publish_odom:
                self.odom_pub_ready = True
                print(f"[ROS2 SENSOR] SIM_PUBLISH_ODOM=1 : TF odom->base_link "
                      f"(vérité terrain, bruit SIM_ODOM_NOISE={self.odom_noise})",
                      flush=True)

            self.ros_ok = True

            print(
                f"[ROS2 SENSOR] MID360 enabled: "
                f"{self.lidar_topic} @ {publish_rate_hz:.1f} Hz",
                flush=True,
            )

            if self.cam_enabled:
                self._init_camera()

            self._start_lidar_worker()

        except Exception as exc:
            print(
                f"[ROS2 SENSOR] ROS 2 unavailable: {exc}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # Camera RGB-D simulée
    # ------------------------------------------------------------------

    def _setup_camera_rendering(self):
        """
        Partie commune caméra sans ROS : résolution de la caméra MuJoCo,
        renderer offscreen, intrinsèques. Retourne True si la caméra est
        exploitable (rendu possible). Utilisée par _init_camera (chemin ROS)
        et init_camera_offline (rendu hors ligne, virtual_camera).
        """
        self.cam_id = mujoco.mj_name2id(
            self.m, mujoco.mjtObj.mjOBJ_CAMERA, self.cam_name
        )
        if self.cam_id < 0:
            if self.m.ncam > 0:
                self.cam_id = 0
                self.cam_name = mujoco.mj_id2name(
                    self.m, mujoco.mjtObj.mjOBJ_CAMERA, 0
                )
                print(
                    f"[ROS2 SENSOR] caméra '{self.cam_name}' absente, "
                    f"fallback sur '{self.cam_name}'",
                    flush=True,
                )
            else:
                print("[ROS2 SENSOR] aucune caméra MuJoCo -> D435i OFF", flush=True)
                self.cam_enabled = False
                return False

        try:
            self.renderer = mujoco.Renderer(
                self.m, height=self.cam_height, width=self.cam_width
            )
        except Exception as exc:
            print(
                f"[ROS2 SENSOR] renderer offscreen indisponible -> D435i OFF ({exc})",
                flush=True,
            )
            self.cam_enabled = False
            return False

        # fx = fy : fovy MuJoCo est le FOV VERTICAL (vérifié via le frustum
        # mjv : frustum_bottom/top = ±near*tan(fovy/2)). Pixels carrés.
        fovy_rad = math.radians(float(self.m.cam_fovy[self.cam_id]))
        fy = (self.cam_height / 2.0) / math.tan(fovy_rad / 2.0)
        self.cam_fx = fy
        self.cam_fy = fy
        self.cam_cx = self.cam_width / 2.0
        self.cam_cy = self.cam_height / 2.0

        # Conventions : MuJoCo caméra = -Z visée, +X droite, +Y haut.
        # Frame optique ROS = Z avant, X droite, Y bas -> rotation fixe
        # diag(1, -1, -1) (π autour de X) entre d435_link et le frame optique.
        self.cam_optical_quat_xyzw = (1.0, 0.0, 0.0, 0.0)
        return True

    def init_camera_offline(self):
        """
        Initialise le rendu RGB-D SANS ROS (aucun publisher, aucun noeud) :
        utilisé par virtual_camera pour le rendu hors ligne. Après succès,
        render_rgbd() est utilisable. Ne modifie pas cam_ok (réservé au
        chemin ROS).
        """
        ok = self._setup_camera_rendering()
        if ok:
            print(
                f"[ROS2 SENSOR] rendu hors ligne prêt : '{self.cam_name}' "
                f"{self.cam_width}x{self.cam_height}, fx=fy={self.cam_fx:.1f}",
                flush=True,
            )
        return ok

    def _init_camera(self):
        """
        Résout la caméra MuJoCo (head_camera par défaut) et crée le renderer
        offscreen. En cas d'indisponibilité GL, la caméra est désactivée sans
        bloquer le MID360.
        """
        if not self._setup_camera_rendering():
            return

        topics = ("/g1/d435i/color/image_raw", "/g1/d435i/depth/image_raw", "/g1/d435i/color/camera_info")
        self.color_pub = self.node.create_publisher(self.Image, topics[0], 10)
        self.depth_pub = self.node.create_publisher(self.Image, topics[1], 10)
        self.cam_info_pub = self.node.create_publisher(self.CameraInfo, topics[2], 10)

        self.cam_ok = True
        print(
            f"[ROS2 SENSOR] D435i simulée: caméra MuJoCo '{self.cam_name}' "
            f"{self.cam_width}x{self.cam_height} @ {self.cam_rate_hz:.1f} Hz, "
            f"fx=fy={fy:.1f} -> {topics[0]}",
            flush=True,
        )

    def _make_image(self, stamp, frame_id, encoding, dtype, array):
        msg = self.Image()
        msg.header.stamp = stamp
        msg.header.frame_id = frame_id
        msg.height, msg.width = array.shape[0], array.shape[1]
        msg.encoding = encoding
        msg.is_bigendian = 0
        msg.step = array.shape[1] * array.itemsize * (
            3 if encoding == "rgb8" else 1
        )
        msg.data = array.astype(dtype).tobytes()
        return msg

    def _make_camera_info(self, stamp):
        info = self.CameraInfo()
        info.header.stamp = stamp
        info.header.frame_id = "d435_color_optical_frame"
        info.width = self.cam_width
        info.height = self.cam_height
        info.distortion_model = "plumb_bob"
        info.d = [0.0, 0.0, 0.0, 0.0, 0.0]
        info.k = [
            self.cam_fx, 0.0, self.cam_cx,
            0.0, self.cam_fy, self.cam_cy,
            0.0, 0.0, 1.0,
        ]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [
            self.cam_fx, 0.0, self.cam_cx, 0.0,
            0.0, self.cam_fy, self.cam_cy, 0.0,
            0.0, 0.0, 1.0, 0.0,
        ]
        return info

    def render_rgbd(self):
        """
        Rendu RGB + profondeur (mètres, float) de l'état courant self.d.
        Public : partagé entre la publication ROS (_publish_camera) et le
        rendu hors ligne (virtual_camera). À appeler depuis le thread
        principal (contexte GL). La profondeur MuJoCo est la distance le long
        de l'axe -Z caméra (z-buffer), pas une distance euclidienne.
        """
        self.renderer.update_scene(self.d, camera=self.cam_id)
        rgb = self.renderer.render()

        self.renderer.enable_depth_rendering()
        depth_m = self.renderer.render()
        self.renderer.disable_depth_rendering()

        return rgb, depth_m

    def _publish_camera(self):
        stamp = self._stamp()

        rgb, depth_m = self.render_rgbd()

        depth_mm = np.clip(depth_m * 1000.0, 0, 65535).astype(np.uint16)

        optical_frame = "d435_color_optical_frame"
        self.color_pub.publish(
            self._make_image(stamp, optical_frame, "rgb8", np.uint8, rgb)
        )
        self.depth_pub.publish(
            self._make_image(stamp, optical_frame, "16UC1", np.uint16, depth_mm)
        )
        self.cam_info_pub.publish(self._make_camera_info(stamp))

        # TF torso_link -> d435_link (+ optique) au stamp de l'image, depuis
        # le MÊME état que le rendu (SIM_CAM_TF_AT_RENDER, actif par défaut en
        # SIM_USE_SIM_TIME=1). Compromis : le TF publié au rythme LiDAR reste
        # émis en parallèle ; tf2 retient le plus récent par paire parent/
        # enfant, et un lookup à l'instant de l'image tombe sur ce TF exact
        # (ou interpole entre les deux s'ils sont proches). En pratique ce TF
        # est PUBLIÉ après l'image de même stamp : un lookup avec timeout 0
        # à ce stamp exact renvoie la pose exacte du rendu.
        if self.cam_tf_at_render:
            torso_id = mujoco.mj_name2id(
                self.m, mujoco.mjtObj.mjOBJ_BODY, "torso_link"
            )
            if torso_id >= 0:
                cam_pos_world = self.d.cam_xpos[self.cam_id]
                cam_R_world = self.d.cam_xmat[self.cam_id].reshape(3, 3)
                torso_pos_world = self.d.xpos[torso_id]
                torso_R_world = self.d.xmat[torso_id].reshape(3, 3)
                R_torso_T = torso_R_world.T
                self.tf_broadcaster.sendTransform(
                    [
                        self._make_transform(
                            "torso_link",
                            "d435_link",
                            R_torso_T @ (cam_pos_world - torso_pos_world),
                            R_torso_T @ cam_R_world,
                            stamp,
                        ),
                        self._make_transform(
                            "d435_link",
                            "d435_color_optical_frame",
                            np.zeros(3),
                            np.diag([1.0, -1.0, -1.0]),
                            stamp,
                        ),
                    ]
                )

    # ------------------------------------------------------------------
    # ROS time
    # ------------------------------------------------------------------

    def _stamp(self, sim_t=None):
        """
        Stamp des messages. SIM_USE_SIM_TIME=0 (défaut) : horloge murale du
        noeud (comportement historique). SIM_USE_SIM_TIME=1 : temps simulé
        d.time (ou sim_t fourni : instantané du worker, jamais self.d depuis
        le thread LiDAR).
        """
        if self.sim_time:
            t = float(self.d.time if sim_t is None else sim_t)
            sec = int(t)
            nanosec = int(round((t - sec) * 1e9))
            if nanosec >= 1_000_000_000:
                sec += 1
                nanosec -= 1_000_000_000
            stamp = self.TimeMsg()
            stamp.sec = sec
            stamp.nanosec = nanosec
            return stamp
        return self.node.get_clock().now().to_msg()

    def _publish_clock(self):
        """Publie /clock au temps simulé courant (appelé au rythme LiDAR)."""
        if self.clock_pub is None:
            return
        msg = self.ClockMsg()
        msg.clock = self._stamp()
        self.clock_pub.publish(msg)

    def _odom_transform(self, base_pos, base_R, stamp, sim_t=None):
        """
        TF odom -> base_link en vérité terrain (odom = repère monde MuJoCo).
        SIM_ODOM_NOISE > 0 ajoute un biais fixe (tiré une fois, graine
        SIM_ODOM_SEED) + une dérive linéaire en temps simulé :
            translation += N(0, noise) + 0.01 * noise * t_sim  (x, y)
            yaw          += N(0, noise)                        (biais fixe)
        Modèle volontairement simple : biais + dérive, pas une marche
        aléatoire (reproductible, facile à raisonner).
        """
        pos = np.asarray(base_pos, dtype=np.float64).copy()
        R = np.asarray(base_R, dtype=np.float64)

        if self.odom_noise > 0.0:
            if self._odom_bias is None:
                self._odom_bias = (
                    self._odom_rng.normal(0.0, self.odom_noise, 2),
                    float(self._odom_rng.normal(0.0, self.odom_noise)),
                )
            t_sim = float(self.d.time if sim_t is None else sim_t)
            pos[0] += self._odom_bias[0][0] + 0.01 * self.odom_noise * t_sim
            pos[1] += self._odom_bias[0][1] + 0.01 * self.odom_noise * t_sim
            yaw = math.atan2(R[1, 0], R[0, 0]) + self._odom_bias[1]
            R = R.copy()
            c, s = math.cos(yaw), math.sin(yaw)
            R[0, 0], R[1, 0] = c, s
            R[0, 1], R[1, 1] = -s, c

        return self._make_transform("odom", "base_link", pos, R, stamp)

    # ------------------------------------------------------------------
    # Quaternion conversion
    # ------------------------------------------------------------------

    @staticmethod
    def _rotation_matrix_to_quaternion_wxyz(R):
        """
        Convert a 3x3 rotation matrix to MuJoCo-style wxyz quaternion.
        """
        q = np.empty(4, dtype=np.float64)
        mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).reshape(9))
        return q

    # ------------------------------------------------------------------
    # TF
    # ------------------------------------------------------------------

    def _publish_tf(self, snap=None, sim_t=None):
        """
        Publish:

            base_link -> torso_link
            torso_link -> mid360_link
            torso_link -> d435_link -> d435_color_optical_frame

        snap : dict optionnel des poses monde (thread LiDAR). Si None, les
        poses sont lues directement dans self.d (chemin synchrone).
        sim_t : temps simulé de l'instantané (worker, SIM_USE_SIM_TIME=1).
        """

        stamp = self._stamp(sim_t)

        base_id = mujoco.mj_name2id(
            self.m,
            mujoco.mjtObj.mjOBJ_BODY,
            "pelvis",
        )

        torso_id = mujoco.mj_name2id(
            self.m,
            mujoco.mjtObj.mjOBJ_BODY,
            "torso_link",
        )

        mid360_id = mujoco.mj_name2id(
            self.m,
            mujoco.mjtObj.mjOBJ_BODY,
            "mid360_link",
        )

        if base_id < 0:
            raise RuntimeError("MuJoCo body 'pelvis' not found")

        if torso_id < 0:
            raise RuntimeError("MuJoCo body 'torso_link' not found")

        if mid360_id < 0:
            raise RuntimeError("MuJoCo body 'mid360_link' not found")

        # --------------------------------------------------------------
        # Poses monde : depuis l'instantané (worker) ou depuis self.d.
        # --------------------------------------------------------------

        if snap is not None:
            base_pos = snap["base_pos"]
            base_R = snap["base_R"]
            torso_pos_world = snap["torso_pos"]
            torso_R_world = snap["torso_R"]
            mid_pos_world = snap["mid_pos"]
            mid_R_world = snap["mid_R"]
            cam_pos_world = snap.get("cam_pos")
            cam_R_world = snap.get("cam_R")
        else:
            base_pos = self.d.xpos[base_id]
            base_R = self.d.xmat[base_id].reshape(3, 3)

            torso_pos_world = self.d.xpos[torso_id]
            torso_R_world = self.d.xmat[torso_id].reshape(3, 3)

            mid_pos_world = self.d.xpos[mid360_id]
            mid_R_world = self.d.xmat[mid360_id].reshape(3, 3)

            if self.cam_ok and self.cam_id >= 0:
                cam_pos_world = self.d.cam_xpos[self.cam_id]
                cam_R_world = self.d.cam_xmat[self.cam_id].reshape(3, 3)
            else:
                cam_pos_world = None
                cam_R_world = None

        # --------------------------------------------------------------
        # base_link -> torso_link
        #
        # We use pelvis as the simulation root.
        # --------------------------------------------------------------

        R_base_T = base_R.T

        torso_pos_rel = R_base_T @ (
            torso_pos_world - base_pos
        )

        torso_R_rel = R_base_T @ torso_R_world

        # --------------------------------------------------------------
        # torso_link -> mid360_link
        # --------------------------------------------------------------

        R_torso_T = torso_R_world.T

        mid_pos_rel = R_torso_T @ (
            mid_pos_world - torso_pos_world
        )

        mid_R_rel = R_torso_T @ mid_R_world

        transforms = []

        # odom -> base_link (vérité terrain, SIM_PUBLISH_ODOM=1) : publié en
        # tête pour que base_link ait un ancêtre fixe dans l'arbre TF.
        if self.odom_pub_ready:
            transforms.append(
                self._odom_transform(
                    base_pos,
                    base_R,
                    stamp,
                    sim_t=sim_t,
                )
            )

        transforms.append(
            self._make_transform(
                "base_link",
                "torso_link",
                torso_pos_rel,
                torso_R_rel,
                stamp,
            )
        )

        transforms.append(
            self._make_transform(
                "torso_link",
                "mid360_link",
                mid_pos_rel,
                mid_R_rel,
                stamp,
            )
        )

        # --------------------------------------------------------------
        # torso_link -> d435_link (pose mécanique de la caméra MuJoCo :
        # -Z visée, +Y haut) puis -> frame optique ROS (π autour de X).
        # --------------------------------------------------------------

        if cam_pos_world is not None:
            cam_pos_rel = R_torso_T @ (cam_pos_world - torso_pos_world)
            cam_R_rel = R_torso_T @ cam_R_world

            transforms.append(
                self._make_transform(
                    "torso_link",
                    "d435_link",
                    cam_pos_rel,
                    cam_R_rel,
                    stamp,
                )
            )

            optical_R = np.diag([1.0, -1.0, -1.0])
            transforms.append(
                self._make_transform(
                    "d435_link",
                    "d435_color_optical_frame",
                    np.zeros(3),
                    optical_R,
                    stamp,
                )
            )

        # --------------------------------------------------------------
        # Instrumentation temporaire (diagnostic projection LiDAR/caméra) :
        # axes monde réels des deux capteurs + hauteurs, throttlée 5 s.
        # --------------------------------------------------------------
        now = time.monotonic()
        if now - getattr(self, "_axes_log_time", 0.0) >= 5.0:
            self._axes_log_time = now
            print(
                "[MID360 AXES WORLD] "
                f"X={np.round(mid_R_world[:, 0], 3)} "
                f"Y={np.round(mid_R_world[:, 1], 3)} "
                f"Z={np.round(mid_R_world[:, 2], 3)}",
                flush=True,
            )
            if cam_R_world is not None:
                cam_R_optical = cam_R_world @ np.diag([1.0, -1.0, -1.0])
                print(
                    "[CAM OPTICAL AXES WORLD] "
                    f"X={np.round(cam_R_optical[:, 0], 3)} "
                    f"Y={np.round(cam_R_optical[:, 1], 3)} "
                    f"Z={np.round(cam_R_optical[:, 2], 3)}",
                    flush=True,
                )
                print(
                    "[SENSOR HEIGHTS] "
                    f"camera_z={float(cam_pos_world[2]):.3f} "
                    f"mid360_z={float(mid_pos_world[2]):.3f}",
                    flush=True,
                )

        self.tf_broadcaster.sendTransform(transforms)

    def _make_transform(
        self,
        parent,
        child,
        position,
        rotation,
        stamp,
    ):
        msg = self.TransformStamped()

        msg.header.stamp = stamp
        msg.header.frame_id = parent
        msg.child_frame_id = child

        msg.transform.translation.x = float(position[0])
        msg.transform.translation.y = float(position[1])
        msg.transform.translation.z = float(position[2])

        q_wxyz = self._rotation_matrix_to_quaternion_wxyz(
            rotation
        )

        # ROS geometry_msgs uses xyzw.
        msg.transform.rotation.x = float(q_wxyz[1])
        msg.transform.rotation.y = float(q_wxyz[2])
        msg.transform.rotation.z = float(q_wxyz[3])
        msg.transform.rotation.w = float(q_wxyz[0])

        return msg

    # ------------------------------------------------------------------
    # LiDAR ray generation
    # ------------------------------------------------------------------

    def _robot_geom_ids(self):
        """
        Ids des geoms appartenant au robot : tous les descendants du corps
        'pelvis'. Retourne un tableau vide si 'pelvis' est absent.
        """
        pelvis_id = mujoco.mj_name2id(
            self.m,
            mujoco.mjtObj.mjOBJ_BODY,
            "pelvis",
        )
        if pelvis_id < 0:
            return np.empty(0, dtype=int)

        robot_bodies = set()
        for b in range(self.m.nbody):
            cur = b
            while cur > 0:
                if cur == pelvis_id:
                    robot_bodies.add(b)
                    break
                cur = int(self.m.body_parentid[cur])

        return np.array(
            [g for g in range(self.m.ngeom) if int(self.m.geom_bodyid[g]) in robot_bodies],
            dtype=int,
        )

    def _generate_lidar_points(self):
        """
        Generate a simulated 3D LiDAR cloud.

        Rays are defined in the local `mid360_link` frame:

            +X = forward
            +Y = left
            +Z = up

        Each ray is intersected with the MuJoCo scene.
        """

        mid360_id = mujoco.mj_name2id(
            self.m,
            mujoco.mjtObj.mjOBJ_BODY,
            "mid360_link",
        )

        if mid360_id < 0:
            raise RuntimeError("MuJoCo body 'mid360_link' not found")

        origin_world = self.d.xpos[mid360_id].copy()
        R_world_sensor = self.d.xmat[mid360_id].reshape(3, 3).copy()

    def _sensor_ray_directions(self):
        """
        Directions des rayons dans le repère capteur (constant pour un FOV
        donné) : calculées une seule fois puis réutilisées à chaque scan.
        """
        if getattr(self, "_dirs_sensor", None) is None:
            # Horizontal 360° sweep.
            yaw = np.linspace(
                -math.pi,
                math.pi,
                self.horizontal_samples,
                endpoint=False,
            )

            # Vertical field of view, asymétrique dans le repère capteur.
            # Le MID360 est monté tête en bas sur le G1 (roll ~π, voir le
            # XML) : le gabarit capteur -7..+52 couvre donc ~-52..+7
            # d'élévation monde, ce qui recouvre le champ de head_camera
            # inclinée vers le bas (axe optique à ~-44°, fovy 58°).
            pitch = np.linspace(
                self.vertical_fov_min,
                self.vertical_fov_max,
                self.vertical_samples,
            )

            # x = cos(pitch) * cos(yaw)
            # y = cos(pitch) * sin(yaw)
            # z = sin(pitch)
            yy, pp = np.meshgrid(yaw, pitch)

            self._dirs_sensor = np.stack(
                [
                    np.cos(pp) * np.cos(yy),
                    np.cos(pp) * np.sin(yy),
                    np.sin(pp),
                ],
                axis=-1,
            ).reshape(-1, 3)
        return self._dirs_sensor

    def _raycast_distances(
        self,
        model,
        data,
        origin_world,
        directions_world,
        directions_sensor=None,
    ):
        """
        mj_multiRay avec exclusion temporaire des geoms du robot (déplacement
        vers le dernier groupe, désactivé dans le masque, le temps du
        raycast). Appelé avec (self.m, self.d) depuis le chemin synchrone,
        ou avec les copies privées du worker depuis le thread LiDAR.
        """
        nrays = directions_world.shape[0]

        # MuJoCo's mj_multiRay needs flattened directions.
        ray_vectors = np.ascontiguousarray(
            directions_world,
            dtype=np.float64,
        ).reshape(-1)

        distances = np.full(
            nrays,
            -1.0,
            dtype=np.float64,
        )

        geom_ids = np.full(
            nrays,
            -1,
            dtype=np.int32,
        )

        geom_group = np.ones(
            mujoco.mjNGROUP,
            dtype=np.uint8,
        )

        # Le MID360 est situe a l'interieur du maillage du torse : sans
        # exclusion, le premier impact de chaque rayon est le robot lui-meme
        # (< 10 cm) et la scene reste invisible. mj_ray ne filtre que par
        # groupe (il ignore contype/conaffinity) : on deplace donc
        # temporairement les geoms du robot vers le dernier groupe, desactive
        # dans le masque, le temps du raycast.
        exclude_group = mujoco.mjNGROUP - 1
        saved_groups = None
        if self.robot_geom_ids.size:
            geom_group[exclude_group] = 0
            saved_groups = model.geom_group[self.robot_geom_ids].copy()
            model.geom_group[self.robot_geom_ids] = exclude_group

        try:
            mujoco.mj_multiRay(
                model,
                data,
                origin_world,
                ray_vectors,
                geom_group,
                True,
                -1,
                geom_ids,
                distances,
                None,
                nrays,
                self.max_range,
            )
        finally:
            if saved_groups is not None:
                model.geom_group[self.robot_geom_ids] = saved_groups

        if os.environ.get("SIM_MID360_DEBUG", "0") == "1":
            dirs = (
                directions_sensor
                if directions_sensor is not None
                else directions_world
            )
            for i in np.where(distances > 0)[0][:3]:
                hit_world = origin_world + directions_world[i] * distances[i]
                print(
                    f"[ROS2 SENSOR][debug] origin={origin_world.round(3)} "
                    f"dir_sensor={dirs[i].round(3)} "
                    f"dist={distances[i]:.3f} hit_world={hit_world.round(3)}",
                    flush=True,
                )

        return distances

    def lidar_points(self):
        """
        Public : nuage LiDAR (points repère capteur, float32) de l'état
        courant, chemin synchrone (pas de thread, pas de ROS). Utilisé par
        virtual_camera pour la carte d'occupation (équivalent
        SIM_MID360_WORKER=0 : raycast direct sur self.m/self.d du thread
        appelant).
        """
        return self._generate_lidar_points()

    def _generate_lidar_points(self):
        """
        Generate a simulated 3D LiDAR cloud.

        Rays are defined in the local `mid360_link` frame:

            +X = forward
            +Y = left
            +Z = up

        Each ray is intersected with the MuJoCo scene.
        """

        mid360_id = mujoco.mj_name2id(
            self.m,
            mujoco.mjtObj.mjOBJ_BODY,
            "mid360_link",
        )

        if mid360_id < 0:
            raise RuntimeError("MuJoCo body 'mid360_link' not found")

        origin_world = self.d.xpos[mid360_id].copy()
        R_world_sensor = self.d.xmat[mid360_id].reshape(3, 3).copy()

        directions_sensor = self._sensor_ray_directions()

        # Sensor -> world.
        directions_world = (
            directions_sensor @ R_world_sensor.T
        )

        distances = self._raycast_distances(
            self.m,
            self.d,
            origin_world,
            directions_world,
            directions_sensor,
        )

        valid = (
            (distances > 0.05)
            & (distances <= self.max_range)
        )

        if not np.any(valid):
            return np.empty((0, 3), dtype=np.float32)

        # Keep points in the sensor frame.
        points_sensor = (
            directions_sensor[valid]
            * distances[valid, None]
        )

        return points_sensor.astype(np.float32)

    # ------------------------------------------------------------------
    # Thread de publication LiDAR
    # ------------------------------------------------------------------

    def _start_lidar_worker(self):
        """
        Démarre le thread de publication LiDAR. Motivation : le raycast
        lui-même est rapide (~2 ms à 180x48) mais le reste du cycle
        (TF x4 + publication DDS + logs) s'exécutait en ligne dans la boucle
        physique à 500 Hz, où un write DDS synchrone peut bloquer sur un
        lecteur lent et où chaque appel paie le GIL face aux threads DDS et
        au viewer. Le worker travaille sur des COPIES PRIVÉES de MjModel /
        MjData : aucun accès concurrent à self.m / self.d. La boucle
        physique ne dépose qu'un instantané des poses (~60 floats) sous
        verrou. Désactivable avec SIM_MID360_WORKER=0 (chemin synchrone
        historique conservé en secours).
        """
        if os.environ.get("SIM_MID360_WORKER", "1") != "1":
            print(
                "[ROS2 SENSOR] worker LiDAR désactivé (SIM_MID360_WORKER=0) "
                "-> publication synchrone dans la boucle physique",
                flush=True,
            )
            return

        try:
            self._base_id = mujoco.mj_name2id(
                self.m, mujoco.mjtObj.mjOBJ_BODY, "pelvis"
            )
            self._torso_id = mujoco.mj_name2id(
                self.m, mujoco.mjtObj.mjOBJ_BODY, "torso_link"
            )
            self._mid360_id = mujoco.mj_name2id(
                self.m, mujoco.mjtObj.mjOBJ_BODY, "mid360_link"
            )
            if min(self._base_id, self._torso_id, self._mid360_id) < 0:
                raise RuntimeError("corps pelvis/torso_link/mid360_link introuvable")

            # Directions de rayons constantes (FOV fixe) : une seule fois.
            self._sensor_ray_directions()

            # Copies privées du worker : la scène statique y est figée
            # (mj_forward une seule fois) et l'exclusion des geoms du robot
            # est refaite à chaque scan dans cette copie, sans jamais toucher
            # au modèle de la simulation. Les ids de bodies/geoms sont
            # conservés par la copie (topologie identique).
            self._m_ray = copy.deepcopy(self.m)
            self._d_ray = mujoco.MjData(self._m_ray)
            mujoco.mj_forward(self._m_ray, self._d_ray)

            self._snap_lock = threading.Lock()
            self._snap = None
            self._scan_event = threading.Event()
            self._stop_event = threading.Event()
            self._worker = threading.Thread(
                target=self._lidar_worker,
                name="mid360-publisher",
                daemon=True,
            )
            self._worker.start()
            self.worker_mode = True

            print(
                f"[ROS2 SENSOR] LiDAR: publication sur thread dédié "
                f"({self.horizontal_samples}x{self.vertical_samples} rayons @ "
                f"{1.0 / self.publish_period:.1f} Hz), boucle physique dégagée",
                flush=True,
            )
        except Exception as exc:
            self.worker_mode = False
            print(
                f"[ROS2 SENSOR] worker LiDAR indisponible -> mode synchrone "
                f"({exc})",
                flush=True,
            )

    def _handoff_snapshot(self):
        """
        Dépose un instantané en lecture seule des poses monde nécessaires au
        TF + raycast (quelques dizaines de floats, copiés hors du modèle) et
        réveille le thread de publication. Appelé depuis la boucle physique :
        coût O(microseconde), jamais bloquant.
        """
        snap = {
            "sim_time": float(self.d.time),
            "base_pos": self.d.xpos[self._base_id].copy(),
            "base_R": self.d.xmat[self._base_id].reshape(3, 3).copy(),
            "torso_pos": self.d.xpos[self._torso_id].copy(),
            "torso_R": self.d.xmat[self._torso_id].reshape(3, 3).copy(),
            "mid_pos": self.d.xpos[self._mid360_id].copy(),
            "mid_R": self.d.xmat[self._mid360_id].reshape(3, 3).copy(),
        }
        if self.cam_ok and self.cam_id >= 0:
            snap["cam_pos"] = self.d.cam_xpos[self.cam_id].copy()
            snap["cam_R"] = self.d.cam_xmat[self.cam_id].reshape(3, 3).copy()

        with self._snap_lock:
            self._snap = snap
        self._scan_event.set()

    def _lidar_worker(self):
        """
        Boucle du thread de publication : attend un instantané, publie le
        nuage + TF, et repart. Latest-wins : si un nouvel instantané arrive
        pendant un scan, il remplace le précédent (pas d'accumulation).
        """
        while not self._stop_event.is_set():
            if not self._scan_event.wait(timeout=0.5):
                continue
            self._scan_event.clear()

            with self._snap_lock:
                snap = self._snap
            if snap is None:
                continue

            t0 = time.monotonic()
            try:
                self._publish_scan(snap)
                self.node.get_logger().info(
                    f"LiDAR scan+publish: {(time.monotonic() - t0) * 1000.0:.1f} ms",
                    throttle_duration_sec=5.0,
                )
            except Exception as exc:
                self.node.get_logger().error(
                    f"LiDAR worker: {exc}", throttle_duration_sec=2.0
                )
                continue

    def _publish_scan(self, snap):
        """Raycast + publication du nuage + TF, depuis le thread worker."""
        # Jamais self.d depuis ce thread : le stamp vient de l'instantané.
        sim_t = snap.get("sim_time")

        directions_sensor = self._dirs_sensor
        directions_world = directions_sensor @ snap["mid_R"].T

        distances = self._raycast_distances(
            self._m_ray,
            self._d_ray,
            snap["mid_pos"],
            directions_world,
            directions_sensor,
        )

        valid = (
            (distances > 0.05)
            & (distances <= self.max_range)
        )
        if np.any(valid):
            points = (
                directions_sensor[valid] * distances[valid, None]
            ).astype(np.float32)
        else:
            points = np.empty((0, 3), dtype=np.float32)

        header = self.Header()
        header.stamp = self._stamp(sim_t)
        header.frame_id = "mid360_link"

        self.cloud_pub.publish(
            self.point_cloud2.create_cloud_xyz32(header, points)
        )

        self._publish_tf(snap, sim_t=sim_t)

        self.node.get_logger().info(
            f"MID360: {len(points)} points",
            throttle_duration_sec=2.0,
        )

    # ------------------------------------------------------------------
    # Public update
    # ------------------------------------------------------------------

    def update(self):
        """
        Called from the MuJoCo simulation loop.

        La caméra RGB-D est publiée ici (contexte GL contraint au thread
        principal). Le LiDAR (raycast + TF + publication DDS) est délégué au
        thread dédié : la boucle physique ne dépose qu'un instantané de
        poses. Si le worker est indisponible (SIM_MID360_WORKER=0 ou échec
        de démarrage), le chemin synchrone historique est utilisé.
        """

        if not self.ros_ok:
            return

        # Horloge de cadence : temps mural (historique) ou temps simulé
        # (SIM_USE_SIM_TIME=1) — les deux sont monotones croissants ici.
        now = float(self.d.time) if self.sim_time else time.monotonic()

        # /clock : publiée au rythme LiDAR (throttle commun ci-dessous) mais
        # AVANT tout autre usage du temps simulé par les consommateurs.
        if self.sim_time and now - self.last_publish_time >= self.publish_period:
            self._publish_clock()

        # Caméra RGB-D à son propre rythme (rendu offscreen coûteux),
        # indépendamment du throttle LiDAR.
        if self.cam_ok and (now - self.cam_last_time) >= (1.0 / self.cam_rate_hz):
            self.cam_last_time = now
            try:
                self._publish_camera()
            except Exception as exc:
                self.node.get_logger().error(
                    f"Camera update failed: {exc}", throttle_duration_sec=2.0
                )

        # TF can be published at every simulation iteration.
        # At 500 Hz this would be excessive, so use the LiDAR rate here.
        if now - self.last_publish_time < self.publish_period:
            return

        self.last_publish_time = now

        if self.worker_mode:
            # Dépôt de l'instantané + réveil du worker : microsecondes,
            # jamais bloquant pour la boucle physique.
            self._handoff_snapshot()
            return

        try:
            self._publish_tf()

            points = self._generate_lidar_points()

            header = self.Header()
            header.stamp = self._stamp()
            header.frame_id = "mid360_link"

            cloud = self.point_cloud2.create_cloud_xyz32(
                header,
                points,
            )

            self.cloud_pub.publish(cloud)

            self.node.get_logger().info(
                f"MID360: {len(points)} points",
                throttle_duration_sec=2.0,
            )

        except Exception as exc:
            self.node.get_logger().error(
                f"Sensor update failed: {exc}"
            )

    def shutdown(self):
        if not self.ros_ok:
            return

        if getattr(self, "worker_mode", False):
            self._stop_event.set()
            self._scan_event.set()
            self._worker.join(timeout=2.0)
            self.worker_mode = False

        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

        self.node.destroy_node()

        if self.rclpy.ok():
            self.rclpy.shutdown()