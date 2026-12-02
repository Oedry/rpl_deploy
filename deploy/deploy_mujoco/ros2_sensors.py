#!/usr/bin/env python3

"""
ROS 2 sensor bridge for the MuJoCo G1 simulation.

Publishes:
    /g1/mid360/points
    /tf

The simulated MID360 is implemented with MuJoCo ray casting.
The point cloud is expressed in the `mid360_link` frame.
"""

import math
import os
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
        vertical_samples=32,
        vertical_fov_deg=30.0,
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
        self.vertical_fov = math.radians(vertical_fov_deg)
        self.max_range = max_range

        self.last_publish_time = 0.0

        self.ros_ok = False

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

        try:
            import rclpy
            from rclpy.node import Node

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

            self.ros_ok = True

            print(
                f"[ROS2 SENSOR] MID360 enabled: "
                f"{self.lidar_topic} @ {publish_rate_hz:.1f} Hz",
                flush=True,
            )

            if self.cam_enabled:
                self._init_camera()

        except Exception as exc:
            print(
                f"[ROS2 SENSOR] ROS 2 unavailable: {exc}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # Camera RGB-D simulée
    # ------------------------------------------------------------------

    def _init_camera(self):
        """
        Résout la caméra MuJoCo (head_camera par défaut) et crée le renderer
        offscreen. En cas d'indisponibilité GL, la caméra est désactivée sans
        bloquer le MID360.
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
                return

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
            return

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

    def _publish_camera(self):
        stamp = self._stamp()

        self.renderer.update_scene(self.d, camera=self.cam_id)
        rgb = self.renderer.render()

        self.renderer.enable_depth_rendering()
        depth_m = self.renderer.render()
        self.renderer.disable_depth_rendering()

        depth_mm = np.clip(depth_m * 1000.0, 0, 65535).astype(np.uint16)

        optical_frame = "d435_color_optical_frame"
        self.color_pub.publish(
            self._make_image(stamp, optical_frame, "rgb8", np.uint8, rgb)
        )
        self.depth_pub.publish(
            self._make_image(stamp, optical_frame, "16uc1", np.uint16, depth_mm)
        )
        self.cam_info_pub.publish(self._make_camera_info(stamp))

    # ------------------------------------------------------------------
    # ROS time
    # ------------------------------------------------------------------

    def _stamp(self):
        return self.node.get_clock().now().to_msg()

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

    def _publish_tf(self):
        """
        Publish:

            base_link -> torso_link
            torso_link -> mid360_link
        """

        stamp = self._stamp()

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
        # base_link -> torso_link
        #
        # We use pelvis as the simulation root.
        # --------------------------------------------------------------

        base_pos = self.d.xpos[base_id]
        base_R = self.d.xmat[base_id].reshape(3, 3)

        torso_pos_world = self.d.xpos[torso_id]
        torso_R_world = self.d.xmat[torso_id].reshape(3, 3)

        # Relative transform:
        # p_rel = R_base^T * (p_torso - p_base)
        # R_rel = R_base^T * R_torso

        R_base_T = base_R.T

        torso_pos_rel = R_base_T @ (
            torso_pos_world - base_pos
        )

        torso_R_rel = R_base_T @ torso_R_world

        # --------------------------------------------------------------
        # torso_link -> mid360_link
        # --------------------------------------------------------------

        mid_pos_world = self.d.xpos[mid360_id]
        mid_R_world = self.d.xmat[mid360_id].reshape(3, 3)

        R_torso_T = torso_R_world.T

        mid_pos_rel = R_torso_T @ (
            mid_pos_world - torso_pos_world
        )

        mid_R_rel = R_torso_T @ mid_R_world

        transforms = []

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

        if self.cam_ok and self.cam_id >= 0:
            cam_pos_world = self.d.cam_xpos[self.cam_id]
            cam_R_world = self.d.cam_xmat[self.cam_id].reshape(3, 3)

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

        # Horizontal 360° sweep.
        yaw = np.linspace(
            -math.pi,
            math.pi,
            self.horizontal_samples,
            endpoint=False,
        )

        # Vertical field of view.
        pitch = np.linspace(
            -self.vertical_fov / 2.0,
            self.vertical_fov / 2.0,
            self.vertical_samples,
        )

        # --------------------------------------------------------------
        # Build all rays in sensor coordinates.
        #
        # x = cos(pitch) * cos(yaw)
        # y = cos(pitch) * sin(yaw)
        # z = sin(pitch)
        # --------------------------------------------------------------

        yy, pp = np.meshgrid(yaw, pitch)

        directions_sensor = np.stack(
            [
                np.cos(pp) * np.cos(yy),
                np.cos(pp) * np.sin(yy),
                np.sin(pp),
            ],
            axis=-1,
        ).reshape(-1, 3)

        # Sensor -> world.
        directions_world = (
            directions_sensor @ R_world_sensor.T
        )

        nrays = directions_world.shape[0]

        # MuJoCo's mj_multiRay needs flattened directions.
        ray_vectors = np.asarray(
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
            saved_groups = self.m.geom_group[self.robot_geom_ids].copy()
            self.m.geom_group[self.robot_geom_ids] = exclude_group

        try:
            mujoco.mj_multiRay(
                self.m,
                self.d,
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
                self.m.geom_group[self.robot_geom_ids] = saved_groups

        if os.environ.get("SIM_MID360_DEBUG", "0") == "1":
            for i in np.where(distances > 0)[0][:3]:
                hit_world = origin_world + directions_world[i] * distances[i]
                print(
                    f"[ROS2 SENSOR][debug] origin={origin_world.round(3)} "
                    f"dir_sensor={directions_sensor[i].round(3)} "
                    f"dist={distances[i]:.3f} hit_world={hit_world.round(3)}",
                    flush=True,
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
    # Public update
    # ------------------------------------------------------------------

    def update(self):
        """
        Called from the MuJoCo simulation loop.

        ROS publishing is throttled independently from the physics loop.
        """

        if not self.ros_ok:
            return

        now = time.monotonic()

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

        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

        self.node.destroy_node()

        if self.rclpy.ok():
            self.rclpy.shutdown()