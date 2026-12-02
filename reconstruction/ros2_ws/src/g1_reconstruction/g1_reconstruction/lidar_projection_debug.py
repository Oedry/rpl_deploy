#!/usr/bin/env python3
"""
Node de debug de projection : superpose les points LiDAR (/g1/mid360/points)
sur l'image RGB (/g1/d435i/color/image_raw) via TF + intrinsics CameraInfo.

Chaîne de projection vérifiée à cette milestone (pas de fusion RGB-D) :

    point (mid360_link)
      -> TF mid360_link -> <image optical frame>
      -> projection pinhole K : u = fx*X/Z + cx, v = fy*Y/Z + cy
      -> points Z <= 0 ou hors image ignorés
      -> /g1/d435i/lidar_overlay (image RGB avec points dessinés en rouge)

Lancé uniquement avec : ros2 launch g1_reconstruction
reconstruction_mujoco.launch.py projection_debug:=true
"""

import cv2
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.time import Time
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_sensor_msgs.tf2_sensor_msgs import do_transform_cloud

import message_filters
import tf2_ros

from cv_bridge import CvBridge


class LidarProjectionDebugNode(Node):
    def __init__(self):
        super().__init__('lidar_projection_debug')
        self.declare_parameter('color_topic', '/g1/d435i/color/image_raw')
        self.declare_parameter('camera_info_topic', '/g1/d435i/color/camera_info')
        self.declare_parameter('points_topic', '/g1/mid360/points')
        self.declare_parameter('overlay_topic', '/g1/d435i/lidar_overlay')

        color_topic = self.get_parameter('color_topic').value
        info_topic = self.get_parameter('camera_info_topic').value
        points_topic = self.get_parameter('points_topic').value
        overlay_topic = self.get_parameter('overlay_topic').value

        self.bridge = CvBridge()
        self.K = None
        self.size = None

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.info_sub = self.create_subscription(
            CameraInfo, info_topic, self.info_callback, 10
        )
        image_sub = message_filters.Subscriber(
            self, Image, color_topic, qos_profile=qos_profile_sensor_data
        )
        points_sub = message_filters.Subscriber(
            self, PointCloud2, points_topic, qos_profile=qos_profile_sensor_data
        )
        self.ts = message_filters.ApproximateTimeSynchronizer(
            [image_sub, points_sub], queue_size=10, slop=0.1
        )
        self.ts.registerCallback(self.callback)

        self.pub = self.create_publisher(Image, overlay_topic, 10)
        self.get_logger().info(
            f'Projection debug: {points_topic} -> {color_topic} -> {overlay_topic}'
        )

    def info_callback(self, msg: CameraInfo):
        if self.K is None:
            self.K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
            self.size = (msg.width, msg.height)
            self.get_logger().info(
                f'Intrinsics reçus: {msg.width}x{msg.height} '
                f'fx={self.K[0, 0]:.1f} fy={self.K[1, 1]:.1f} '
                f'cx={self.K[0, 2]:.1f} cy={self.K[1, 2]:.1f}'
            )

    def callback(self, image_msg: Image, cloud_msg: PointCloud2):
        if self.K is None:
            return

        try:
            transform = self.tf_buffer.lookup_transform(
                image_msg.header.frame_id,
                cloud_msg.header.frame_id,
                Time(),
                timeout=Duration(seconds=0.1),
            )
        except Exception as e:
            self.get_logger().warn(
                f'TF {cloud_msg.header.frame_id} -> '
                f'{image_msg.header.frame_id} échoué: {e}',
                throttle_duration_sec=2.0,
            )
            return

        cloud_t = do_transform_cloud(cloud_msg, transform)
        pts = point_cloud2.read_points(
            cloud_t, field_names=('x', 'y', 'z'), skip_nans=True
        )
        xyz = np.stack(
            [pts['x'], pts['y'], pts['z']], axis=-1
        ).astype(np.float64)
        if xyz.shape[0] == 0:
            return

        fx, fy = self.K[0, 0], self.K[1, 1]
        cx, cy = self.K[0, 2], self.K[1, 2]
        width, height = self.size

        # Instrumentation temporaire : distribution angulaire complète
        # (AVANT le filtre Z > 0), pour valider l'hypothèse FOV vertical.
        # Camera optical frame : Z avant, X droite, Y bas.
        with np.errstate(divide='ignore', invalid='ignore'):
            elev = np.degrees(np.arctan2(-xyz[:, 1], xyz[:, 2]))
            azim = np.degrees(np.arctan2(xyz[:, 0], xyz[:, 2]))
        finite = np.isfinite(elev) & np.isfinite(azim)
        self.get_logger().info(
            f'Angular distribution: '
            f'elev=[{np.nanmin(elev[finite]):.1f}, {np.nanmax(elev[finite]):.1f}] deg, '
            f'azim=[{np.nanmin(azim[finite]):.1f}, {np.nanmax(azim[finite]):.1f}] deg, '
            f'Z>0={int((xyz[:, 2] > 0.0).sum())}/{len(xyz)}, '
            f'vertical_FOV_fraction={np.mean(np.abs(elev[finite]) < 29.0):.3f}, '
            f'horizontal_FOV_fraction={np.mean(np.abs(azim[finite]) < 36.5):.3f}',
            throttle_duration_sec=5.0,
        )

        front = xyz[:, 2] > 0.0
        xyz = xyz[front]
        if xyz.shape[0] == 0:
            return

        self.get_logger().info(
            f'Camera frame: X=[{xyz[:,0].min():.2f}, {xyz[:,0].max():.2f}] '
            f'Y=[{xyz[:,1].min():.2f}, {xyz[:,1].max():.2f}] '
            f'Z=[{xyz[:,2].min():.2f}, {xyz[:,2].max():.2f}]',
            throttle_duration_sec=5.0,
        )

        u = fx * xyz[:, 0] / xyz[:, 2] + cx
        v = fy * xyz[:, 1] / xyz[:, 2] + cy
        inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
        u = u[inside].astype(int)
        v = v[inside].astype(int)

        img = self.bridge.imgmsg_to_cv2(image_msg, desired_encoding='bgr8')
        for ui, vi in zip(u, v):
            cv2.circle(img, (ui, vi), 2, (0, 0, 255), -1)

        self.pub.publish(self.bridge.cv2_to_imgmsg(img, encoding='bgr8'))
        self.get_logger().info(
            f'{len(u)}/{xyz.shape[0]} points projetés dans l\'image',
            throttle_duration_sec=2.0,
        )


def main(args=None):
    rclpy.init(args=args)
    node = LidarProjectionDebugNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
