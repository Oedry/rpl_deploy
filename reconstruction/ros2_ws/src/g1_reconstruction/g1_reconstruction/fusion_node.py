import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
import message_filters

from g1_reconstruction.config import load_yaml_config, pointcloud2_to_xyz_array, xyz_array_to_pointcloud2


class FusionNode(Node):
    def __init__(self):
        super().__init__('fusion_node')
        self.declare_parameter('config_path', '/workspace/config/mujoco.yaml')
        self.declare_parameter('use_rgbd', False)  # False par défaut pour Milestone 1

        cfg = load_yaml_config(self.get_parameter('config_path').value)
        self.use_rgbd = self.get_parameter('use_rgbd').value
        self.target_frame = cfg['reconstruction']['target_frame']
        out_topic = cfg['fusion']['output_topic']
        slop = float(cfg['fusion'].get('sync_slop', 0.05))

        self.pub = self.create_publisher(PointCloud2, out_topic, 10)

        if not self.use_rgbd:
            # Mode Milestone 1 : relais direct du nuage LiDAR transformé
            self.lidar_sub = self.create_subscription(
                PointCloud2, '/acquisition/lidar/points', self.lidar_only_callback, 10
            )
            self.get_logger().info(f'FusionNode running in LIDAR-ONLY mode -> {out_topic}')
        else:
            # Mode complet : synchronisation temporelle LiDAR + RGB-D
            lidar_sub = message_filters.Subscriber(self, PointCloud2, '/acquisition/lidar/points')
            rgbd_sub = message_filters.Subscriber(self, PointCloud2, '/acquisition/rgbd/points')
            self.ts = message_filters.ApproximateTimeSynchronizer([lidar_sub, rgbd_sub], queue_size=10, slop=slop)
            self.ts.registerCallback(self.fused_callback)
            self.get_logger().info(f'FusionNode running in FUSED (LiDAR + RGB-D) mode -> {out_topic}')

    def lidar_only_callback(self, msg: PointCloud2):
        self.pub.publish(msg)

    def fused_callback(self, lidar_msg: PointCloud2, rgbd_msg: PointCloud2):
        pts_lidar = pointcloud2_to_xyz_array(lidar_msg)
        pts_rgbd = pointcloud2_to_xyz_array(rgbd_msg)

        if pts_lidar.shape[0] == 0 and pts_rgbd.shape[0] == 0:
            return

        fused_pts = np.vstack((pts_lidar, pts_rgbd))
        out_msg = xyz_array_to_pointcloud2(fused_pts, self.target_frame, lidar_msg.header.stamp)
        self.pub.publish(out_msg)


def main(args=None):
    rclpy.init(args=args)
    node = FusionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()