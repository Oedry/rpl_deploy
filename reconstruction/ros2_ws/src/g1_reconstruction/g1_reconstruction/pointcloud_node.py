import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
import tf2_ros
from tf2_sensor_msgs.tf2_sensor_msgs import do_transform_cloud

from g1_reconstruction.config import load_yaml_config


class PointCloudAcquisitionNode(Node):
    def __init__(self):
        super().__init__('pointcloud_node')
        self.declare_parameter('config_path', '/workspace/config/mujoco.yaml')
        cfg = load_yaml_config(self.get_parameter('config_path').value)

        self.lidar_topic = cfg['lidar']['topic']
        self.target_frame = cfg['reconstruction']['target_frame']

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.sub = self.create_subscription(
            PointCloud2,
            self.lidar_topic,
            self.lidar_callback,
            qos_profile_sensor_data,
        )
        self.pub = self.create_publisher(PointCloud2, '/acquisition/lidar/points', 10)
        self.get_logger().info(f'Listening LiDAR on {self.lidar_topic} -> TF to {self.target_frame}')

    def lidar_callback(self, msg: PointCloud2):
        source_frame = msg.header.frame_id
        if source_frame == self.target_frame:
            self.pub.publish(msg)
            return

        try:
            transform = self.tf_buffer.lookup_transform(
                self.target_frame,
                source_frame,
                msg.header.stamp,
                timeout=rclpy.duration.Duration(seconds=0.05),
            )
            transformed_cloud = do_transform_cloud(msg, transform)
            self.pub.publish(transformed_cloud)
        except Exception as e:
            self.get_logger().warn(f'TF transform failed ({source_frame} -> {self.target_frame}): {e}', throttle_duration_sec=2.0)


def main(args=None):
    rclpy.init(args=args)
    node = PointCloudAcquisitionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()