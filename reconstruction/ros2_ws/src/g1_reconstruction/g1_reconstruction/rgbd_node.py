import numpy as np
import open3d as o3d
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo, PointCloud2
from cv_bridge import CvBridge
import message_filters
import tf2_ros
from tf2_sensor_msgs.tf2_sensor_msgs import do_transform_cloud

from g1_reconstruction.config import load_yaml_config, xyz_array_to_pointcloud2


class RgbdAcquisitionNode(Node):
    def __init__(self):
        super().__init__('rgbd_node')
        self.declare_parameter('config_path', '/workspace/config/mujoco.yaml')
        cfg = load_yaml_config(self.get_parameter('config_path').value)

        cam_cfg = cfg['camera']
        self.depth_scale = float(cam_cfg.get('depth_scale', 1000.0))
        self.depth_trunc = float(cam_cfg.get('depth_trunc', 3.0))
        self.target_frame = cfg['reconstruction']['target_frame']

        self.bridge = CvBridge()
        self.intrinsic = None
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.info_sub = self.create_subscription(
            CameraInfo, cam_cfg['camera_info_topic'], self.info_callback, 10
        )

        color_sub = message_filters.Subscriber(self, Image, cam_cfg['color_topic'], qos_profile=qos_profile_sensor_data)
        depth_sub = message_filters.Subscriber(self, Image, cam_cfg['depth_topic'], qos_profile=qos_profile_sensor_data)

        self.ts = message_filters.ApproximateTimeSynchronizer([color_sub, depth_sub], queue_size=10, slop=0.05)
        self.ts.registerCallback(self.rgbd_callback)

        self.pub = self.create_publisher(PointCloud2, '/acquisition/rgbd/points', 10)
        self.get_logger().info('RGB-D acquisition node initialized.')

    def info_callback(self, msg: CameraInfo):
        if self.intrinsic is None:
            self.intrinsic = o3d.camera.PinholeCameraIntrinsic(
                msg.width, msg.height, msg.k[0], msg.k[4], msg.k[2], msg.k[5]
            )
            self.get_logger().info(f'Camera intrinsics received ({msg.width}x{msg.height}).')

    def rgbd_callback(self, color_msg: Image, depth_msg: Image):
        if self.intrinsic is None:
            return

        color_np = self.bridge.imgmsg_to_cv2(color_msg, desired_encoding='rgb8')
        depth_np = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')

        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(color_np),
            o3d.geometry.Image(depth_np),
            depth_scale=self.depth_scale,
            depth_trunc=self.depth_trunc,
            convert_rgb_to_intensity=False,
        )
        pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, self.intrinsic)
        pts = np.asarray(pcd.points, dtype=np.float32)
        if pts.shape[0] == 0:
            return

        cloud_msg = xyz_array_to_pointcloud2(pts, depth_msg.header.frame_id, depth_msg.header.stamp)

        try:
            transform = self.tf_buffer.lookup_transform(
                self.target_frame,
                depth_msg.header.frame_id,
                depth_msg.header.stamp,
                timeout=rclpy.duration.Duration(seconds=0.05),
            )
            transformed_cloud = do_transform_cloud(cloud_msg, transform)
            self.pub.publish(transformed_cloud)
        except Exception as e:
            self.get_logger().warn(f'RGB-D TF failed: {e}', throttle_duration_sec=2.0)


def main(args=None):
    rclpy.init(args=args)
    node = RgbdAcquisitionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()