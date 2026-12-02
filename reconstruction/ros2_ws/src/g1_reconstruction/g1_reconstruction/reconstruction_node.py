import os
from datetime import datetime
import numpy as np
import open3d as o3d
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from std_srvs.srv import Trigger

from g1_reconstruction.config import load_yaml_config, pointcloud2_to_xyz_array, xyz_array_to_pointcloud2


class ReconstructionNode(Node):
    def __init__(self):
        super().__init__('reconstruction_node')
        self.declare_parameter('config_path', '/workspace/config/mujoco.yaml')
        cfg = load_yaml_config(self.get_parameter('config_path').value)

        rec_cfg = cfg['reconstruction']
        self.target_frame = rec_cfg['target_frame']
        self.roi_min = np.array(rec_cfg['roi']['min'], dtype=np.float32)
        self.roi_max = np.array(rec_cfg['roi']['max'], dtype=np.float32)
        self.voxel_size = float(rec_cfg['voxel_size'])
        self.nb_neighbors = int(rec_cfg.get('outlier_nb_neighbors', 20))
        self.std_ratio = float(rec_cfg.get('outlier_std_ratio', 2.0))
        self.export_dir = rec_cfg.get('export_dir', '/workspace/exports')
        os.makedirs(self.export_dir, exist_ok=True)

        self.latest_pcd = o3d.geometry.PointCloud()

        self.sub = self.create_subscription(
            PointCloud2, cfg['fusion']['output_topic'], self.cloud_callback, 10
        )
        self.clean_pub = self.create_publisher(PointCloud2, '/reconstruction/clean_points', 10)
        self.export_srv = self.create_service(Trigger, '/reconstruction/export_ply', self.export_service_cb)

        interval = float(rec_cfg.get('auto_export_interval', 0.0))
        if interval > 0.0:
            self.timer = self.create_timer(interval, self.auto_export_cb)

        self.get_logger().info(f'ReconstructionNode ready. ROI: {self.roi_min} -> {self.roi_max}')

    def cloud_callback(self, msg: PointCloud2):
        pts = pointcloud2_to_xyz_array(msg)
        if pts.shape[0] == 0:
            return

        # 1. Filtrage spatial ROI dans base_link
        mask = np.all((pts >= self.roi_min) & (pts <= self.roi_max), axis=1)
        roi_pts = pts[mask]
        if roi_pts.shape[0] < 10:
            return

        # 2. Pipeline Open3D : Voxel Downsample -> Statistical Outlier Removal -> Normals
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(roi_pts)
        pcd = pcd.voxel_down_sample(voxel_size=self.voxel_size)
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=self.nb_neighbors, std_ratio=self.std_ratio)
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=self.voxel_size * 3.0, max_nn=30))

        self.latest_pcd = pcd

        # Publication pour visualisation RViz2
        clean_pts = np.asarray(pcd.points, dtype=np.float32)
        out_msg = xyz_array_to_pointcloud2(clean_pts, self.target_frame, msg.header.stamp)
        self.clean_pub.publish(out_msg)

    def save_ply(self) -> str:
        if len(self.latest_pcd.points) == 0:
            return ''
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filepath = os.path.join(self.export_dir, f'scan_{timestamp}.ply')
        o3d.io.write_point_cloud(filepath, self.latest_pcd)
        return filepath

    def auto_export_cb(self):
        path = self.save_ply()
        if path:
            self.get_logger().info(f'Auto-exported PLY ({len(self.latest_pcd.points)} pts) -> {path}')

    def export_service_cb(self, request, response):
        path = self.save_ply()
        if path:
            response.success = True
            response.message = f'Saved to {path}'
        else:
            response.success = False
            response.message = 'Point cloud is empty.'
        return response


def main(args=None):
    rclpy.init(args=args)
    node = ReconstructionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()