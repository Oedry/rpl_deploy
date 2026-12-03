"""Sélecteur de keyframes (tâche D) — garde la meilleure image d'une rafale.

Nœud auto-contenu, AUCUNE logique spécifique sim : il lit ses topics dans le
yaml de config (mujoco.yaml / real.yaml, section camera) comme les autres
nœuds, et n'importe rien de deploy_mujoco.

Principe : les images arrivent en rafales (la caméra virtuelle capture N
images rapprochées ; une caméra réelle peut faire de même). Une rafale se
termine quand aucune image couleur n'est reçue depuis `burst_gap_s` secondes.
À la fermeture, l'image de MEILLEURE netteté (variance du Laplacien) de la
rafale est écrite sur disque :

    <export_dir>/keyframes/<session>/kf_XXXX/
        rgb.jpg     — JPEG qualité 92
        depth.png   — profondeur 16 bits (passthrough, mm) sans perte
        meta.json   — id, stamps, camera_info, netteté, pose caméra (TF si
                      disponible au stamp de l'image, sinon null)

export_dir = reconstruction.export_dir (monté /workspace/exports dans le
conteneur g1_reconstruction, donc visible des deux conteneurs).

Paramètres : config_path (comme les autres nœuds), session (id, défaut :
horodatage au lancement), burst_gap_s (défaut 0.5, surcharge la yaml),
min_sharpness (défaut 0.0 : en dessous, le keyframe n'est pas écrit).
"""

import json
import os
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from g1_reconstruction.config import load_yaml_config


class KeyframeSelectorNode(Node):
    def __init__(self):
        super().__init__('keyframe_selector')
        self.declare_parameter('config_path', '/workspace/config/mujoco.yaml')
        self.declare_parameter('session', '')
        self.declare_parameter('burst_gap_s', 0.0)
        self.declare_parameter('min_sharpness', 0.0)

        cfg = load_yaml_config(self.get_parameter('config_path').value)
        cam_cfg = cfg['camera']
        kf_cfg = cfg.get('keyframes') or {}

        self.burst_gap_s = float(
            self.get_parameter('burst_gap_s').value or kf_cfg.get('burst_gap_s', 0.5)
        )
        self.min_sharpness = float(
            self.get_parameter('min_sharpness').value or kf_cfg.get('min_sharpness', 0.0)
        )

        export_dir = kf_cfg.get(
            'export_dir', cfg['reconstruction'].get('export_dir', '/workspace/exports')
        )
        session = self.get_parameter('session').value or time.strftime('%Y%m%d_%H%M%S')
        self.session_dir = os.path.join(export_dir, kf_cfg.get('export_subdir', 'keyframes'), session)
        os.makedirs(self.session_dir, exist_ok=True)

        self.bridge = CvBridge()
        self.kf_index = 0
        self._rafale = []       # dicts {rgb, depth, stamp_sec, camera_info}
        self._derniere_reception = None

        self.info_sub = self.create_subscription(
            CameraInfo, cam_cfg['camera_info_topic'], self._info_callback, 10)
        self.color_sub = self.create_subscription(
            Image, cam_cfg['color_topic'], self._color_callback, qos_profile_sensor_data)
        self.depth_sub = self.create_subscription(
            Image, cam_cfg['depth_topic'], self._depth_callback, qos_profile_sensor_data)

        self._derniere_camera_info = None
        self._derniere_profondeur = None   # (cv2 image uint16, stamp_sec)
        self.timer = self.create_timer(0.1, self._verif_fin_rafale)
        self.get_logger().info(
            f'keyframe_selector : topics {cam_cfg["color_topic"]} / '
            f'{cam_cfg["depth_topic"]}, rafale si silence > {self.burst_gap_s} s, '
            f'export -> {self.session_dir}')

    # ------------------------------------------------------------------ callbacks
    def _info_callback(self, msg: CameraInfo):
        self._derniere_camera_info = {
            'width': int(msg.width), 'height': int(msg.height),
            'distortion_model': msg.distortion_model,
            'd': list(msg.d), 'k': list(msg.k), 'r': list(msg.r), 'p': list(msg.p),
            'stamp_sec': msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
            'frame_id': msg.header.frame_id,
        }

    def _color_callback(self, msg: Image):
        if self._derniere_profondeur is None:
            return  # pas de depth appariée : image ignorée (rafale = paires RGB-D)
        stamp_sec = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        depth_img, depth_stamp = self._derniere_profondeur
        self._derniere_profondeur = None
        try:
            rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')
        except Exception as exc:
            self.get_logger().warn(f'conversion RGB impossible : {exc}')
            return
        self._rafale.append({
            'rgb': rgb,
            'depth': depth_img,
            'stamp_sec': stamp_sec,
            'depth_stamp_sec': depth_stamp,
            'camera_info': self._derniere_camera_info,
        })
        self._derniere_reception = time.monotonic()

    def _depth_callback(self, msg: Image):
        try:
            depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        except Exception as exc:
            self.get_logger().warn(f'conversion depth impossible : {exc}')
            return
        stamp_sec = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self._derniere_profondeur = (depth, stamp_sec)

    # ------------------------------------------------------------------ rafale
    def _verif_fin_rafale(self):
        if not self._rafale or self._derniere_reception is None:
            return
        if time.monotonic() - self._derniere_reception < self.burst_gap_s:
            return  # la rafale continue
        rafale, self._rafale = self._rafale, []
        self._ecrire_meilleure(rafale)

    @staticmethod
    def _nettete(rgb: np.ndarray) -> float:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def _ecrire_meilleure(self, rafale):
        for img in rafale:
            img['sharpness'] = self._nettete(img['rgb'])
        meilleure = max(rafale, key=lambda i: i['sharpness'])
        if meilleure['sharpness'] < self.min_sharpness:
            self.get_logger().info(
                f'rafale de {len(rafale)} images écartée (netteté max '
                f'{meilleure["sharpness"]:.1f} < {self.min_sharpness})')
            return
        kf_dir = os.path.join(self.session_dir, f'kf_{self.kf_index:04d}')
        os.makedirs(kf_dir, exist_ok=True)
        cv2.imwrite(os.path.join(kf_dir, 'rgb.jpg'),
                    cv2.cvtColor(meilleure['rgb'], cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(os.path.join(kf_dir, 'depth.png'),
                    np.ascontiguousarray(meilleure['depth']).astype(np.uint16))
        meta = {
            'id': self.kf_index,
            'frame_id': (meilleure['camera_info'] or {}).get('frame_id', 'INCONNU'),
            'stamp_color_sec': meilleure['stamp_sec'],
            'stamp_depth_sec': meilleure['depth_stamp_sec'],
            'camera_info': meilleure['camera_info'],
            'camera_pose_odom': None,  # pose via TF par le consommateur (rgbd_node a le tf_buffer)
            'sharpness_laplacian_var': meilleure['sharpness'],
            'rafale_taille': len(rafale),
            'depth_encoding': '16UC1 (mm, 0 = invalide)',
        }
        with open(os.path.join(kf_dir, 'meta.json'), 'w') as f:
            json.dump(meta, f, indent=2)
        self.get_logger().info(
            f'keyframe {self.kf_index:04d} écrit (netteté {meilleure["sharpness"]:.1f}, '
            f'rafale de {len(rafale)})')
        self.kf_index += 1


def main(args=None):
    rclpy.init(args=args)
    node = KeyframeSelectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
