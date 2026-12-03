"""Test hors ROS de la logique de sélection de keyframe (tâche D).

Exécution (sans ROS, numpy + opencv requis) :
    python3 -m pytest reconstruction/ros2_ws/src/g1_reconstruction/test_keyframe_selector.py -q

La classe n'est pas instanciable sans rclpy : la logique d'écriture est
testée via un faux `self` (SimpleNamespace) qui expose uniquement ce que
consomme _ecrire_meilleure.
"""

import json
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

cv2 = pytest.importorskip("cv2")

# Stubs ROS minimaux : le module importe rclpy/cv_bridge/sensor_msgs au niveau
# module. On les simule pour tester la logique pure (sélection + écriture)
# sans ROS, comme le reste du dépôt est testé hors ROS.
if "rclpy" not in sys.modules:
    try:
        import rclpy  # noqa: F401
    except ImportError:
        import types
        rclpy_stub = types.ModuleType("rclpy")
        rclpy_stub.init = lambda *a, **k: None
        rclpy_stub.shutdown = lambda *a, **k: None
        rclpy_stub.spin = lambda *a, **k: None
        node_mod = types.ModuleType("rclpy.node")
        class _Node:  # substitut inutilisé : on n'instancie jamais le vrai noeud
            def __init__(self, *a, **k):
                raise RuntimeError("ROS indisponible : tester via faux self")
        node_mod.Node = _Node
        qos_mod = types.ModuleType("rclpy.qos")
        qos_mod.qos_profile_sensor_data = object()
        rclpy_stub.node = node_mod
        rclpy_stub.qos = qos_mod
        sys.modules["rclpy"] = rclpy_stub
        sys.modules["rclpy.node"] = node_mod
        sys.modules["rclpy.qos"] = qos_mod
        cb = types.ModuleType("cv_bridge")
        cb.CvBridge = object
        sys.modules["cv_bridge"] = cb
        sm = types.ModuleType("sensor_msgs")
        sm_msg = types.ModuleType("sensor_msgs.msg")
        sm_msg.CameraInfo = object
        sm_msg.Image = object
        sm_msg.PointCloud2 = object
        sm_msg.PointField = object
        sm.msg = sm_msg
        sys.modules["sensor_msgs"] = sm
        sys.modules["sensor_msgs.msg"] = sm_msg
        std_msgs = types.ModuleType("std_msgs")
        std_msg = types.ModuleType("std_msgs.msg")
        std_msg.Header = object
        std_msgs.msg = std_msg
        sys.modules["std_msgs"] = std_msgs
        sys.modules["std_msgs.msg"] = std_msg

ks = pytest.importorskip("g1_reconstruction.keyframe_selector")


def _faux_node(tmpdir, min_sharpness=0.0):
    log = lambda *a, **k: None  # noqa: E731
    node = SimpleNamespace(
        session_dir=str(tmpdir), kf_index=0, min_sharpness=min_sharpness,
        get_logger=lambda: SimpleNamespace(info=log, warn=log),
        _nettete=ks.KeyframeSelectorNode._nettete,
    )
    node._ecrire_meilleure = lambda rafale: ks.KeyframeSelectorNode._ecrire_meilleure(node, rafale)
    return node


def _img_floue(h=48, w=64):
    return np.full((h, w, 3), 128, dtype=np.uint8)


def _img_nette(h=48, w=64):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[::4, ::4] = 255
    return img


def _rafale():
    return [
        {'rgb': _img_floue(), 'depth': np.full((48, 64), 1500, np.uint16),
         'stamp_sec': 1.0, 'depth_stamp_sec': 1.0, 'camera_info': {'k': [1.0]}},
        {'rgb': _img_nette(), 'depth': np.full((48, 64), 1500, np.uint16),
         'stamp_sec': 2.0, 'depth_stamp_sec': 2.0, 'camera_info': {'k': [1.0]}},
    ]


def test_meilleure_image_de_la_rafale(tmp_path):
    node = _faux_node(tmp_path)
    node._ecrire_meilleure(_rafale())
    meta = json.load(open(os.path.join(tmp_path, 'kf_0000', 'meta.json')))
    # l'image nette (damier) doit gagner
    assert meta['sharpness_laplacian_var'] == node._nettete(_img_nette())
    assert meta['rafale_taille'] == 2
    assert os.path.exists(os.path.join(tmp_path, 'kf_0000', 'rgb.jpg'))
    depth = cv2.imread(os.path.join(tmp_path, 'kf_0000', 'depth.png'),
                       cv2.IMREAD_UNCHANGED)
    assert depth.dtype == np.uint16 and depth.shape == (48, 64)
    assert int(depth[10, 10]) == 1500


def test_seuil_nettegarde_ecarte_rafale(tmp_path):
    node = _faux_node(tmp_path, min_sharpness=1e9)
    node._ecrire_meilleure(_rafale())
    assert not os.path.exists(os.path.join(tmp_path, 'kf_0000'))
    assert node.kf_index == 0


def test_compteur_keyframe_incrementé(tmp_path):
    node = _faux_node(tmp_path)
    node._ecrire_meilleure(_rafale())
    node._ecrire_meilleure(_rafale())
    assert os.path.exists(os.path.join(tmp_path, 'kf_0001', 'meta.json'))
