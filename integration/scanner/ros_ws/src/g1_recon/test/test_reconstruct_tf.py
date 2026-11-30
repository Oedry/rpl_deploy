import sys

sys.path.insert(0, "/workspace/ros_ws/src/g1_recon")

from geometry_msgs.msg import TransformStamped
from tf2_msgs.msg import TFMessage

from g1_recon.reconstruct import camera_transform, remove_floor_apron


def test_camera_transform_is_selected_when_base_tf_is_first():
    pelvis = TransformStamped()
    pelvis.header.frame_id = "map"
    pelvis.child_frame_id = "pelvis"
    camera = TransformStamped()
    camera.header.frame_id = "map"
    camera.child_frame_id = "camera_color_optical_frame"

    selected = camera_transform(TFMessage(transforms=[pelvis, camera]))
    assert selected.child_frame_id == "camera_color_optical_frame"


def test_floor_apron_cut_removes_slab_but_keeps_object_base():
    import numpy as np
    import open3d as o3d

    body = o3d.geometry.TriangleMesh.create_box(0.2, 0.12, 0.08)
    slab = o3d.geometry.TriangleMesh.create_box(0.6, 0.4, 0.002)
    mesh = body + slab  # floor slab co-planar with the base, wider than the object
    plane_normal = np.array([0.0, 0.0, 1.0])
    plane_d = 0.0

    before = np.asarray(mesh.vertices)
    assert (before[:, 2] < 0.02).sum() > 0  # slab present before the cut

    cleaned = remove_floor_apron(mesh, plane_normal, plane_d)
    after = np.asarray(cleaned.vertices)
    # Every near-floor vertex left must lie inside the body footprint.
    near_floor = after[after[:, 2] < 0.02]
    inside = (
        (near_floor[:, 0] >= -1e-9).all()
        and (near_floor[:, 0] <= 0.2 + 1e-9).all()
        and (near_floor[:, 1] >= -1e-9).all()
        and (near_floor[:, 1] <= 0.12 + 1e-9).all()
    )
    assert inside, near_floor[:, :2].min(0).tolist() + near_floor[:, :2].max(0).tolist()
    # The object body (z >= 2 cm) is fully kept.
    assert (after[:, 2] >= 0.02).sum() == (before[:, 2] >= 0.02).sum()
    # The base of the object (z ~ 0, inside footprint) is kept.
    assert (near_floor[:, 2] < 0.001).sum() > 0
