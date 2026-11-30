"""V4.9 (lot 5) : lecture de bag bornée en mémoire + relance reconstruction.

Défaut corrigé : le fallback « sans view_event » des bags de zone gardait
TOUTES les frames couleur + profondeur désérialisées AVANT d'appliquer le
stride des keyframes — 1404 frames ≈ 2,9 Go de RAM, OOM kill du conteneur
(SIGKILL = code -9) alors que le MÊME bag se reconstruit très bien quand la
pression mémoire disparaît (preuve : relance du 29/11, 141 keyframes,
succès). La lecture est désormais un flux : seules les keyframes retenues
(stride appliqué PENDANT la lecture) et leur profondeur la plus proche sont
désérialisées. Le chemin à view_event (bags objet) est inchangé.

Le manifeste d'échec zone porte désormais bag_path / zone_file /
relaunch_cmd (lot 5.3 : relancer la reconstruction seule, sans refaire le
scan).
"""
import json
import os

os.environ.setdefault("ROS_DOMAIN_ID", "88")

from builtin_interfaces.msg import Time  # noqa: E402
from geometry_msgs.msg import (  # noqa: E402
    Transform,
    TransformStamped,
    Vector3,
    Quaternion,
)

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from rclpy.serialization import serialize_message  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402

from g1_recon.reconstruct import (  # noqa: E402
    nearest_header_message,
    read_messages,
    stamp_to_ns,
)
from g1_recon.synthetic_scan import create_writer  # noqa: E402

N_FRAMES = 25
BASE_NS = 1_700_000_000_000_000_000
FRAME_PERIOD_NS = 100_000_000
STRIDE = 10


def _stamp(ns):
    return Time(sec=int(ns // 1_000_000_000), nanosec=int(ns % 1_000_000_000))


def _color_frame(i):
    msg = Image()
    msg.header.stamp = _stamp(BASE_NS + i * FRAME_PERIOD_NS)
    msg.header.frame_id = "camera_color_optical_frame"
    msg.height, msg.width, msg.encoding = 8, 8, "rgb8"
    msg.data = bytes(8 * 8 * 3)
    msg.step = 8 * 3
    return msg


def _depth_frame(i):
    msg = Image()
    msg.header.stamp = _stamp(BASE_NS + i * FRAME_PERIOD_NS + 5_000_000)
    msg.header.frame_id = "camera_color_optical_frame"
    msg.height, msg.width, msg.encoding = 8, 8, "32FC1"
    msg.data = np.full(8 * 8, 1.5, dtype=np.float32).tobytes()
    msg.step = 8 * 4
    return msg


def _tf_frame(i):
    t = TransformStamped()
    t.header.stamp = _stamp(BASE_NS + i * FRAME_PERIOD_NS + 5_000_000)
    t.header.frame_id = "map"
    t.child_frame_id = "camera_color_optical_frame"
    t.transform.translation = Vector3(x=float(i) * 0.01, y=0.0, z=1.2)
    t.transform.rotation = Quaternion(w=1.0)
    return TFMessage(transforms=[t])


def _camera_info():
    msg = CameraInfo()
    msg.width, msg.height = 8, 8
    msg.k = [1.0, 0.0, 4.0, 0.0, 1.0, 4.0, 0.0, 0.0, 1.0]
    return msg


@pytest.fixture()
def zone_bag(tmp_path):
    """Bag sans AUCUN view_event (cas qui tuait la reconstruction)."""
    bag = tmp_path / "zone_bag_no_event"
    writer = create_writer(bag)
    for i in range(N_FRAMES):
        ts = BASE_NS + i * FRAME_PERIOD_NS
        writer.write("/camera/color/image_raw",
                     serialize_message(_color_frame(i)), ts)
        writer.write("/camera/depth/image_rect_raw",
                     serialize_message(_depth_frame(i)), ts)
        writer.write("/tf", serialize_message(_tf_frame(i)), ts)
        writer.write("/camera/color/camera_info",
                     serialize_message(_camera_info()), ts)
    del writer
    return bag


def test_no_event_stride_selects_during_read(zone_bag):
    """Le fallback sans event applique le stride PENDANT la lecture :
    seules les keyframes retenues (et leur profondeur) sont désérialisées."""
    messages = read_messages(zone_bag, image_stride=STRIDE)
    expected_ts = [BASE_NS + i * FRAME_PERIOD_NS
                   for i in range(0, N_FRAMES, STRIDE)]
    assert [ts for ts, _ in messages["/camera/color/image_raw"]] == expected_ts
    depths = messages["/camera/depth/image_rect_raw"]
    assert len(depths) == len(expected_ts)
    # association profondeur <-> keyframe inchangée (même nearest result)
    for ts, color in messages["/camera/color/image_raw"]:
        depth, _delta = nearest_header_message(
            depths, stamp_to_ns(color.header.stamp),
            50_000_000, lambda m: m.header.stamp)
        assert depth is not None


def test_no_event_without_stride_keeps_historical_behavior(zone_bag):
    """Sans image_stride (chemin objet historique), toutes les frames sont
    conservées — comportement inchangé."""
    messages = read_messages(zone_bag)
    assert len(messages["/camera/color/image_raw"]) == N_FRAMES
    assert len(messages["/camera/depth/image_rect_raw"]) == N_FRAMES


def test_event_windows_path_unchanged(tmp_path):
    """Bag AVEC view_events : seules les frames des fenêtres sont gardées
    (chemin objet, inchangé par le fix mémoire)."""
    bag = tmp_path / "zone_bag_events"
    writer = create_writer(bag)
    for i in range(N_FRAMES):
        ts = BASE_NS + i * FRAME_PERIOD_NS
        writer.write("/camera/color/image_raw",
                     serialize_message(_color_frame(i)), ts)
        writer.write("/camera/depth/image_rect_raw",
                     serialize_message(_depth_frame(i)), ts)
        writer.write("/tf", serialize_message(_tf_frame(i)), ts)
        writer.write("/camera/color/camera_info",
                     serialize_message(_camera_info()), ts)
    event = {"start_ns": BASE_NS, "end_ns": BASE_NS + 9 * FRAME_PERIOD_NS}
    from rosbag2_py import TopicMetadata
    writer.create_topic(TopicMetadata(
        name="/scan/view_event", type="std_msgs/msg/String",
        serialization_format="cdr"))
    writer.write("/scan/view_event",
                 serialize_message(String(data=json.dumps(event))),
                 BASE_NS + 9 * FRAME_PERIOD_NS)
    del writer
    messages = read_messages(bag)
    assert len(messages["/camera/color/image_raw"]) == 10
    assert len(messages["/camera/depth/image_rect_raw"]) == 10


def test_zone_reconstruct_manifest_has_relaunch_metadata(tmp_path):
    """Lot 5.3 : un échec doit permettre de relancer la reconstruction
    seule — le manifeste porte bag, bag_path, zone_file et relaunch_cmd."""
    from g1_recon.recon_result import write_result
    zone_file = tmp_path / "zone_file.yaml"
    zone_file.write_text("polygon_xy_m: []\n")
    bag_path = tmp_path / "bag"
    fail_dir = tmp_path / "failed_zone_x"
    write_result(fail_dir, "zone", success=False,
                 source="ui_session",
                 error="zone_reconstruct exit -9",
                 meta={"bag": bag_path.name,
                       "bag_path": str(bag_path),
                       "zone_file": str(zone_file),
                       "relaunch_cmd": (
                           "python3 -m g1_recon.zone_reconstruct "
                           f"{bag_path} --zone-file {zone_file} "
                           "--source relance")})
    result = json.loads((fail_dir / "reconstruction_result.json").read_text())
    assert result["success"] is False
    meta = result["meta"]
    assert meta["bag_path"] == str(bag_path)
    assert meta["zone_file"] == str(zone_file)
    assert "g1_recon.zone_reconstruct" in meta["relaunch_cmd"]
    assert str(zone_file) in meta["relaunch_cmd"]
