#!/usr/bin/env python3
"""m3_probe.py — sonde rapide des flux ROS 2 M3 (usage : scripts/m3_status.sh).

Vérifie la réception réelle (types + cadences) des topics publiés par le pont :
/clock, /joint_states, /tf, /imu/data, /camera/color/image_raw,
/camera/depth/image_rect_raw, /camera/color/camera_info, /camera/depth/camera_info.
Pour une vérification exhaustive (géométrie, reprojection, TF), utiliser
test_m3_verify.py.
"""
import argparse
import collections
import time

import rclpy
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, Imu, JointState
from tf2_msgs.msg import TFMessage

SPECS = [
    ("/clock", Clock),
    ("/joint_states", JointState),
    ("/tf", TFMessage),
    ("/imu/data", Imu),
    ("/camera/color/image_raw", Image),
    ("/camera/depth/image_rect_raw", Image),
    ("/camera/color/camera_info", CameraInfo),
    ("/camera/depth/camera_info", CameraInfo),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=10.0)
    args = ap.parse_args()

    rclpy.init()
    node = Node("m3_probe")
    counts: dict = collections.Counter()
    last_stamp: dict = {}

    def make_cb(topic, typ):
        def cb(msg):
            counts[topic] += 1
            if typ is Clock:
                st = msg.clock.sec + msg.clock.nanosec * 1e-9
            elif typ is TFMessage:
                st = (msg.transforms[0].header.stamp.sec
                      + msg.transforms[0].header.stamp.nanosec * 1e-9) \
                    if msg.transforms else -1.0
            else:
                st = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            last_stamp[topic] = st
        return cb

    for topic, typ in SPECS:
        node.create_subscription(typ, topic, make_cb(topic, typ), 10)

    t0 = time.monotonic()
    while time.monotonic() - t0 < args.seconds:
        rclpy.spin_once(node, timeout_sec=0.1)

    ok = True
    print(f"{'topic':34s} {'msgs':>6s} {'Hz':>7s}  dernier stamp (sim)")
    for topic, _ in SPECS:
        n = counts[topic]
        hz = n / args.seconds
        verdict = "OK" if n > 0 else "ABSENT"
        if n == 0:
            ok = False
        st = last_stamp.get(topic)
        st_s = f"{st:.2f}" if st is not None else "-"
        print(f"{topic:34s} {n:6d} {hz:7.2f}  {st_s}   [{verdict}]")
    print("SONDE:", "OK — tous les flux publiés" if ok else "ÉCHEC — des flux sont absents")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
