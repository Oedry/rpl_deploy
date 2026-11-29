#!/usr/bin/env python3
"""Sonde découverte DDS : publieur+abonné dans deux processus distincts.
Usage : python3 test_dds_discovery.py [topic=probe_ddv]"""
import subprocess
import sys
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

topic = sys.argv[1] if len(sys.argv) > 1 else "probe_dds_m3"

pub_code = (
    "import rclpy, time\n"
    "from rclpy.node import Node\n"
    "from std_msgs.msg import String\n"
    "rclpy.init(); n = Node('m3_probe_pub')\n"
    f"p = n.create_publisher(String, '{topic}', 10)\n"
    "while True: p.publish(String(data='x')); time.sleep(0.2)\n"
)
pub = subprocess.Popen([sys.executable, "-c", pub_code])
try:
    rclpy.init()
    n = Node("m3_probe_sub")
    got = []
    n.create_subscription(String, topic, lambda m: got.append(m.data), 10)
    end = time.time() + 6
    while time.time() < end and not got:
        rclpy.spin_once(n, timeout_sec=0.3)
    print(f"DDS discovery: {len(got)} messages recus")
    sys.exit(0 if got else 1)
finally:
    pub.terminate()
    try:
        rclpy.shutdown()
    except Exception:
        pass
