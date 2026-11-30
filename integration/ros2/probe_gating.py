#!/usr/bin/env python3
"""probe_gating.py — sonde de diagnostic du gating scan_manager (M5c).

Réplique la logique de _wait_for_stable_frames hors scan_manager :
compte images/TF reçues, évalue fenêtre stable (5 images, 0.5 s,
1 cm / 1°) et affiche les raisons d'échec. Usage (conteneur, stack M3
déjà en route) :

    python3 integration/ros2/probe_gating.py [durée_s=20]
"""
import math
import sys
import threading
import time

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image
from tf2_msgs.msg import TFMessage


def yaw_of(rot):
    return math.atan2(2.0 * (rot.w * rot.z + rot.x * rot.y),
                      1.0 - 2.0 * (rot.y * rot.y + rot.z * rot.z))


class Probe(Node):
    def __init__(self):
        super().__init__("gating_probe")
        self.lock = threading.Lock()
        self.images = []           # stamp_ns
        self.pelvis = {}           # stamp_ns -> (x, y, yaw)
        self.camxy = {}
        self.create_subscription(Image, "/camera/color/image_raw",
                                 self.on_img, 20)
        self.create_subscription(TFMessage, "/tf", self.on_tf, 50)

    @staticmethod
    def ns(stamp):
        return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)

    def on_img(self, m):
        with self.lock:
            self.images.append(self.ns(m.header.stamp))

    def on_tf(self, m):
        with self.lock:
            for tr in m.transforms:
                s = self.ns(tr.header.stamp)
                t = tr.transform.translation
                if tr.child_frame_id == "pelvis":
                    self.pelvis[s] = (t.x, t.y, yaw_of(tr.transform.rotation))
                elif tr.child_frame_id == "camera_color_optical_frame":
                    self.camxy[s] = (t.x, t.y)


def nearest(table, stamp, tol=100_000_000):
    best, bestd = None, None
    for s in table:
        d = abs(s - stamp)
        if d <= tol and (bestd is None or d < bestd):
            best, bestd = s, d
    return best


def main():
    dur = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
    rclpy.init()
    p = Probe()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(p)
    threading.Thread(target=ex.spin, daemon=True).start()
    t0 = time.time()
    prev_report = 0
    while time.time() - t0 < dur:
        time.sleep(2)
        with p.lock:
            imgs = sorted(p.images)
            pelvis = dict(p.pelvis)
            camxy = dict(p.camxy)
        # fenêtre : 5 dernières images avec pose
        cands = []
        for s in imgs:
            ps = s if s in pelvis else nearest(pelvis, s)
            cs = s if s in camxy else nearest(camxy, s)
            if ps is not None and cs is not None:
                cands.append((s, pelvis[ps], camxy[cs]))
        win = cands[-5:]
        line = (f"t={time.time()-t0:5.1f}s images={len(imgs)} "
                f"pelvis_tf={len(pelvis)} camxy_tf={len(camxy)} "
                f"cands={len(cands)}")
        if len(win) == 5:
            span = (win[-1][0] - win[0][0]) * 1e-9
            fx, fy, fyaw = win[0][1]
            dpos = max(math.hypot(s[1][0] - fx, s[1][1] - fy) for s in win)
            dyaw = max(abs(s[1][2] - fyaw) for s in win)
            ok = span >= 0.5 and dpos <= 0.01 and dyaw <= math.radians(1)
            line += (f" span={span:.2f}s dpos={dpos*100:.2f}cm "
                     f"dyaw={math.degrees(dyaw):.2f}° STABLE={ok}")
        print(line, flush=True)
    ex.shutdown()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
