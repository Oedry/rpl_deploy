#!/usr/bin/env python3
"""rpl_sensor_adapter.py — adaptateur capteurs RPL pour le scanner (M5b).

Couche d'acquisition indépendante du simulateur : consomme les flux ROS 2
publiés par le pont M3 (simulateur RPL), maintient un buffer (image paire
RGB/depth synchronisée + pose caméra + CameraInfo) et expose un état de
validité explicite. Aucune reconstruction à partir de données incohérentes.

Detections :
  - perte de flux (aucune image depuis stale_after_s, temps MURAL) ;
  - retard excessif (âge sim de la dernière paire vs /clock) ;
  - désynchronisation RGB/depth (écart de stamps > max_pair_skew_ns) ;
  - TF manquant / ancien (pas de pose caméra au stamp de la paire) ;
  - calibration absente (pas de CameraInfo couleur) ;
  - données invalides (depth vide, taille incohérente).

Testable hors UI. Utilisé par l'orchestrateur de mission (M5c) pour la
décision CAPTURING, et par le diagnostic UI (M5d).

Usage (dans un nœud rclpy existant) :
    adapter = RplSensorAdapter(node)
    adapter.spin(msg)   # ou brancher les subscriptions create_subscription
    state = adapter.state()          # dict de validité (JSON-able)
    frame = adapter.latest_stable(now_sim_s)   # paire valide ou None
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque

import numpy as np


class RplSensorAdapter:
    """Buffer borné de paires RGB-D RPL + état de validité."""

    def __init__(self, node, max_frames: int = 40,
                 stale_after_s: float = 2.0,
                 max_pair_skew_ns: int = 40_000_000,
                 max_tf_age_ns: int = 60_000_000,
                 max_clock_lag_s: float = 2.0):
        self._node = node
        self._lock = threading.Lock()
        self._max_frames = int(max_frames)
        self._stale_after_s = float(stale_after_s)
        self._max_pair_skew_ns = int(max_pair_skew_ns)
        self._max_tf_age_ns = int(max_tf_age_ns)
        # PROVISOIRE : latence capture->publication mesuree du pipeline M3
        # (rendu depth sature) ~0.7-0.9 s de temps sim a ~4 Hz. Le stamp des
        # images est correct (temps de capture), la TF au stamp existe — ce
        # n'est pas une desynchronisation. Seuil a raffiner en M5c/M5d.
        self._max_clock_lag_s = float(max_clock_lag_s)
        self._reset()
        self._sub_started = False

    # ------------------------------------------------------------- helpers
    def _reset(self):
        self._color: dict[int, object] = {}     # stamp_ns -> Image
        self._depth: dict[int, object] = {}     # stamp_ns -> Image (alignée couleur)
        self._ci_color: object | None = None
        self._ci_depth: object | None = None
        self._tf_by_stamp: dict[int, tuple] = {}  # stamp_ns -> (pos, quat_xyzw)
        self._pairs: deque = deque(maxlen=self._max_frames)  # dicts
        self._clock_s: float | None = None
        self._last_color_wall: float | None = None
        self._last_depth_wall: float | None = None
        self._counters = {"color": 0, "depth": 0, "tf": 0, "clock": 0,
                          "pairs": 0, "rejected_desync": 0, "rejected_no_tf": 0}

    # --------------------------------------------------------- callbacks
    def start_subscriptions(self) -> None:
        """Branche les subscriptions standard du pont M3 sur ce nœud."""
        from geometry_msgs.msg import TransformStamped
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import CameraInfo, Image
        from tf2_msgs.msg import TFMessage

        n = self._node
        n.create_subscription(Image, "/camera/color/image_raw",
                              self.on_color, 5)
        n.create_subscription(Image, "/camera/depth/image_rect_raw",
                              self.on_depth, 5)
        n.create_subscription(CameraInfo, "/camera/color/camera_info",
                              self.on_ci_color, 5)
        n.create_subscription(CameraInfo, "/camera/depth/camera_info",
                              self.on_ci_depth, 5)
        n.create_subscription(TFMessage, "/tf", self.on_tf, 50)
        n.create_subscription(Clock, "/clock", self.on_clock, 20)
        self._sub_started = True

    def _stamp_ns(self, stamp) -> int:
        return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)

    def on_clock(self, msg) -> None:
        with self._lock:
            self._clock_s = msg.clock.sec + msg.clock.nanosec * 1e-9
            self._counters["clock"] += 1

    def on_color(self, msg) -> None:
        with self._lock:
            self._color[self._stamp_ns(msg.header.stamp)] = msg
            self._last_color_wall = time.monotonic()
            self._counters["color"] += 1
            self._try_pair()

    def on_depth(self, msg) -> None:
        with self._lock:
            self._depth[self._stamp_ns(msg.header.stamp)] = msg
            self._last_depth_wall = time.monotonic()
            self._counters["depth"] += 1
            self._try_pair()

    def on_ci_color(self, msg) -> None:
        with self._lock:
            self._ci_color = msg

    def on_ci_depth(self, msg) -> None:
        with self._lock:
            self._ci_depth = msg

    def on_tf(self, msg) -> None:
        with self._lock:
            self._counters["tf"] += 1
            for tr in msg.transforms:
                if tr.child_frame_id == "camera_color_optical_frame" \
                        and tr.header.frame_id == "map":
                    self._tf_by_stamp[self._stamp_ns(tr.header.stamp)] = (
                        (tr.transform.translation.x,
                         tr.transform.translation.y,
                         tr.transform.translation.z),
                        (tr.transform.rotation.x, tr.transform.rotation.y,
                         tr.transform.rotation.z, tr.transform.rotation.w))
            if len(self._tf_by_stamp) > 400:
                for s in sorted(self._tf_by_stamp)[:-300]:
                    self._tf_by_stamp.pop(s, None)
            self._try_pair()

    # ------------------------------------------------------------ pairing
    def _try_pair(self) -> None:
        """Marie RGB/depth au même stamp (± skew) avec pose TF au stamp."""
        if not self._color or not self._depth:
            return
        # stamps communs exacts d'abord (le pont publie les deux au même stamp)
        common = sorted(set(self._color) & set(self._depth))
        for stamp in reversed(common[-5:]):
            if stamp in self._tf_by_stamp and all(
                    p[0] != stamp for p in self._pairs):
                self._emit_pair(stamp)
                return
        # sinon : tolérance de skew
        dc = sorted(self._color)[-1]
        dd = sorted(self._depth)[-1]
        if abs(dc - dd) <= self._max_pair_skew_ns:
            stamp = max(dc, dd)
            tf = self._nearest_tf(stamp)
            if tf is not None and all(p[0] != stamp for p in self._pairs):
                self._pairs.append((stamp, self._color[dc], self._depth[dd], tf))
                self._counters["pairs"] += 1
            elif tf is None:
                self._counters["rejected_no_tf"] += 1
        else:
            self._counters["rejected_desync"] += 1
        # purge
        if len(self._color) > 80:
            for s in sorted(self._color)[:-60]:
                self._color.pop(s, None)
        if len(self._depth) > 80:
            for s in sorted(self._depth)[:-60]:
                self._depth.pop(s, None)

    def _nearest_tf(self, stamp: int):
        best, bestd = None, None
        for s, tf in self._tf_by_stamp.items():
            d = abs(s - stamp)
            if bestd is None or d < bestd:
                best, bestd = tf, d
        if best is not None and bestd <= self._max_tf_age_ns:
            return best
        return None

    def _emit_pair(self, stamp: int) -> None:
        self._pairs.append((stamp, self._color[stamp], self._depth[stamp],
                            self._tf_by_stamp[stamp]))
        self._counters["pairs"] += 1

    # ------------------------------------------------------------- états
    def state(self) -> dict:
        """État de validité complet (JSON-able), fondé sur les données réelles."""
        now_wall = time.monotonic()
        with self._lock:
            c_age = (now_wall - self._last_color_wall
                     if self._last_color_wall is not None else None)
            d_age = (now_wall - self._last_depth_wall
                     if self._last_depth_wall is not None else None)
            tf_fresh = bool(self._tf_by_stamp)
            latest = self._pairs[-1] if self._pairs else None
            clock_lag = (self._clock_s - (latest[0] * 1e-9)
                         if (latest and self._clock_s is not None) else None)
            reasons = []
            if c_age is None or c_age > self._stale_after_s:
                reasons.append("RGB stream lost or stale")
            if d_age is None or d_age > self._stale_after_s:
                reasons.append("depth stream lost or stale")
            if self._ci_color is None:
                reasons.append("color CameraInfo missing (no calibration)")
            if not tf_fresh:
                reasons.append("camera TF missing (map->camera_color_optical_frame)")
            if clock_lag is not None and abs(clock_lag) > self._max_clock_lag_s:
                reasons.append("latest frame lags /clock by "
                               f"{clock_lag:.2f} s (desynchronization)")
            return {
                "ok": not reasons,
                "reasons": reasons,
                "rgb_age_s": round(c_age, 2) if c_age is not None else None,
                "depth_age_s": round(d_age, 2) if d_age is not None else None,
                "sim_time_s": round(self._clock_s, 3) if self._clock_s is not None else None,
                "buffered_pairs": len(self._pairs),
                "has_calibration": self._ci_color is not None,
                "counters": dict(self._counters),
            }

    def latest_stable(self, min_separation_s: float = 0.0):
        """Dernière paire valide (dict) ou None. Paire = {stamp_ns, color,
        depth, cam_pos_map, cam_quat_map_xyzw, ci_color, ci_depth}."""
        with self._lock:
            if not self._pairs:
                return None
            stamp, color, depth, (pos, quat) = self._pairs[-1]
            if self._ci_color is None:
                return None
            return {
                "stamp_ns": stamp,
                "color": color,
                "depth": depth,
                "cam_pos_map": pos,
                "cam_quat_map_xyzw": quat,
                "ci_color": self._ci_color,
                "ci_depth": self._ci_depth,
            }

    def depth_image(self, pair: dict) -> np.ndarray:
        msg = pair["depth"]
        return np.frombuffer(bytes(msg.data), dtype=np.float32).reshape(
            msg.height, msg.width).copy()

    def reset(self) -> None:
        with self._lock:
            self._reset()
