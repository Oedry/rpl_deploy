#!/usr/bin/env python3
"""Read-only 60 s roll/pitch measurement for a forced, stationary G1 stance."""

import argparse
import json
import math
import statistics
import time


DURATION_S = 60.0
LOCO_TOPIC = "/g1_pipeline/loco_state"
IMU_TOPIC = "/imu/data"
PITCH_LIMIT_RAD = 0.035
ROLL_LIMIT_RAD = 0.02
PITCH_TRANSIENT_RAD = 0.108
READY_STABLE_S = 2.0
READY_CMD_EPS = 0.02


def _nearest_rank(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def _fraction_time_over(samples, value_index: int, threshold: float) -> float:
    duration_ns = 0
    over_ns = 0
    for left, right in zip(samples, samples[1:]):
        interval = right[0] - left[0]
        if interval <= 0:
            continue
        duration_ns += interval
        if abs(left[value_index]) > threshold:
            over_ns += interval
    return over_ns / duration_ns if duration_ns else 0.0


def summarize(samples: list[tuple[int, float, float]]) -> dict:
    if len(samples) < 2:
        raise ValueError("at least two attitude samples are required")
    elapsed_s = (samples[-1][0] - samples[0][0]) / 1e9
    if elapsed_s <= 0:
        raise ValueError("attitude sample timestamps are not increasing")

    intervals_s = [
        (right[0] - left[0]) / 1e9
        for left, right in zip(samples, samples[1:])
        if right[0] > left[0]
    ]
    result = {
        "sample_count": len(samples),
        "sample_span_s": elapsed_s,
        "received_rate_hz": (len(samples) - 1) / elapsed_s,
        "interval_ms_p50": 1000.0 * _nearest_rank(intervals_s, 0.50),
        "interval_ms_p99": 1000.0 * _nearest_rank(intervals_s, 0.99),
    }

    for name, value_index, limit in (
        ("pitch", 2, PITCH_LIMIT_RAD),
        ("roll", 1, ROLL_LIMIT_RAD),
    ):
        absolute = [abs(sample[value_index]) for sample in samples]
        result[name] = {
            "max_abs_rad": max(absolute),
            "p99_abs_rad": _nearest_rank(absolute, 0.99),
            "p50_abs_rad": statistics.median(absolute),
            "fraction_time_abs_over_current_limit": _fraction_time_over(
                samples, value_index, limit),
            "current_limit_rad": limit,
        }

    pitch_product = 1.5 * result["pitch"]["max_abs_rad"]
    proposed = math.ceil(pitch_product * 100.0 - 1e-10) / 100.0
    if pitch_product > 0.06:
        result["pitch_limit_decision"] = {
            "change_allowed": False,
            "reason": "1.5 * max_abs_pitch exceeds 0.06 rad",
            "candidate_rad": proposed,
            "transient_rejection_margin_rad": (
                PITCH_TRANSIENT_RAD - PITCH_LIMIT_RAD),
        }
    elif proposed <= PITCH_LIMIT_RAD:
        result["pitch_limit_decision"] = {
            "change_allowed": False,
            "reason": "candidate does not raise the current limit",
            "candidate_rad": proposed,
            "transient_rejection_margin_rad": (
                PITCH_TRANSIENT_RAD - PITCH_LIMIT_RAD),
        }
    else:
        result["pitch_limit_decision"] = {
            "change_allowed": True,
            "candidate_rad": proposed,
            "transient_rejection_margin_rad": (
                PITCH_TRANSIENT_RAD - proposed),
        }
    return result


def _imu_angles(message) -> tuple[float, float]:
    q = message.orientation
    if message.orientation_covariance[0] == -1.0:
        raise ValueError("IMU orientation is marked unavailable")
    norm = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
    if not math.isfinite(norm) or norm == 0.0:
        raise ValueError("IMU quaternion is invalid")
    x, y, z, w = q.x / norm, q.y / norm, q.z / norm, q.w / norm
    roll = math.atan2(2.0 * (w * x + y * z),
                      1.0 - 2.0 * (x * x + y * y))
    sin_pitch = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    return roll, math.asin(sin_pitch)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure pelvis roll/pitch for 60 s; publishes no commands.")
    parser.add_argument(
        "--confirm-forced-stand",
        action="store_true",
        help=("required only if /g1_pipeline/loco_state is unavailable and "
              "the script must use /imu/data"))
    args = parser.parse_args()

    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import (
            DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy)
        from sensor_msgs.msg import Imu
        from std_msgs.msg import String
    except ImportError as error:
        print(f"ROS 2 Python dependencies unavailable: {error}")
        return 2

    class AttitudeReader(Node):
        def __init__(self):
            super().__init__("g1_attitude_measurement")
            qos = QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=1000,
                reliability=ReliabilityPolicy.BEST_EFFORT,
                durability=DurabilityPolicy.VOLATILE,
            )
            self.source = None
            self.samples = []
            self.loco_seen = False
            self.latest_imu = None
            self.ready_since = None
            self.stance_lost = False
            self.invalid_loco = 0
            self.invalid_imu = 0
            self.create_subscription(String, LOCO_TOPIC, self._on_loco, qos)
            self.create_subscription(Imu, IMU_TOPIC, self._on_imu, qos)

        @staticmethod
        def _loco_values(message):
            state = json.loads(message.data)
            roll = float(state["roll"])
            pitch = float(state["pitch"])
            if not math.isfinite(roll) or not math.isfinite(pitch):
                raise ValueError("non-finite roll/pitch")
            command = [float(value) for value in state["cmd"]]
            ready = (
                state.get("stand_forced") is True
                and float(state["stand_command"]) == 0.0
                and len(command) == 3
                and all(abs(value) <= READY_CMD_EPS for value in command)
            )
            return roll, pitch, ready

        def _on_loco(self, message):
            self.loco_seen = True
            try:
                roll, pitch, ready = self._loco_values(message)
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                self.invalid_loco += 1
                ready = False
                roll = pitch = None

            now_ns = time.monotonic_ns()
            if ready:
                if self.ready_since is None:
                    self.ready_since = now_ns
            else:
                self.ready_since = None
                if self.source in ("loco_state", "imu"):
                    self.stance_lost = True

            if (self.source == "loco_state" and ready
                    and roll is not None and pitch is not None):
                self.samples.append((now_ns, roll, pitch))

        def _on_imu(self, message):
            try:
                roll, pitch = _imu_angles(message)
            except ValueError:
                self.invalid_imu += 1
                return
            now_ns = time.monotonic_ns()
            self.latest_imu = (now_ns, roll, pitch)
            if self.source == "imu":
                self.samples.append((now_ns, roll, pitch))

        def forced_stance_ready(self) -> bool:
            return (
                self.ready_since is not None
                and (time.monotonic_ns() - self.ready_since) / 1e9
                >= READY_STABLE_S
            )

    rclpy.init()
    node = AttitudeReader()
    try:
        probe_deadline = time.monotonic() + 5.0
        while (time.monotonic() < probe_deadline
               and not node.loco_seen):
            rclpy.spin_once(node, timeout_sec=0.1)

        if node.loco_seen:
            ready_deadline = time.monotonic() + 120.0
            while not node.forced_stance_ready():
                if time.monotonic() >= ready_deadline:
                    print(
                        "No verified forced, stationary stance on "
                        f"{LOCO_TOPIC}; measurement not started.")
                    return 2
                rclpy.spin_once(node, timeout_sec=0.1)
            node.source = "loco_state"
            source_name = LOCO_TOPIC
            stance_verification = "loco_state: stand_forced, STAND, cmd near zero"
        elif node.latest_imu is not None:
            if not args.confirm_forced_stand:
                print(
                    f"{LOCO_TOPIC} unavailable. IMU-only measurement requires "
                    "--confirm-forced-stand; no measurement started.")
                return 2
            node.source = "imu"
            source_name = IMU_TOPIC
            stance_verification = (
                "operator confirmed; forced stance is not observable from IMU")
        else:
            print(
                f"No attitude samples received from {LOCO_TOPIC} or {IMU_TOPIC}.")
            return 2

        start_ns = time.monotonic_ns()
        deadline = time.monotonic() + DURATION_S
        print(
            f"Measuring {source_name} for {DURATION_S:.0f} s; "
            "read-only, no movement commands are published.")
        while time.monotonic() < deadline and not node.stance_lost:
            rclpy.spin_once(
                node, timeout_sec=min(0.1, max(0.0, deadline - time.monotonic())))

        if node.stance_lost:
            print("Forced stationary stance was lost; measurement rejected.")
            return 2
        if len(node.samples) < 2:
            print(
                f"Only {len(node.samples)} usable samples received from "
                f"{source_name}; measurement rejected.")
            return 2

        report = summarize(node.samples)
        report.update({
            "source": source_name,
            "requested_duration_s": DURATION_S,
            "measurement_wall_s": (time.monotonic_ns() - start_ns) / 1e9,
            "stance_verification": stance_verification,
            "invalid_loco_messages": node.invalid_loco,
            "invalid_imu_messages": node.invalid_imu,
        })
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
