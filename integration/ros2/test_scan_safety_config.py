#!/usr/bin/env python3
"""Pure checks for scan.yaml autonomous and capture safety gates."""

import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(
    0, str(REPO / "integration" / "scanner" / "ros_ws" / "src" / "g1_recon"))

from g1_recon.loco_gate import LocoGate  # noqa: E402


def _feed_window(gate, state):
    now_ns = time.monotonic_ns()
    span_s = 0.6
    for index in range(13):
        age_s = span_s * (1.0 - index / 12)
        gate.feed(state, now_ns - int(age_s * 1e9))


def _good_state():
    return {
        "stand_command": 0.0,
        "stand_forced": False,
        "body_z": 0.7448,
        "roll": 0.003,
        "pitch": 0.010,
        "wx": 0.01,
        "wy": 0.02,
        "wz": 0.01,
        "ncon_L": 2,
        "fz_L": 170.0,
        "ncon_R": 4,
        "fz_R": 170.0,
    }


def main() -> int:
    config_path = REPO / "integration" / "scanner" / "config" / "scan.yaml"
    config = yaml.safe_load(config_path.read_text())
    safety = config["safety"]
    enabled = safety.get("block_autonomous_without_stair_guardian", True)
    guardian_active = None
    guardian_blocked = enabled and guardian_active is not True
    assert enabled is False and not guardian_blocked
    print("[PASS] missing guardian does not block the configured autonomous precheck")

    capture_cfg = config["capture_gating"]
    gate = LocoGate(capture_cfg)
    _feed_window(gate, _good_state())
    ok, reasons = gate.evaluate_recent(0.5)
    assert ok, reasons
    print("[PASS] capture gate accepts valid state without guardian_active")

    for field, value, reason in (
        ("stand_command", 1.0, "not STAND"),
        ("roll", 0.021, "roll="),
        ("pitch", 0.036, "pitch="),
    ):
        state = _good_state()
        state[field] = value
        gate = LocoGate(capture_cfg)
        _feed_window(gate, state)
        ok, reasons = gate.evaluate_recent(0.5)
        assert not ok and any(reason in item for item in reasons), reasons
        print(f"[PASS] capture gate still rejects {field}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
