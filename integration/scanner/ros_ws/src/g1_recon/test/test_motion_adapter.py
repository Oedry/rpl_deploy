import math
import sys
import threading
import time

sys.path.insert(0, "/workspace/ros_ws/src/g1_recon")

from g1_recon.cmd_vel_adapter import CmdVelMotionAdapter
from g1_recon.motion_adapter import TeleportMotionAdapter
from g1_recon.scan_route import Pose2, wrap_angle


class FakeMuJoCo:
    def __init__(self):
        self.model = object()
        self.data = object()


def test_teleport_zero_noise_returns_requested_pose():
    adapter = TeleportMotionAdapter(FakeMuJoCo(), 0.0, 0.0)
    assert adapter.go_to((1.2, -0.3, 0.4)) == (1.2, -0.3, 0.4)


def test_teleport_noise_is_bounded():
    adapter = TeleportMotionAdapter(FakeMuJoCo(), 0.02, 3.0, seed=42)
    x, y, yaw = adapter.go_to((1.0, 0.0, 0.0))
    assert abs(x - 1.0) <= 0.02
    assert abs(y) <= 0.02
    assert abs(yaw) <= 0.0523598776


def test_cmd_vel_adapter_reaches_pose_and_sends_zero_on_arrival():
    pose = [0.0, 0.0, 0.0]
    commands = []

    def publish(vx, vy, wz):
        commands.append((vx, vy, wz))
        pose[2] = wrap_angle(pose[2] + wz * 0.05)
        pose[0] += vx * math.cos(pose[2]) * 0.05
        pose[1] += vx * math.sin(pose[2]) * 0.05

    adapter = CmdVelMotionAdapter(
        lambda: tuple(pose),
        publish,
        timeout_s=2.0,
        period_s=0.05,
    )
    reached = adapter.go_to((0.5, 0.0, 0.0))
    assert reached == Pose2(*pose)
    assert commands[-1] == (0.0, 0.0, 0.0)
    assert all(vy == 0.0 for _, vy, _ in commands)


def test_cmd_vel_cancellation_stops_within_two_hundred_milliseconds():
    cancelled = threading.Event()
    commands = []
    set_at = []
    stopped_at = []

    def publish(*command):
        commands.append(command)
        if command == (0.0, 0.0, 0.0) and cancelled.is_set():
            stopped_at.append(time.monotonic())

    adapter = CmdVelMotionAdapter(
        lambda: (0.0, 0.0, 0.0),
        publish,
        cancelled=cancelled.is_set,
        period_s=0.05,
    )

    def cancel_after_short_delay():
        time.sleep(0.08)
        set_at.append(time.monotonic())
        cancelled.set()

    cancel_thread = threading.Thread(target=cancel_after_short_delay)
    cancel_thread.start()
    try:
        try:
            adapter.go_to((1.0, 0.0, 0.0))
        except RuntimeError as error:
            assert "cancelled" in str(error)
        else:
            raise AssertionError("cancelled motion must raise RuntimeError")
    finally:
        cancel_thread.join()
    assert stopped_at
    assert stopped_at[-1] - set_at[0] < 0.2


def test_cmd_vel_timeout_and_fall_are_explicit_and_stop():
    commands = []
    adapter = CmdVelMotionAdapter(
        lambda: (0.0, 0.0, 0.0),
        lambda *command: commands.append(command),
        timeout_s=0.02,
        period_s=0.005,
    )
    try:
        adapter.go_to((1.0, 0.0, 0.0))
    except TimeoutError:
        pass
    else:
        raise AssertionError("a timed out pose must raise TimeoutError")
    assert commands[-1] == (0.0, 0.0, 0.0)

    fallen = CmdVelMotionAdapter(
        lambda: (0.0, 0.0, 0.0),
        lambda *command: commands.append(command),
        fallen=lambda: True,
    )
    try:
        fallen.go_to((1.0, 0.0, 0.0))
    except RuntimeError as error:
        assert "pelvis height" in str(error)
    else:
        raise AssertionError("a fallen robot must abort motion")
    assert commands[-1] == (0.0, 0.0, 0.0)
