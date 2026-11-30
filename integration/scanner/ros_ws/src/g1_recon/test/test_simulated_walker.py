import sys

sys.path.insert(0, "/workspace/ros_ws/src/g1_recon")

from g1_recon.simulated_walker import SimulatedWalker, WalkerConfig


def test_command_latency_and_acceleration_limit():
    walker = SimulatedWalker(
        (0.0, 0.0, 0.0),
        WalkerConfig(
            velocity_noise_fraction=0.0,
            yaw_drift_deg_s=0.0,
        ),
    )
    walker.command(0.0, 0.3, 0.0)

    before_latency = walker.step(0.05, 0.05)
    assert before_latency == (0.0, 0.0, 0.0)

    after_latency = walker.step(0.1, 0.1)
    assert abs(after_latency[0] - 0.008) < 1e-12
    assert after_latency[1] == 0.0
    assert after_latency[2] == 0.0


def test_watchdog_stops_after_command_loss():
    walker = SimulatedWalker(
        (0.0, 0.0, 0.0),
        WalkerConfig(
            velocity_noise_fraction=0.0,
            yaw_drift_deg_s=0.0,
        ),
    )
    walker.command(0.0, 0.3, 0.0)
    moving = walker.step(0.1, 0.1)
    assert moving[0] > 0.0

    stopped = walker.step(0.6, 0.1)
    assert walker.linear_speed == 0.0
    assert stopped[0] == moving[0]


def test_watchdog_forces_zero_at_its_deadline():
    walker = SimulatedWalker(
        (0.0, 0.0, 0.0),
        WalkerConfig(
            command_timeout_s=0.25,
            velocity_noise_fraction=0.0,
            yaw_drift_deg_s=0.0,
        ),
    )
    walker.command(0.0, 0.3, 0.0)
    moving = walker.step(0.1, 0.1)
    stopped = walker.step(0.3, 0.1)
    assert moving[0] > 0.0
    assert stopped[0] == moving[0]
    assert walker.linear_speed == 0.0


def test_speed_and_yaw_drift_are_seeded_and_bounded():
    config = WalkerConfig()
    first = SimulatedWalker((0.0, 0.0, 0.0), config, seed=7)
    second = SimulatedWalker((0.0, 0.0, 0.0), config, seed=7)
    for walker in (first, second):
        walker.command(0.0, 0.5, 0.0)

    first_pose = first.step(0.1, 0.1)
    second_pose = second.step(0.1, 0.1)
    assert first_pose == second_pose
    assert first_pose[0] > 0.0
    assert first_pose[2] > 0.0
