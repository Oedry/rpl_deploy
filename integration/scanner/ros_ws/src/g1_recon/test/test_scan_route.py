import math
import random
import sys

import pytest

sys.path.insert(0, "/workspace/ros_ws/src/g1_recon")

from g1_recon.scan_route import Pose2, plan_circular_route, unicycle_command, wrap_angle


def _distance_to_segment(center, start, end):
    dx, dy = end.x - start.x, end.y - start.y
    length2 = dx * dx + dy * dy
    if length2 == 0:
        return math.hypot(start.x - center[0], start.y - center[1])
    t = max(0.0, min(1.0, (
        (center[0] - start.x) * dx + (center[1] - start.y) * dy
    ) / length2))
    return math.hypot(start.x + t * dx - center[0], start.y + t * dy - center[1])


def _targets(center=(0.0, 0.0), radius=0.75, count=8):
    return [
        Pose2(
            center[0] + radius * math.cos(2 * math.pi * i / count),
            center[1] + radius * math.sin(2 * math.pi * i / count),
            wrap_angle(2 * math.pi * i / count + math.pi),
        )
        for i in range(count)
    ]


def test_route_starts_at_nearest_view_and_stays_outside_keepout_disk():
    center = (0.0, 0.0)
    targets = _targets()
    current = Pose2(0.8 * math.cos(0.1), 0.8 * math.sin(0.1), 0.0)
    ordered, path, direction = plan_circular_route(
        current, targets, center, object_radius_m=0.12
    )
    nearest = min(targets, key=lambda p: math.hypot(p.x - current.x, p.y - current.y))
    assert ordered[0] == nearest
    assert direction in (-1, 1)
    clearance = 0.12 + 0.3
    assert all(
        _distance_to_segment(center, start, end) >= clearance
        for start, end in zip(path, path[1:])
    )


@pytest.mark.parametrize("start_angle", [i * math.pi / 4 for i in range(8)])
def test_unicycle_completes_eight_views_with_noise_and_drift(start_angle):
    center = (0.0, 0.0)
    targets = _targets()
    current = Pose2(0.8 * math.cos(start_angle + 0.13),
                    0.8 * math.sin(start_angle + 0.13), start_angle)
    ordered, route, _ = plan_circular_route(current, targets, center, 0.12)
    rng = random.Random(round(start_angle * 1000))
    x, y, yaw = current.x, current.y, current.yaw
    dt = 0.02
    minimum_radius = float("inf")
    simulated_seconds = 0.0
    waypoint_count = 0
    for target in route[1:]:
        for _ in range(60 * 50):
            pose = Pose2(x, y, yaw)
            vx, wz = unicycle_command(pose, target)
            speed_noise = rng.uniform(0.95, 1.05)
            vx *= speed_noise
            wz *= rng.uniform(0.95, 1.05)
            yaw = wrap_angle(yaw + wz * dt)
            x += vx * math.cos(yaw) * dt + (0.02 / 60.0) * dt
            y += vx * math.sin(yaw) * dt
            simulated_seconds += dt
            minimum_radius = min(minimum_radius, math.hypot(x, y))
            if (
                math.hypot(target.x - x, target.y - y) <= 0.1
                and abs(wrap_angle(target.yaw - yaw)) <= math.radians(10)
            ):
                waypoint_count += 1
                break
        else:
            pytest.fail(f"pose not reached within 60 s: {target}")
    final_position_error = math.hypot(x - ordered[-1].x, y - ordered[-1].y)
    final_yaw_error = abs(wrap_angle(ordered[-1].yaw - yaw))
    assert final_position_error <= 0.1
    assert final_yaw_error <= math.radians(10)
    assert minimum_radius >= 0.12 + 0.3
    print(
        f"unicycle_start_angle_deg={math.degrees(start_angle):.1f} "
        f"waypoints={waypoint_count} simulated_seconds={simulated_seconds:.2f} "
        f"minimum_object_distance_m={minimum_radius:.4f} "
        f"final_position_error_m={final_position_error:.4f} "
        f"final_yaw_error_deg={math.degrees(final_yaw_error):.2f}"
    )


def test_route_rejects_start_or_view_inside_keepout_disk():
    with pytest.raises(ValueError, match="current base"):
        plan_circular_route(Pose2(0.1, 0.0, 0.0), _targets(), (0, 0), 0.12)
    targets = _targets()
    targets[0] = Pose2(0.2, 0.0, 0.0)
    with pytest.raises(ValueError, match="viewpoint"):
        plan_circular_route(Pose2(0.8, 0.0, 0.0), targets, (0, 0), 0.12)


def test_route_sampling_accounts_for_chord_sagitta_at_keepout_boundary():
    center = (0.0, 0.0)
    targets = _targets(radius=0.421)
    current = Pose2(0.8, 0.0, math.pi)
    _, path, _ = plan_circular_route(current, targets, center, 0.12)
    assert min(
        _distance_to_segment(center, start, end)
        for start, end in zip(path, path[1:])
    ) >= 0.42
