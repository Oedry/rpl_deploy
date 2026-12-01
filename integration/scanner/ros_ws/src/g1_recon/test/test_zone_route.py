"""Mission 9, step 4: zone trajectory planning tests (pure)."""

import math

import pytest

from g1_recon.zone_route import (
    CLEARANCE_M,
    SAFETY_MARGIN_M,
    camera_ground_footprint,
    lane_spacing_m,
    plan_lanes,
    plan_zone_route,
    ring_waypoints,
)


def test_footprint_values_from_camera_setup():
    # Camera at 1.267 m, tilt 0.831 rad (values measured in the scene,
    # docs/DECISIONS.md mission 4), vfov 43 deg, far plane 2.0 m.
    d_near, d_far, half_width = camera_ground_footprint(
        1.26687, 0.830776724, 43.0, 2.0)
    assert 0.0 < d_near < d_far
    # Slant cap: sqrt(2.0^2 - 1.26687^2) = 1.547 m
    assert d_far <= 1.548
    assert half_width > 0.5


def test_footprint_rejects_far_plane_below_height():
    with pytest.raises(ValueError):
        camera_ground_footprint(1.26687, 0.830776724, 43.0, 1.0)


def test_lane_spacing_gives_60_percent_overlap():
    spacing = lane_spacing_m(0.7)
    assert spacing == pytest.approx(2.0 * 0.7 * 0.4)


def test_lanes_respect_margins_and_obstacles():
    waypoints = plan_lanes(-2.0, -2.0, 2.0, 2.0, 0.5,
                           obstacles=[(0.0, 0.0, CLEARANCE_M)])
    assert waypoints
    for x, y, yaw in waypoints:
        assert -2.0 + SAFETY_MARGIN_M - 1e-9 <= x <= 2.0 - SAFETY_MARGIN_M
        assert -2.0 + SAFETY_MARGIN_M - 1e-9 <= y <= 2.0 - SAFETY_MARGIN_M
        assert math.hypot(x, y) >= CLEARANCE_M - 1e-6, (x, y)
    yaws = {round(yaw, 6) for _, _, yaw in waypoints}
    assert yaws == {0.0, round(math.pi, 6)}


def test_lanes_boustrophedon_directions():
    waypoints = plan_lanes(-2.0, -2.0, 2.0, 2.0, 0.6)
    ys = sorted({round(y, 3) for _, y, _ in waypoints})
    assert len(ys) >= 2
    first_lane = [(x, yaw) for x, y, yaw in waypoints
                  if abs(y - ys[0]) < 1e-6]
    assert first_lane[0][1] == 0.0


def test_ring_faces_poi():
    waypoints = ring_waypoints((1.0, -0.5))
    assert len(waypoints) == 8
    for x, y, yaw in waypoints:
        assert math.hypot(x - 1.0, y + 0.5) == pytest.approx(0.8, abs=1e-6)
        facing = math.atan2(-0.5 - y, 1.0 - x)
        assert abs((yaw - facing + math.pi) % (2 * math.pi) - math.pi) < 1e-9


def test_zone_route_ends_at_start():
    route, info = plan_zone_route(
        (-2.0, -2.0, 2.0, 2.0), 1.26687, 0.830776724, 43.0, 2.0,
        obstacles=[(0.0, 0.0, 0.4)], poi_xy=(0.0, 0.0),
        start_pose=(1.5, -1.5, 0.5))
    assert route[-1] == (1.5, -1.5, 0.5)
    assert info["footprint"]["d_far_m"] > 0
    assert info["lane_count"] >= 2
    # POI ring inserted before the return: its last ring waypoint faces POI.
    ring = route[-9:-1]
    assert len(ring) == 8
