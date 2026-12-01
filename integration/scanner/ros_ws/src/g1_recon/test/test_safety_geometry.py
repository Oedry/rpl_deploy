from g1_recon.safety_geometry import (
    CLEARANCE_M,
    ROBOT_RADIUS_M,
    SAFETY_MARGIN_M,
)


def test_shared_safety_geometry_uses_conservative_g1_radius():
    assert ROBOT_RADIUS_M == 0.55
    assert SAFETY_MARGIN_M == 0.42
    assert CLEARANCE_M == 0.97
