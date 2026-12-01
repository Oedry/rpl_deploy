"""Shared robot footprint and obstacle-clearance policy."""

import math
import os


MIN_ROBOT_RADIUS_M = 0.55
SAFETY_MARGIN_M = 0.42

try:
    ROBOT_RADIUS_M = float(
        os.environ.get("G1_ROBOT_RADIUS_M", str(MIN_ROBOT_RADIUS_M)))
except ValueError as exc:
    raise ValueError("G1_ROBOT_RADIUS_M must be a finite number") from exc

if not math.isfinite(ROBOT_RADIUS_M) or ROBOT_RADIUS_M < MIN_ROBOT_RADIUS_M:
    raise ValueError(
        f"G1_ROBOT_RADIUS_M must be at least {MIN_ROBOT_RADIUS_M:.2f} m")

CLEARANCE_M = ROBOT_RADIUS_M + SAFETY_MARGIN_M
