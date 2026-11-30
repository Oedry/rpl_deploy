import math
import sys

import pytest

sys.path.insert(0, "/workspace/ros_ws/src/g1_recon")

from g1_recon.scan_coverage import (
    coverage_fraction,
    covered_sectors,
    next_uncovered_sector,
    should_stop,
)


def test_keyframes_cover_twelve_sectors_with_thirty_degree_spacing():
    azimuths = [math.radians(index * 30) for index in range(12)]
    covered = covered_sectors(azimuths)
    assert covered == set(range(12))
    assert coverage_fraction(covered) == 1.0
    assert should_stop(covered, elapsed_s=60.0)


def test_coverage_threshold_rounds_up_to_eleven_of_twelve():
    covered = set(range(11))
    assert coverage_fraction(covered) == pytest.approx(11 / 12)
    assert should_stop(covered, elapsed_s=0.0)
    assert not should_stop(set(range(10)), elapsed_s=599.0)
    assert should_stop(set(range(10)), elapsed_s=600.0)


def test_selects_nearest_uncovered_sector_circularly():
    covered = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}
    target = next_uncovered_sector(math.radians(359), covered)
    assert target == pytest.approx(math.radians(330))
    assert covered_sectors([math.radians(15.0)]) == {0, 1}


def test_invalid_coverage_inputs_are_rejected():
    with pytest.raises(ValueError, match="half a sector"):
        covered_sectors([0.0], tolerance_deg=16)
    with pytest.raises(ValueError, match="out of range"):
        coverage_fraction({12})
