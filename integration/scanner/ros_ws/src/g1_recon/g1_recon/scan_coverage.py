#!/usr/bin/env python3
import math
from typing import Iterable, List, Optional, Set


def angular_distance(first: float, second: float) -> float:
    return abs((first - second + math.pi) % (2.0 * math.pi) - math.pi)


def covered_sectors(
    keyframe_azimuths: Iterable[float],
    sector_count: int = 12,
    tolerance_deg: float = 15.0,
) -> Set[int]:
    if sector_count < 1:
        raise ValueError("sector_count must be positive")
    if not 0.0 <= tolerance_deg <= 180.0 / sector_count:
        raise ValueError("tolerance must be between zero and half a sector")
    tolerance = math.radians(tolerance_deg)
    centers = [2.0 * math.pi * index / sector_count for index in range(sector_count)]
    return {
        index
        for azimuth in keyframe_azimuths
        for index, center in enumerate(centers)
        if angular_distance(float(azimuth), center) <= tolerance + 1e-12
    }


def coverage_fraction(covered: Set[int], sector_count: int = 12) -> float:
    if sector_count < 1:
        raise ValueError("sector_count must be positive")
    if any(index < 0 or index >= sector_count for index in covered):
        raise ValueError("covered sector index is out of range")
    return len(covered) / sector_count


def next_uncovered_sector(
    current_azimuth: float,
    covered: Set[int],
    sector_count: int = 12,
) -> Optional[float]:
    if sector_count < 1:
        raise ValueError("sector_count must be positive")
    candidates = [
        2.0 * math.pi * index / sector_count
        for index in range(sector_count)
        if index not in covered
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda angle: angular_distance(current_azimuth, angle))


def should_stop(
    covered: Set[int],
    elapsed_s: float,
    sector_count: int = 12,
    minimum_fraction: float = 0.9,
    max_duration_s: float = 600.0,
) -> bool:
    if elapsed_s < 0 or max_duration_s <= 0:
        raise ValueError("elapsed time must be non-negative and duration positive")
    if not 0.0 < minimum_fraction <= 1.0:
        raise ValueError("minimum coverage must be in (0, 1]")
    return (
        coverage_fraction(covered, sector_count) >= minimum_fraction
        or elapsed_s >= max_duration_s
    )
