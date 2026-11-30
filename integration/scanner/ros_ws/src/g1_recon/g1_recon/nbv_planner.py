"""Next-Best-View planning (V3) — pure logic, offline-simulated first.

Representation split (per mission):
  - navigation: obstacle circles (v3_nav, 0.42 m margin intangible);
  - reconstruction: TSDF (production chain, unchanged);
  - visibility: GT target surface samples observed through RENDERED depth
    (occlusion-aware by depth consistency), never the mesh itself.

Candidates are base poses (rings x azimuths) with yaw toward the target,
filtered by the zone clearance convention, scored by
    score = w_gain * gain - w_dist * travel_m - w_rot * |dyaw| / pi
with weight sets compared offline (no arbitrary single choice).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

import numpy as np

from g1_recon.v3_nav import CLEARANCE_M, avoid_point


@dataclass
class Candidate:
    x: float
    y: float
    yaw: float
    gain_fraction: float = 0.0
    travel_m: float = 0.0
    dyaw_rad: float = 0.0
    score: float = 0.0


@dataclass
class Weights:
    gain: float = 1.0
    dist: float = 0.3
    rot: float = 0.15


WEIGHT_SETS = {
    "coverage_first": Weights(1.0, 0.05, 0.05),
    "balanced": Weights(1.0, 0.3, 0.15),
    "economy": Weights(0.6, 0.5, 0.3),
}


def generate_candidates(center_xy, base_radii_m, azimuth_step_deg=30.0,
                        obstacles=(), max_radius_m=2.2):
    """Base-pose candidates on rings around the target, clearance-filtered.

    A candidate whose pushed position still violates a clearance circle is
    dropped; pushed candidates keep their pushed (safe) position.
    """
    cx, cy = float(center_xy[0]), float(center_xy[1])
    out = []
    for radius in base_radii_m:
        if radius > max_radius_m:
            continue
        n = max(8, int(round(2 * math.pi / math.radians(azimuth_step_deg))))
        for k in range(n):
            angle = 2 * math.pi * k / n
            x = cx + radius * math.cos(angle)
            y = cy + radius * math.sin(angle)
            px, py, moved = avoid_point((x, y), obstacles)
            if moved and any(
                math.hypot(px - ox, py - oy) < CLEARANCE_M - 1e-9
                for ox, oy, _ in obstacles
            ):
                continue  # could not be pushed clear: unsafe candidate
            yaw = math.atan2(cy - py, cx - px)
            out.append(Candidate(x=px, y=py, yaw=yaw))
    return out


def segment_blocked(a_xy, b_xy, obstacles, clearance_m=CLEARANCE_M,
                    samples=16) -> bool:
    """True if the straight segment a->b enters any clearance circle."""
    ax, ay = float(a_xy[0]), float(a_xy[1])
    bx, by = float(b_xy[0]), float(b_xy[1])
    for i in range(samples + 1):
        t = i / samples
        x, y = ax + (bx - ax) * t, ay + (by - ay) * t
        for ox, oy, _r in obstacles:
            if math.hypot(x - ox, y - oy) < clearance_m:
                return True
    return False


def score_candidates(candidates, unobserved_fraction, current_xy, current_yaw,
                     weights: Weights, obstacles=()):
    """score = w_gain * gain - w_dist * travel - w_rot * |dyaw| / pi.

    Candidates whose straight path from the current pose crosses an
    obstacle clearance get their travel cost replaced by a detour factor
    (x2) instead of being silently rejected: a costly useful view can
    still win, an unreachable one is dropped by the caller.
    """
    cx, cy = float(current_xy[0]), float(current_xy[1])
    for cand in candidates:
        travel = math.hypot(cand.x - cx, cand.y - cy)
        if obstacles and segment_blocked((cx, cy), (cand.x, cand.y),
                                         obstacles):
            travel *= 2.0  # detour penalty for a blocked straight segment
        dyaw = abs(math.atan2(math.sin(cand.yaw - current_yaw),
                              math.cos(cand.yaw - current_yaw)))
        cand.travel_m = travel
        cand.dyaw_rad = dyaw
        cand.score = (weights.gain * unobserved_fraction
                      - weights.dist * travel
                      - weights.rot * dyaw / math.pi)
    return candidates


@dataclass
class NBVResult:
    chosen: Candidate | None
    stopped_reason: str
    tried: int = 0


def select_next_view(candidates, observed_mask: np.ndarray, gt_points,
                     visibility_fn, current_xy, current_yaw,
                     weights: Weights, obstacles=(), min_gain_fraction=0.01,
                     plausibly_observable: np.ndarray | None = None,
                     ) -> NBVResult:
    """Pick the best candidate whose expected gain clears min_gain_fraction.

    visibility_fn(candidate) -> boolean mask over gt_points visible from it
    (occlusion-aware, rendered-depth based, provided by the simulator).
    plausibly_observable: points that SOME safe candidate can see at a
    non-grazing incidence — the NBV gain counts only those; the rest is
    reported by the caller as declared-inaccessible, never chased.
    Returns NBVResult with stopped_reason:
      no_candidate / below_gain_threshold / best_selected.
    """
    if plausibly_observable is None:
        plausibly_observable = np.ones(len(observed_mask), dtype=bool)
    unobserved = (~observed_mask) & plausibly_observable
    unobserved_fraction = float(unobserved.mean()) if len(unobserved) else 0.0
    if not candidates:
        return NBVResult(None, "no_candidate")
    gain_cache = []
    for cand in candidates:
        visible = visibility_fn(cand)
        gain = float((visible & unobserved).sum()) / max(
            1, int(unobserved.sum()))
        cand.gain_fraction = gain
        gain_cache.append((gain, cand))
    score_candidates(candidates, unobserved_fraction, current_xy,
                     current_yaw, weights, obstacles)
    # gain first: never let a cheap useless view out-rank a costly useful one
    useful = [c for c in candidates
              if c.gain_fraction >= min_gain_fraction]
    if not useful:
        return NBVResult(None, "below_gain_threshold",
                         tried=len(candidates))
    best = max(useful, key=lambda c: c.score)
    return NBVResult(best, "best_selected", tried=len(candidates))
