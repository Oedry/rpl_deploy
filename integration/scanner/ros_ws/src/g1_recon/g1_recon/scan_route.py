#!/usr/bin/env python3
import math
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

from g1_recon.safety_geometry import CLEARANCE_M


@dataclass(frozen=True)
class Pose2:
    x: float
    y: float
    yaw: float

    def as_tuple(self):
        return (self.x, self.y, self.yaw)


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _arc_delta(start: float, end: float, direction: int) -> float:
    if direction > 0:
        return (end - start) % (2.0 * math.pi)
    return -((start - end) % (2.0 * math.pi))


def _ordered_targets(
    current: Pose2,
    targets: Sequence[Pose2],
    center: Tuple[float, float],
    direction: int,
) -> List[Pose2]:
    cx, cy = center
    first = min(
        range(len(targets)),
        key=lambda i: math.hypot(targets[i].x - current.x, targets[i].y - current.y),
    )
    indexed = sorted(
        enumerate(targets),
        key=lambda pair: math.atan2(pair[1].y - cy, pair[1].x - cx),
    )
    angles = [math.atan2(pose.y - cy, pose.x - cx) for _, pose in indexed]
    first_angle = math.atan2(targets[first].y - cy, targets[first].x - cx)
    first_order = next(i for i, angle in enumerate(angles) if abs(wrap_angle(angle - first_angle)) < 1e-9)
    ordered = []
    for offset in range(len(targets)):
        index = (first_order + direction * offset) % len(targets)
        ordered.append(indexed[index][1])
    return ordered


def _route_cost(
    current: Pose2,
    targets: Sequence[Pose2],
    center: Tuple[float, float],
    direction: int,
) -> float:
    ordered = _ordered_targets(current, targets, center, direction)
    cx, cy = center
    current_angle = math.atan2(current.y - cy, current.x - cx)
    first_angle = math.atan2(ordered[0].y - cy, ordered[0].x - cx)
    radius = math.hypot(ordered[0].x - cx, ordered[0].y - cy)
    cost = abs(_arc_delta(current_angle, first_angle, direction)) * radius
    for start, end in zip(ordered, ordered[1:]):
        start_angle = math.atan2(start.y - cy, start.x - cx)
        end_angle = math.atan2(end.y - cy, end.x - cx)
        mean_radius = (
            math.hypot(start.x - cx, start.y - cy)
            + math.hypot(end.x - cx, end.y - cy)
        ) * 0.5
        cost += abs(_arc_delta(start_angle, end_angle, direction)) * mean_radius
    return cost


def _append_arc(
    path: List[Pose2],
    center: Tuple[float, float],
    radius: float,
    start_angle: float,
    end_angle: float,
    direction: int,
    max_step_m: float,
) -> None:
    delta = _arc_delta(start_angle, end_angle, direction)
    segments = max(1, math.ceil(abs(delta) * radius / max_step_m))
    for index in range(1, segments + 1):
        angle = start_angle + delta * index / segments
        yaw = wrap_angle(angle + direction * math.pi / 2.0)
        path.append(Pose2(
            center[0] + radius * math.cos(angle),
            center[1] + radius * math.sin(angle),
            yaw,
        ))


def plan_circular_route(
    current: Pose2,
    targets: Iterable[Pose2],
    object_center: Tuple[float, float],
    object_radius_m: float,
    clearance_m: float = 0.3,
    max_step_m: float = 0.05,
) -> Tuple[List[Pose2], List[Pose2], int]:
    targets = list(targets)
    if len(targets) < 2:
        raise ValueError("at least two circular viewpoints are required")
    if object_radius_m <= 0 or clearance_m < 0 or max_step_m <= 0:
        raise ValueError("object radius and step must be positive; clearance non-negative")
    cx, cy = object_center
    keepout = object_radius_m + clearance_m
    if max_step_m >= keepout:
        raise ValueError("max_step_m must be smaller than the keep-out radius")
    current_radius = math.hypot(current.x - cx, current.y - cy)
    if current_radius < keepout:
        raise ValueError("current base is inside the object keep-out radius")
    for target in targets:
        if math.hypot(target.x - cx, target.y - cy) < keepout:
            raise ValueError("a viewpoint is inside the object keep-out radius")

    forward_cost = _route_cost(current, targets, object_center, 1)
    reverse_cost = _route_cost(current, targets, object_center, -1)
    direction = 1 if forward_cost <= reverse_cost else -1
    ordered = _ordered_targets(current, targets, object_center, direction)

    first = ordered[0]
    first_angle = math.atan2(first.y - cy, first.x - cx)
    current_angle = math.atan2(current.y - cy, current.x - cx)
    max_target_radius = max(math.hypot(p.x - cx, p.y - cy) for p in targets)
    safe_arc_radius = max(
        max_target_radius,
        keepout / math.cos(max_step_m / (2.0 * keepout)),
    )
    path = [current]
    path.append(Pose2(
        cx + safe_arc_radius * math.cos(current_angle),
        cy + safe_arc_radius * math.sin(current_angle),
        current.yaw,
    ))
    _append_arc(
        path, object_center, safe_arc_radius, current_angle, first_angle,
        direction, max_step_m,
    )
    path.append(first)

    for start, end in zip(ordered, ordered[1:]):
        start_angle = math.atan2(start.y - cy, start.x - cx)
        end_angle = math.atan2(end.y - cy, end.x - cx)
        end_radius = math.hypot(end.x - cx, end.y - cy)
        start_radius = math.hypot(start.x - cx, start.y - cy)
        if abs(end_radius - start_radius) > max_step_m:
            raise ValueError("viewpoints must share a common orbit radius")
        _append_arc(
            path, object_center, safe_arc_radius, start_angle, end_angle,
            direction, max_step_m,
        )
        path.append(end)
    return ordered, path, direction


def _clearance_slide(
    radius: float,
    azimuth: float,
    center: Tuple[float, float],
    obstacles: Sequence[Tuple[float, float, float]],
    clearance_m: float,
) -> float:
    """Nearest azimuth on the ring (radius around center) whose distance to
    every obstacle center is >= clearance_m + 5 cm.

    Raises when an obstacle clearance covers the whole ring (obstacle
    overlapping the scanned stack)."""
    margin = clearance_m + 0.05
    cx, cy = center
    for _ in range(16):
        moved = False
        for ox, oy, _r in obstacles:
            d = math.hypot(ox - cx, oy - cy)
            px = cx + radius * math.cos(azimuth)
            py = cy + radius * math.sin(azimuth)
            if math.hypot(px - ox, py - oy) >= margin:
                continue
            if radius + d < margin or radius <= 0.0:
                raise ValueError(
                    "obstacle clearance covers the whole orbit ring"
                )
            cos_delta = (radius * radius + d * d - margin * margin) / (
                2.0 * radius * d
            )
            delta = math.acos(max(-1.0, min(1.0, cos_delta)))
            obstacle_azimuth = math.atan2(oy - cy, ox - cx)
            forward = wrap_angle(obstacle_azimuth + delta - azimuth)
            backward = wrap_angle(obstacle_azimuth - delta - azimuth)
            step = forward if abs(forward) <= abs(backward) else backward
            azimuth = wrap_angle(azimuth + step)
            moved = True
        if not moved:
            break
    return azimuth


def _polar_lift(
    azimuth: float,
    ring_radius: float,
    center: Tuple[float, float],
    obstacles: Sequence[Tuple[float, float, float]],
    clearance_m: float,
) -> float:
    """Smallest radius >= ring_radius whose point at azimuth clears every
    obstacle from OUTSIDE (clearance + 5 cm). Zero when the ring point is
    already clear: the lift is continuous and only active on the violating
    azimuth arc."""
    margin = clearance_m + 0.05
    cx, cy = center
    lift = 0.0
    for ox, oy, _r in obstacles:
        d = math.hypot(ox - cx, oy - cy)
        px = cx + ring_radius * math.cos(azimuth)
        py = cy + ring_radius * math.sin(azimuth)
        if math.hypot(px - ox, py - oy) >= margin:
            continue
        delta = wrap_angle(azimuth - math.atan2(oy - cy, ox - cx))
        lift = max(
            lift,
            d * math.cos(delta)
            + math.sqrt(max(0.0, margin * margin - d * d * math.sin(delta) ** 2)),
        )
    return lift


def plan_avoiding_route(
    current: Pose2,
    targets: Sequence[Pose2],
    object_center: Tuple[float, float],
    object_radius_m: float,
    obstacles: Sequence[Tuple[float, float, float]],
    clearance_m: float = 0.3,
    obstacle_clearance_m: float = CLEARANCE_M,
    max_step_m: float = 0.2,
) -> Tuple[List[Pose2], List[Pose2], int]:
    """Object scan route around free-standing obstacles.

    The camera-fit constraint pins the orbit ring to a narrow radius band,
    so the ring cannot be raised above obstacle clearances (measured: a
    low pedestal target only fits the fixed camera pitch near 0.5 m).
    Instead:
      1. a viewpoint violating an obstacle clearance slides azimuthally
         along the ring to the nearest clear azimuth (radius preserved,
         yaw still faces the target) — the camera sees OVER low obstacles,
         only the base placement is constrained;
      2. viewpoints are ordered by azimuth, cheapest travel direction;
      3. the path is a polar sweep whose radius at each azimuth is the
         ring radius or the smallest radius clearing every obstacle from
         outside (obstacle_clearance_m + 5 cm), so the walker bypasses
         each obstacle clearance sector without ever crossing it;
      4. the slid viewpoints appear verbatim in the path (exact match for
         the view-capture step).
    """
    targets = list(targets)
    if len(targets) < 2:
        raise ValueError("at least two circular viewpoints are required")
    if object_radius_m <= 0 or clearance_m < 0 or max_step_m <= 0:
        raise ValueError("object radius and step must be positive; clearance non-negative")
    cx, cy = object_center
    keepout = object_radius_m + clearance_m
    current_radius = math.hypot(current.x - cx, current.y - cy)
    if current_radius < keepout:
        raise ValueError("current base is inside the object keep-out radius")

    slid: List[Pose2] = []
    for target in targets:
        radius = math.hypot(target.x - cx, target.y - cy)
        if radius < keepout:
            raise ValueError("a viewpoint is inside the object keep-out radius")
        azimuth = math.atan2(target.y - cy, target.x - cx)
        new_azimuth = _clearance_slide(
            radius, azimuth, object_center, obstacles, obstacle_clearance_m
        )
        if abs(wrap_angle(new_azimuth - azimuth)) > 1e-9:
            slid.append(Pose2(
                cx + radius * math.cos(new_azimuth),
                cy + radius * math.sin(new_azimuth),
                wrap_angle(math.atan2(
                    cy - (cy + radius * math.sin(new_azimuth)),
                    cx - (cx + radius * math.cos(new_azimuth)),
                )),
            ))
        else:
            slid.append(target if isinstance(target, Pose2) else Pose2(
                target.x, target.y, target.yaw,
            ))

    direction = (
        1 if _route_cost(current, slid, object_center, 1)
        <= _route_cost(current, slid, object_center, -1) else -1
    )
    ordered = _ordered_targets(current, slid, object_center, direction)

    anchors = [(math.atan2(current.y - cy, current.x - cx), current_radius)]
    for target in ordered:
        anchors.append((
            math.atan2(target.y - cy, target.x - cx),
            math.hypot(target.x - cx, target.y - cy),
        ))
    path = [current]
    for index, (start, end) in enumerate(zip(anchors, anchors[1:])):
        az0, r0 = start
        az1, r1 = end
        delta = _arc_delta(az0, az1, direction)
        span = abs(delta)

        def _sample(travelled):
            fraction = travelled / span if span > 0 else 1.0
            azimuth = az0 + math.copysign(travelled, delta)
            ring_radius = r0 + (r1 - r0) * fraction
            lift = _polar_lift(
                azimuth, ring_radius, object_center, obstacles,
                obstacle_clearance_m,
            )
            radius = max(ring_radius, lift)
            return azimuth, radius

        remaining = span
        while remaining > 1e-9:
            az_s, radius = _sample(span - remaining)
            step = min(max_step_m / max(radius, 0.05), remaining)
            # cap the chord, not the arc: the polar radius can rise fast
            # inside an obstacle sector, inflating the straight step
            for _ in range(8):
                az_e, r_e = _sample(span - remaining + step)
                chord = math.hypot(
                    r_e * math.cos(az_e) - radius * math.cos(az_s),
                    r_e * math.sin(az_e) - radius * math.sin(az_s),
                )
                if chord <= max_step_m or step <= 1e-4:
                    break
                step *= 0.5
            remaining -= step
            if remaining > 1e-9:
                azimuth, end_radius = _sample(span - remaining)
                path.append(Pose2(
                    cx + end_radius * math.cos(azimuth),
                    cy + end_radius * math.sin(azimuth),
                    wrap_angle(azimuth + direction * math.pi / 2.0),
                ))
        path.append(ordered[index])
    return ordered, path, direction


def unicycle_command(
    pose: Pose2,
    target: Pose2,
    max_vx: float = 1.0,
    max_wz: float = 1.57,
    position_tolerance_m: float = 0.1,
    yaw_tolerance_rad: float = math.radians(10.0),
    linear_gain: float = 1.2,
    angular_gain: float = 2.0,
) -> Tuple[float, float]:
    dx, dy = target.x - pose.x, target.y - pose.y
    distance = math.hypot(dx, dy)
    heading_error = wrap_angle(math.atan2(dy, dx) - pose.yaw)
    final_yaw_error = wrap_angle(target.yaw - pose.yaw)
    if distance <= position_tolerance_m:
        return 0.0, 0.0 if abs(final_yaw_error) <= yaw_tolerance_rad else max(
            -max_wz, min(max_wz, angular_gain * final_yaw_error)
        )
    wz = max(-max_wz, min(max_wz, angular_gain * heading_error))
    if abs(heading_error) > math.radians(20.0):
        return 0.0, wz
    vx = min(max_vx, linear_gain * distance) * max(0.0, math.cos(heading_error))
    return vx, wz
