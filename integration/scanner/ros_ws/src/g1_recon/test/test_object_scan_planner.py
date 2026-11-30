"""Tests V5.3 lot C : planificateur de scan détaillé objet (offline).

Scène de référence : mug YCB 025 sur socle 0,35 m (f9_realiste_socle),
dégagement socle = 0,249 + 0,77 = 1,019 m — convention intangible.
"""
import math

from g1_recon.object_scan_planner import (
    CLEARANCE_INFLATION_M,
    plan_object_detail_scan,
    rescore_sequence,
)

OBSTACLE = (0.0, 0.0, 0.249)          # socle, rayon PHYSIQUE (replay bag)
TARGET = (0.0, 0.0, 0.39)             # centre mug (z GT 0.3505..0.4318)
TARGET_R = 0.085                      # bounding_radius GT du mug
START = (2.0, 0.0, math.pi)           # pose de départ du run réel


def _assert_all_safe(plan):
    for vp in plan.viewpoints:
        assert math.hypot(vp.x - OBSTACLE[0], vp.y - OBSTACLE[1]) >= \
            OBSTACLE[2] + CLEARANCE_INFLATION_M - 1e-9, \
            f"waypoint dans le cercle de dégagement: {vp}"
    # chaque vue retenue voit réellement la cible (intrinsics réels)
    assert all(vp.sees_target for vp in plan.viewpoints)


def test_mug_pedestal_plan_is_safe_and_covers_azimuths():
    plan = plan_object_detail_scan(
        (0.0, 0.002), TARGET, TARGET_R, [OBSTACLE], START)
    assert plan.feasible, plan.reason
    assert len(plan.viewpoints) >= 6, plan.viewpoints
    assert plan.azimuth_coverage_deg >= 270.0
    assert plan.status == "planned_offline"
    assert plan.return_safe
    _assert_all_safe(plan)
    # diversité de reculs (pseudo-élévations, caméra à pitch fixe)
    assert len({round(vp.standoff_m, 2) for vp in plan.viewpoints}) >= 2


def test_sequence_transitions_all_verified():
    plan = plan_object_detail_scan(
        (0.0, 0.002), TARGET, TARGET_R, [OBSTACLE], START)
    pts = [(START[0], START[1])] + [(vp.x, vp.y) for vp in plan.viewpoints]
    circles = [(OBSTACLE[0], OBSTACLE[1],
                OBSTACLE[2] + CLEARANCE_INFLATION_M)]
    for a, b in zip(pts, pts[1:]):
        for i in range(25):
            t = i / 24
            x, y = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
            assert math.hypot(x, y) >= circles[0][2] - 1e-6


def test_huge_obstacle_refused_with_reason():
    plan = plan_object_detail_scan(
        (0.0, 0.0), TARGET, TARGET_R, [(0.0, 0.0, 2.5)], START)
    assert not plan.feasible
    assert plan.status == "no_safe_viewpoint"
    assert plan.reason, "le refus doit être expliqué"


def test_blocked_return_reported_not_hidden():
    # mur entre la zone de vues et le départ : le retour direct est
    # déclaré non sûr, jamais masqué (le départ reste hors dégagement).
    obstacles = [OBSTACLE, (1.5, 0.0, 0.30)]  # clearance 1,07 à (1,5,0)
    start = (2.6, 0.9, math.pi)
    assert math.hypot(2.6 - 1.5, 0.9) >= 0.30 + 0.77  # départ sûr
    plan = plan_object_detail_scan(
        (0.0, 0.002), TARGET, TARGET_R, obstacles, start)
    assert plan.feasible, (plan.status, plan.reason)
    assert plan.return_safe is False


def test_no_useless_viewpoint():
    plan = plan_object_detail_scan(
        (0.0, 0.002), TARGET, TARGET_R, [OBSTACLE], START)
    # chaque vue est à un recul planifié et orientée vers la cible
    for vp in plan.viewpoints:
        yaw_t = math.atan2(TARGET[1] - vp.y, TARGET[0] - vp.x)
        assert abs(math.atan2(math.sin(vp.yaw - yaw_t),
                              math.cos(vp.yaw - yaw_t))) < 1e-6


def test_rescore_penalizes_covered_azimuths():
    plan = plan_object_detail_scan(
        (0.0, 0.002), TARGET, TARGET_R, [OBSTACLE], START)
    assert plan.viewpoints
    first = plan.viewpoints[0]
    covered = [math.degrees(math.atan2(first.y - 0.002, first.x))]
    rescored = rescore_sequence(plan.viewpoints, (0.0, 0.002),
                                (first.x, first.y), covered)
    # la vue déjà couverte n'est plus en tête
    assert rescored[0][1] is not first
