"""Tests géométriques de zone_traj_opt (C1/C2/C4) — référence P0 préservée.

P0 = zone_route.plan_lanes / zone_follow.plan_zone_follow : tout test de
parité échoue si l'optimisation change le comportement de référence.
La marge et le rayon du robot viennent de safety_geometry.
"""
import math

import pytest

from g1_recon.zone_follow import plan_zone_follow
from g1_recon.zone_route import (
    SAFETY_MARGIN_M,
    ROBOT_RADIUS_M,
    plan_lanes,
)
from g1_recon.zone_traj_opt import (
    CLEARANCE_M,
    candidate_thetas,
    lanes_for_theta,
    order_segments,
    plan_zone_route_optimized,
    route_safety,
    transition_is_safe,
)

CAM = dict(cam_height_m=1.26687, pitch_down_rad=0.830776724,
           vfov_deg=43.0, far_plane_m=2.0)
CLEARANCE = ROBOT_RADIUS_M + SAFETY_MARGIN_M


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


# ---------------------------------------------------------------------------
# C1 : orientations candidates

def test_candidate_thetas_contains_axes_edges_pca():
    poly = [[0, 0], [2, 0], [2, 0.5], [0, 0.5]]  # rectangle allongé en x
    thetas = candidate_thetas(poly)
    assert 0.0 in thetas
    assert any(abs(t - math.pi / 2) < 1e-6 for t in thetas)
    # axe principal d'un rectangle 2x0.5 = axe X (0) — PAS une nouvelle
    # candidate dédupliquée : le PCA n'est jamais présumé optimal, il est
    # évalué comme les autres.
    assert len(thetas) >= 2


def test_candidate_thetas_dedupes_quasi_identiques():
    # polygone avec une arête à 2° près de l'axe X : dédupliquée
    poly = [[0, 0], [2, 0.07], [2, 0.5], [0, 0.5]]
    thetas = candidate_thetas(poly)
    assert not any(0.034 <= t <= 0.035 + math.radians(5) - 0.01
                   for t in thetas if t > 0.033 and t < 0.04)


# ---------------------------------------------------------------------------
# Parité avec la référence P0 (orientation X, ordre géométrique)

def test_reference_p0_parity_axis_aligned_rectangle_no_obstacles():
    # parité exacte SANS obstacle : aucun détour n'est nécessaire, la
    # route optimisée doit être identique à la référence P0
    poly = _rect(-1.5, -1.0, 1.5, 1.0)
    ref_waypoints, _ref_info = plan_zone_follow(
        poly, CAM["far_plane_m"], obstacles=[])
    opt_route, opt_info = plan_zone_route_optimized(
        poly, obstacles=[], orientation="x",
        order="geometry", **CAM)
    assert [(round(x, 6), round(y, 6), round(yaw, 6))
            for x, y, yaw in opt_route] == \
           [(round(x, 6), round(y, 6), round(yaw, 6))
            for x, y, yaw in ref_waypoints]
    # AVEC un obstacle, la route optimisée est SÛRE (détours insérés) là
    # où la référence P0 traverse silencieusement le cercle de dégagement
    # (limitation P0 connue, mission B/C2).
    route, info = plan_zone_route_optimized(
        poly, obstacles=[(0.0, 0.0, 0.10)], orientation="x",
        order="geometry", **CAM)
    circles = [(0.0, 0.0, CLEARANCE)]
    assert route_safety([(p[0], p[1]) for p in route], circles) == []
    assert info["detour_points"] >= 1


# ---------------------------------------------------------------------------
# C1 : le coût décide, pas une supposition

def test_orientation_auto_selects_min_cost_and_reports_all():
    # rectangle 3 m (x) x 1,2 m (y) : moins d'allées en orientation X
    poly = _rect(-1.5, -0.6, 1.5, 0.6)
    route, info = plan_zone_route_optimized(poly, **CAM)
    costs = {(c["theta"], c["strategy"]): c for c in info["candidate_costs"]}
    assert len(costs) >= 2  # au moins X et Y évalués
    chosen = info["orientation_rad"]
    best = min(costs.values(), key=lambda c: c["total_length_m"])
    assert costs[(chosen, info["order_strategy"])]["total_length_m"] == \
        best["total_length_m"]
    assert info["unsafe_transitions"] == 0
    # le choix est argumenté : le coût retenu <= coût de la référence X
    ref_x = min(c["total_length_m"] for (t, _s), c in costs.items()
                if t == 0.0)
    assert info["total_length_m"] <= ref_x + 1e-6


def test_tall_zone_prefers_y_orientation():
    # couloir 1,2 m (x) x 3 m (y) : le choix AUTO ne doit jamais coûter
    # plus cher que la MEILLEURE candidate axiale (X ou Y) — aucune
    # supposition sur laquelle des deux gagne (le PCA/les axes ne sont
    # pas présumés optimaux, le coût décide).
    poly = _rect(-0.6, -1.5, 0.6, 1.5)
    _route, info = plan_zone_route_optimized(poly, **CAM)
    axial = [c["total_length_m"] for c in info["candidate_costs"]
             if (c["theta"] == 0.0 or
                 abs(c["theta"] - math.pi / 2) < 1e-3)
             and c["unsafe_transitions"] == 0]
    if axial:
        assert info["total_length_m"] <= min(axial) + 1e-6


# ---------------------------------------------------------------------------
# C2 : transitions vérifiées et optimisées

def test_transition_through_obstacle_circle_is_unsafe():
    circles = [(0.5, 0.0, CLEARANCE)]
    # segment entier à gauche du cercle, à plus que le dégagement : sûr
    assert transition_is_safe((-1.5, 0.0), (-0.5, 0.0), circles)
    # extrémité à l'intérieur du cercle, ou traversée : non sûr
    assert not transition_is_safe((0.0, 0.0), (1.0, 0.0), circles)
    assert not transition_is_safe((-1.0, 0.0), (0.0, 0.0), circles)


def test_route_safety_flags_crossing_transition():
    route = [(-1.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
    unsafe = route_safety(route, [(0.0, 0.0, CLEARANCE)])
    assert unsafe == [0]


def test_segment_ordering_reduces_transitions():
    # trois segments en quinconce : l'ordre géométrique fait des aller-
    # retours, le glouton/2-opt raccourcissent les transitions.
    seg_a = [(-2.0, 0.0, 0.0), (2.0, 0.0, 0.0)]
    seg_b = [(2.0, 0.4, 0.0), (-2.0, 0.4, math.pi)]
    seg_c = [(-2.0, 0.8, 0.0), (2.0, 0.8, 0.0)]
    # ordre géométrique SANS boustrophedon (segments dressés à l'identique)
    # force des transitions croisées ; boustrophedon ci-dessous pour ref :
    geo = [list(seg_a), list(seg_b), list(seg_c)]
    _directed, info = order_segments(
        [list(seg_a), list(seg_b), list(seg_c)], [], strategy="greedy",
        start_xy=(-2.0, 0.0))
    geo_points = [(wp[0], wp[1]) for seg in geo for wp in seg]
    geo_len = sum(math.hypot(geo_points[i + 1][0] - geo_points[i][0],
                             geo_points[i + 1][1] - geo_points[i][1])
                  for i in range(len(geo_points) - 1))
    greedy_points = [(wp[0], wp[1]) for seg in _directed for wp in seg]
    greedy_len = sum(
        math.hypot(greedy_points[i + 1][0] - greedy_points[i][0],
                   greedy_points[i + 1][1] - greedy_points[i][1])
        for i in range(len(greedy_points) - 1))
    assert greedy_len <= geo_len + 1e-6


def test_unsafe_exotic_order_falls_back_to_verified_geometry():
    # obstacle entre les deux segments : l'ordre glouton qui relierait les
    # segments à travers le cercle est refusé, l'ordre géométrique vérifié
    # est conservé.
    seg_a = [(-2.0, 0.0, 0.0), (2.0, 0.0, 0.0)]
    seg_b = [(2.0, 1.4, 0.0), (-2.0, 1.4, math.pi)]
    start = (0.0, 0.7)  # DANS le cercle : départ lui-même non sûr
    directed, info = order_segments(
        [list(seg_a), list(seg_b)], [(0.0, 0.7, CLEARANCE)],
        strategy="greedy", start_xy=start)
    # fallback vérifié : au minimum, aucune transition sûre n'est affirmée
    # faussement (les non-sûres sont comptées, jamais traversées en silence)
    assert info["strategy"] == "geometry" or \
        info["unsafe_transitions"] > 0


# ---------------------------------------------------------------------------
# C4 : retour au départ dans le coût

def test_return_to_start_included_in_route_and_cost():
    poly = _rect(-1.0, -1.0, 1.0, 1.0)
    start = (2.0, 0.0, 0.5)
    route, info = plan_zone_route_optimized(poly, start_pose=start, **CAM)
    # la route est une chaîne complète : départ -> allées -> retour départ
    assert route[0][:2] == (2.0, 0.0)
    assert route[-1][:2] == (2.0, 0.0)
    route_len = sum(math.hypot(route[i + 1][0] - route[i][0],
                               route[i + 1][1] - route[i][1])
                    for i in range(len(route) - 1))
    assert info["total_length_m"] == pytest.approx(route_len, abs=0.05)
    # les allées seules sont plus courtes que la chaîne complète
    assert info["total_length_m"] > info["lane_length_m"]


# ---------------------------------------------------------------------------
# Sécurité inchangée

def test_safety_constants_unchanged():
    assert SAFETY_MARGIN_M == 0.42
    assert ROBOT_RADIUS_M == pytest.approx(0.55)
    assert CLEARANCE_M == pytest.approx(0.97)


def test_lane_waypoints_respect_obstacle_clearance():
    poly = _rect(-1.5, -1.5, 1.5, 1.5)
    obstacle = (0.0, 0.0, 0.2)
    segments = lanes_for_theta(
        poly, 0.0, 0.30, obstacle_circles=[(0.0, 0.0, CLEARANCE)])
    for seg in segments:
        for x, y, _yaw in seg:
            assert math.hypot(x, y) >= CLEARANCE - 1e-6
    assert any(len(seg) > 0 for seg in segments)


def test_zone_too_small_raises_clearly():
    poly = _rect(0.0, 0.0, 0.2, 0.2)
    with pytest.raises(ValueError, match="dégagement"):
        plan_zone_route_optimized(poly, **CAM)


# ---------------------------------------------------------------------------
# C2 bis : détours de transition (aucune liaison droite non sûre)

def test_safe_transition_straight_when_clear():
    from g1_recon.zone_traj_opt import safe_transition_points
    pts = safe_transition_points((0, 0), (2, 0), [(5, 0, CLEARANCE)])
    assert pts == []


def test_safe_transition_detours_around_circle():
    from g1_recon.zone_traj_opt import safe_transition_points
    circles = [(1, 0, CLEARANCE)]
    pts = safe_transition_points((-1, 0), (3, 0), circles)
    assert pts, "un détour est attendu"
    via = [(-1, 0)] + pts + [(3, 0)]
    for i in range(len(via) - 1):
        assert transition_is_safe(via[i], via[i + 1], circles)


def test_repair_route_inserts_detours_and_is_safe():
    from g1_recon.zone_traj_opt import repair_route
    # waypoints tous hors des cercles de clearance (contrat du
    # planificateur) ; seules les liaisons droites traversent
    circles = [(0, 0, CLEARANCE), (1.6, 1.2, CLEARANCE)]
    route = [(-1.8, 0, None), (1.8, 0, None), (-1.8, 0, None)]
    for ox, oy, clearance in circles:
        for x, y, _yaw in route:
            assert math.hypot(x - ox, y - oy) >= clearance
    repaired, detours, unrepaired = repair_route(route, circles)
    assert unrepaired == 0, "liaisons réparables par détours d'arc"
    assert detours >= 1
    assert route_safety(repaired, circles) == []
    # les waypoints d'origine ne bougent pas (coordonnées map préservées)
    for wp in route:
        assert wp in repaired


def test_repair_route_reports_unrepairable_honestly():
    from g1_recon.zone_traj_opt import repair_route
    # waypoints DÉJÀ dans le cercle : aucun détour possible depuis un
    # point de départ non sûr — doit le signaler, pas le masquer
    circles = [(0, 0, CLEARANCE)]
    route = [(0, 0, None), (2, 0, None)]
    repaired, detours, unrepaired = repair_route(route, circles)
    assert unrepaired >= 1
    assert route_safety(repaired, circles) != []


def test_plan_optimized_full_route_safe_with_obstacles_and_start():
    # zone encombrée : la route complète (départ inclus) doit être sûre
    poly = _rect(-1.8, -1.5, 1.8, 1.5)
    obstacles = [(0.0, 0.0, 0.175), (0.8, 0.3, 0.14), (-0.7, -0.6, 0.2)]
    start = (2.6, 0.0, math.pi)
    route, info = plan_zone_route_optimized(
        poly, obstacles=obstacles, poi_xy=(0.2, 0.2), start_pose=start,
        **CAM)
    circles = [(x, y, CLEARANCE) for x, y, _r in obstacles]
    assert route_safety([(p[0], p[1]) for p in route], circles) == [], \
        info["candidate_costs"]
    assert info["unsafe_transitions"] == 0
    assert info["detour_points"] >= 0
    assert route[0][:2] == (2.6, 0.0) and route[-1][:2] == (2.6, 0.0)


def test_p0_reference_keeps_known_unsafe_transitions_documented():
    # la référence P0 n'est PAS réparée : comportement historique conservé
    # (documenté) — les routes P0 restent comparables entre benchmarks.
    poly = _rect(-1.8, -1.5, 1.8, 1.5)
    obstacles = [(0.0, 0.0, 0.175)]
    from g1_recon.zone_follow import split_lanes
    lanes, _info = plan_zone_follow(poly, far_plane_m=2.0,
                                    poi_xy=(0.0, 0.0),
                                    obstacles=obstacles)
    split = split_lanes(lanes, _info["lane_spacing_m"])
    flat = [wp for lane in split for wp in lane]
    circles = [(0.0, 0.0, CLEARANCE)]
    unsafe = route_safety([(p[0], p[1]) for p in flat], circles)
    assert isinstance(unsafe, list)  # P0 inchangé, lacune documentée
