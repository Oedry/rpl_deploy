"""V4.9 (lot 3) : cœur de décision du scan adaptatif — logique pure.

Séparation navigation / visibilité / qualité, états de connaissance,
déclencheurs de replanification, critères d'arrêt, trace de décisions.
Aucun de ces tests ne commande de mouvement : le module n'est PAS branché
en ligne (benchmark de rendu requis avant, cf. docs/DECISIONS.md).
"""
import math

from g1_recon.adaptive_scan import (
    Decision,
    STOP_COVERAGE_TARGET,
    STOP_MIN_GAIN,
    coverage_state,
    decision_trace_decide,
    plan_is_still_safe,
    should_replan,
    stop_decision,
    utility,
    visibility_gain,
)

CIRCLES = [(0.0, 0.0, 1.0)]  # un cercle de dégagement au centre


def test_plan_route_invalidation_detects_new_obstacle():
    route = [(3.0, 0.0), (2.0, 0.0), (1.5, 0.0)]
    safe, _ = plan_is_still_safe(route, CIRCLES)
    assert safe
    # un nouvel obstacle observé sur la route restante -> invalide
    grown = CIRCLES + [(1.2, 0.0, 0.5)]
    safe, viol = plan_is_still_safe(route[1:], grown)
    assert not safe and viol[0] == 1.2


def test_should_replan_triggers_on_safety_first():
    route = [(3.0, 0.0), (2.0, 0.0), (1.5, 0.0)]
    grown = CIRCLES + [(1.2, 0.0, 0.5)]
    replan, why = should_replan(route, 1, False, grown)
    assert replan and why == "route_devenue_non_sure"
    replan, why = should_replan(route, 1, True, CIRCLES)
    assert replan and why == "carte_mise_a_jour"
    replan, why = should_replan(route, 1, False, CIRCLES)
    assert not replan and why == "plan_valide"


def test_visibility_gain_counts_only_unobserved():
    pts = [(0.0, 0.0, 0.5)] * 4
    mask = [True, True, False, False]
    seen_all = lambda xy, targets: [True] * len(targets)
    assert visibility_gain((1.0, 1.0), pts, mask, seen_all) == 1.0
    seen_half = lambda xy, targets: [False, True]
    assert visibility_gain((1.0, 1.0), pts, mask, seen_half) == 0.5
    assert visibility_gain((1.0, 1.0), pts, [True] * 4, seen_all) == 0.0


def test_utility_prefers_close_useful_view_and_excludes_blocked():
    u_close = utility((1.0, 0.0), 0.4, (0.0, 0.0), False)
    u_far = utility((5.0, 0.0), 0.4, (0.0, 0.0), False)
    assert u_close > u_far
    assert utility((1.0, 0.0), 0.9, (0.0, 0.0), True) == 0.0
    assert utility((20.0, 0.0), 0.9, (0.0, 0.0), False) == 0.0
    # lisible : fraction de surface par mètre
    assert 0.0 < u_close < 0.4 / 0.1


def test_coverage_state_distinguishes_observable_and_unknown():
    mask = [True, True, False, False]
    observable = [True, True, True, False]  # le 4e est inaccessible
    obs_frac, total_frac, unreachable = coverage_state(mask, observable)
    assert abs(obs_frac - 2 / 3) < 1e-9   # 2 vus / 3 observables
    assert total_frac == 0.5     # 2 vus / 4 réels : honnêteté
    assert unreachable == 1


def test_stop_decision_states():
    # complet : couverture observable au seuil
    state, _ = stop_decision([True] * 9 + [False], [True] * 10,
                             None, False, False)
    assert state == "complete"
    # partiel : plus de gain récupérable
    state, _ = stop_decision([True, True, False], [True] * 3, 0.001,
                             False, False)
    assert state == "partial" and STOP_MIN_GAIN == 0.01
    # budget atteint avec surfaces non vues : JAMAIS annoncé complet
    state, _ = stop_decision([True, False, False], [True] * 3, 0.5,
                             True, False)
    assert state == "stopped_unobserved"
    # opérateur : interrompu
    state, _ = stop_decision([False] * 5, [True] * 5, 0.5, False, True)
    assert state == "interrupted"


def test_decision_trace_explains_each_step():
    route = [(3.0, 0.0), (2.0, 0.0), (1.5, 0.0)]
    mask = [True] * 5 + [False] * 5   # surfaces restantes à observer
    d = decision_trace_decide(route, 1, False, CIRCLES,
                              mask, None, 0.5, False, False)
    assert isinstance(d, Decision) and d.action == "move"
    assert d.goal == (2.0, 0.0) and "waypoint" in d.reason
    grown = CIRCLES + [(1.2, 0.0, 0.5)]
    d = decision_trace_decide(route, 1, False, grown,
                              [True] * 10, None, 0.0, False, False)
    assert d.action == "replan" and d.reason == "route_devenue_non_sure"
    d = decision_trace_decide(route, 2, False, CIRCLES,
                              [True] * 10, None, 0.0, False, False)
    assert d.action == "stop" and d.metrics["state"] in (
        "complete", "partial", "stopped_unobserved", "interrupted", "blocked")
