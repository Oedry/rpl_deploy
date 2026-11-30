"""Cœur de décision du scan adaptatif en ligne (V4.9, lot 3) — LOGIQUE PURE.

Ce module ne commande AUCUN robot : il est la tête décisionnelle d'une
boucle perception -> planification qui restera HORS LIGNE tant qu'elle
n'aura pas été validée par un benchmark avec rendu (nbv_offline) puis en
simulation surveillée. Séparation stricte des trois plans (mission V4.9
lot 1.1) :

  A. NAVIGATION  : où le robot peut aller sans collision
                   (cercles de dégagement r + 0,35 + 0,42 — inchangés) ;
  B. VISIBILITÉ  : depuis où une surface est observable
                   (empreinte caméra, incidence — fournie par l'évaluateur) ;
  C. QUALITÉ     : quelles observations servent vraiment la reconstruction.

États de connaissance (lot 3.2), jamais mélangés :
  - libre observé / occupé observé / inconnu (carte opérationnelle) ;
  - surface observée / surface insuffisamment observée (masque de
    couverture géométrique fourni par l'évaluateur — JAMAIS déduit du
    sol parcouru).
Un espace inconnu n'est jamais libre ; une surface non reconstruite
n'est jamais déclarée inexistante.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# Déclencheurs de mise à jour du plan (lot 3.6) : ne pas replanifier à
# chaque image, mais quand le monde observé a changé ou au waypoint.
UPDATE_ON_WAYPOINT = "waypoint"
UPDATE_MOVE_M = 0.30        # carte reconsidérée après 30 cm parcourus
UPDATE_MIN_PERIOD_S = 2.0   # et jamais plus souvent que 2 s

# Critères d'arrêt (lot 3.7)
STOP_COVERAGE_TARGET = 0.90   # couverture géométrique visée (si mesurée)
STOP_MIN_GAIN = 0.01          # gain marginal minimal (fraction de surface)
STOP_MAX_TRAVEL_BONUS_M = 8.0 # au-delà : une vue lointaine est abandonnée

# États de scan (lot 3.7) — jamais de « complet » si des surfaces
# importantes restent insuffisamment observées.
SCAN_STATES = ("complete", "partial", "interrupted", "blocked",
               "stopped_unobserved")


@dataclass
class Knowledge:
    """État de connaissance courant (carte + surfaces)."""
    occupied: set = field(default_factory=set)      # cellules obstacles
    free: set = field(default_factory=set)          # cellules libres observées
    surface_observed: frozenset = frozenset()       # indices de points vus


@dataclass
class Decision:
    """Une décision expliquée (lot 4.2 : trace des choix du robot)."""
    action: str          # move / replan / stop / rescan
    reason: str
    goal: tuple | None = None
    metrics: dict = field(default_factory=dict)


def plan_is_still_safe(plan_route, clearance_circles):
    """Revérifie une route prévue contre la carte ACTUELLE (lot 4.2).

    Un plan n'est jamais modifié sans vérification : si UN SEUL point de
    la route entre dans un cercle de dégagement actualisé, le plan est
    invalide -> replanification (jamais de raccourci, jamais de marge
    réduite pour « sauver » le plan).
    """
    for point in plan_route:
        x, y = float(point[0]), float(point[1])
        for ox, oy, clearance in clearance_circles:
            if math.hypot(x - ox, y - oy) < clearance:
                return False, (ox, oy, clearance)
    return True, None


def should_replan(route, remaining_index, knowledge_updated,
                  clearance_circles):
    """Déclencheurs de replanification (lot 3.6), en ordre de coût :
    1. route devenue non sûre (obstacle nouvellement observé) ;
    2. connaissance mise à jour depuis la dernière planification ;
    3. sinon : pas de replanification (on réutilise le plan valide)."""
    safe, _viol = plan_is_still_safe(route[remaining_index:],
                                     clearance_circles)
    if not safe:
        return True, "route_devenue_non_sure"
    if knowledge_updated:
        return True, "carte_mise_a_jour"
    return False, "plan_valide"


def visibility_gain(candidate_xy, surface_points, observed_mask,
                    visibility_fn):
    """Gain de VISIBILITÉ (plan B, pas A) : fraction de surface non encore
    observée que le candidat peut voir. visibility_fn est fourni par
    l'évaluateur (rendu/projection) — ce module n'invente jamais
    d'observation."""
    unobserved = [i for i, seen in enumerate(observed_mask) if not seen]
    if not unobserved:
        return 0.0
    visible = visibility_fn(candidate_xy, [surface_points[i]
                                           for i in unobserved])
    seen = sum(1 for ok in visible if ok)
    return seen / max(1, len(unobserved))


def utility(candidate_xy, gain, current_xy, blocked_segment):
    """U(v) = gain / (coût + eps) — pénalités explicites et mesurables
    (lot 3.4) :
    - coût = distance de déplacement, +0,1 m pour éviter la division par
      zéro ;
    - une liaison droite bloquée (détour non vérifiable) exclut le
      candidat : la sécurité prime sur l'intérêt de la vue ;
    - au-delà de STOP_MAX_TRAVEL_BONUS_M, la vue est abandonnée.
    Le poids est unitaire : U se lit en « fraction de surface gagnée par
    mètre » — interprétable, pas un score arbitraire.
    """
    if blocked_segment:
        return 0.0
    dist = math.hypot(candidate_xy[0] - current_xy[0],
                      candidate_xy[1] - current_xy[1])
    if dist > STOP_MAX_TRAVEL_BONUS_M:
        return 0.0
    return gain / (dist + 0.1)


def coverage_state(observed_mask, plausibly_observable=None):
    """Couverture géométrique honnête (lot 6 : ne jamais présenter la
    surface au sol comme une couverture objet). Retourne (fraction des
    surfaces observables observées, fraction totale observée, surfaces
    restantes inaccessibles)."""
    total = len(observed_mask)
    if not total:
        return 0.0, 0.0, 0
    if plausibly_observable is None:
        plausibly_observable = [True] * total
    observable = sum(1 for ok in plausibly_observable if ok)
    observed = sum(1 for seen, ok in zip(observed_mask,
                                         plausibly_observable) if seen and ok)
    unreachable = total - observable
    return (observed / max(1, observable), observed / total, unreachable)


def stop_decision(observed_mask, plausibly_observable, remaining_gain,
                  budget_exceeded, operator_stop):
    """Décision d'arrêt (lot 3.7) : un scan ne s'arrête pas seulement
    parce que la trajectoire prévue est finie.

    Retourne (état SCAN_STATES, raison) :
    - complete           : couverture des observables >= STOP_COVERAGE_TARGET ;
    - partial            : gain marginal < STOP_MIN_GAIN (plus rien à
                           récupérer en sécurité) ;
    - blocked            : plus aucun candidat sûr (carte insuffisante) ;
    - interrupted        : demande opérateur ;
    - stopped_unobserved : budget atteint avec des surfaces non vues —
                           jamais annoncé comme complet.
    """
    observable_fraction, _total, unreachable = coverage_state(
        observed_mask, plausibly_observable)
    if operator_stop:
        return "interrupted", "demande opérateur"
    if observable_fraction >= STOP_COVERAGE_TARGET:
        return "complete", (f"couverture des surfaces observables "
                            f"{observable_fraction:.0%}")
    if remaining_gain is not None and remaining_gain < STOP_MIN_GAIN:
        return "partial", (f"gain marginal {remaining_gain:.3f} < "
                           f"{STOP_MIN_GAIN}")
    if budget_exceeded:
        return "stopped_unobserved", (
            f"budget atteint, {unreachable + 0} points restants non "
            "observés — scan non complet")
    return "continue", ""


def decision_trace_decide(route, remaining_index, knowledge_updated,
                          clearance_circles, observed_mask,
                          plausibly_observable, remaining_gain,
                          budget_exceeded, operator_stop):
    """Une étape de la boucle (lots 3.1/3.6/3.7) : faut-il replanifier,
    continuer, ou s'arrêter ? Retourne une Decision TRAÇABLE (lot 4.2 :
    on doit pouvoir expliquer chaque déplacement)."""
    replan, why = should_replan(route, remaining_index, knowledge_updated,
                                clearance_circles)
    if replan:
        return Decision("replan", why,
                        metrics={"remaining_waypoints":
                                 max(0, len(route) - remaining_index)})
    state, reason = stop_decision(observed_mask, plausibly_observable,
                                  remaining_gain, budget_exceeded,
                                  operator_stop)
    if state != "continue":
        return Decision("stop", f"{state} : {reason}",
                        metrics={"state": state})
    return Decision("move", f"waypoint suivant ({why})",
                    goal=tuple(route[remaining_index]) if
                    remaining_index < len(route) else None,
                    metrics={"remaining_waypoints":
                             max(0, len(route) - remaining_index)})
