"""Régressions V5.3 : POI perdu + rayon d'obstacle sérialisé inflaté.

Run de référence réel : zone_20261129_170919
(bag /workspace/data/bags/zone_ui_20261129_170807_887310).

Deux défauts prouvés sur ce run :
- POI : runValidate() n'envoyait pas poi_map -> zone_file poi_xy_m: [] ->
  detail_center_source="none" -> reconstruction context-only silencieuse.
- Obstacle : operator_ui sérialisait r + 0,35 + 0,42 dans le zone_file ;
  tout consommateur du zone_file (zone_route.plan_zone_route) ré-additionne
  0,77 -> dégagement effectif r + 1,54 m au lieu de r + 0,77. Avec le
  zone_file réel (obstacle 1,017 m), plan_zone_route ne produit AUCUNE
  allée (vérifié sur les données du run).

La perception elle-même est saine : replay du bag via PerceptionEngine ->
obstacle stable (0,0, 0,249 m) = socle 0,35 m de demi-largeur 0,25 m.
"""
import math

import pytest

from g1_recon.zone_reconstruct import resolve_detail_poi
from g1_recon.zone_route import (
    ROBOT_RADIUS_M,
    SAFETY_MARGIN_M,
    _clip_segment,
    plan_zone_route,
)
from g1_recon.safety_geometry import CLEARANCE_M

# Valeurs réelles du run zone_20261129_170915 (reconstruction 170919).
BBOX_F9 = (-1.2203, -1.2221, 1.3382, 1.2325)
PEDESTAL_R_PHYS = 0.249          # replay bag : obstacle stable mesuré
PEDESTAL_R_INFLATE_OLD = 1.017   # zone_file historique (ancien rayon + marge)
CAM_HEIGHT_M = 1.26687
PITCH_RAD = 0.830776724
VFOV_DEG = 43.0
FAR_PLANE_M = 6.0


# ------------------------- convention obstacle ----------------------------

def test_planner_inflates_physical_radius_once():
    """Le planificateur ajoute UNE fois (robot + marge) au rayon physique."""
    clearance = PEDESTAL_R_PHYS + ROBOT_RADIUS_M + SAFETY_MARGIN_M
    assert math.isclose(clearance, PEDESTAL_R_PHYS + CLEARANCE_M,
                        abs_tol=1e-9)
    # L'allée à l'extérieur du cercle reste entière; celle à l'intérieur
    # est coupée en deux.
    whole = _clip_segment((-2.0, 2.0), 1.25, [(0.0, 0.0, clearance)])
    assert whole == [[-2.0, 2.0]]
    clipped = _clip_segment((-2.0, 2.0), 1.20, [(0.0, 0.0, clearance)])
    assert len(clipped) == 2


def test_zone_file_physical_radius_gives_lanes_old_double_inflated_refused():
    """Même zone réelle : rayon physique -> allées ; rayon historique
    sérialisé inflaté (ré-inflaté par le planificateur) -> plus rien."""
    route_phys, _ = plan_zone_route(
        BBOX_F9, CAM_HEIGHT_M, PITCH_RAD, VFOV_DEG, FAR_PLANE_M,
        obstacles=[(0.0, 0.0, PEDESTAL_R_PHYS)])
    route_old, _ = plan_zone_route(
        BBOX_F9, CAM_HEIGHT_M, PITCH_RAD, VFOV_DEG, FAR_PLANE_M,
        obstacles=[(0.0, 0.0, PEDESTAL_R_INFLATE_OLD)])
    assert len(route_phys) > 0, "une zone raisonnable doit produire des allées"
    # sécurité inchangée : aucun waypoint dans le cercle de dégagement
    for x, y, *_ in route_phys:
        assert math.hypot(x, y) >= PEDESTAL_R_PHYS + CLEARANCE_M - 1e-6
    # double inflation historique : plus aucune allée (refus de parcours)
    assert len(route_old) == 0


# ----------------------------- contrat POI --------------------------------

def test_poi_from_zone_file_is_used():
    assert resolve_detail_poi([1.0, 2.0], None) == [1.0, 2.0]


def test_poi_cli_wins_over_zone_file():
    assert resolve_detail_poi([1.0, 2.0], (0.5, -0.5)) == [0.5, -0.5]


def test_poi_absent_is_explicit_none():
    # zone_file poi_xy_m: [] (cas exact du run 170919) -> None explicite,
    # jamais un centre placé silencieusement.
    assert resolve_detail_poi([], None) is None
    assert resolve_detail_poi(None, None) is None


def test_poi_invalid_raises_loudly():
    with pytest.raises(ValueError):
        resolve_detail_poi([float("nan"), 1.0], None)
    with pytest.raises(ValueError):
        resolve_detail_poi([1.0, float("inf")], None)
    with pytest.raises(ValueError):
        resolve_detail_poi(["abc", 1.0], None)
    with pytest.raises(ValueError):
        resolve_detail_poi(None, (float("nan"), 0.0))
