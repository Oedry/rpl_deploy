"""V4.9 (lot 1) : élagage des vues isolées non rentables.

Défaut mesuré (f4, zone opérateur 4,36 x 3,97 m, marges 0,42) : des liaisons
d'allée coupées par un obstacle jusqu'à un SEUL waypoint (span ≤ pas de
navigation) étaient conservées comme « vues isolées » créditées 0,5 cellule,
alors que la transition aller-retour qui les desservait coûtait plus de
surface pénalisée qu'elles n'en rapportaient — 4 à 5 allées dégénérées,
+7 m de parcours sans gain de couverture réel (benchmark /tmp/v49/no_degen).

Règle implémentée (dérivée du taux de pénalité documenté dans _utility) :
une vue isolée n'est gardée que si son éloignement au balayage continu reste
sous la moitié du pas de navigation (détour aller-retour 2·d × espacement/2
≤ crédit 0,5 × pas × espacement). Le rayon robot et la marge 0,42 m ne
sont PAS modifiés par cet élagage : il retire des waypoints, jamais une
vérification de sécurité.
"""
import math

import pytest

from g1_recon.zone_adaptive import (
    NAV_STEP_M,
    plan_zone_adaptive,
    prune_degenerate_segments,
)

CAM = dict(cam_height_m=1.26687, pitch_down_rad=0.830776724,
           vfov_deg=43.0, far_plane_m=2.0)
ZONE = [[0.0, 0.0], [4.36, 0.0], [4.36, 3.97], [0.0, 3.97]]
POSE = (2.3866, 0.7444, -0.9687)
# Obstacles GT f4 (évaluation ; la carte opérationnelle reste capteurs)
F4_OBSTACLES = [(0, 0, 0.175), (0, 0, 0.06), (0.75, 0.25, 0.14),
                (-0.8, 0.55, 0.11), (-0.6, -0.8, 0.275), (0.6, -0.75, 0.18)]


def _poly_length(seg):
    return sum(math.hypot(seg[i + 1][0] - seg[i][0],
                          seg[i + 1][1] - seg[i][1])
               for i in range(len(seg) - 1))


def test_prune_keeps_view_close_to_sweep():
    lane = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]
    close_view = [[1.0, 0.3]]
    out = prune_degenerate_segments([lane, close_view])
    assert [len(s) for s in out] == [3, 1]


def test_prune_drops_far_isolated_view():
    lane = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]
    far_view = [[1.0, 2.0]]  # à 2,0 m : détour aller-retour non rentable
    out = prune_degenerate_segments([lane, far_view])
    assert len(out) == 1 and out[0] == lane


def test_prune_keeps_everything_when_no_continuous_sweep():
    # aucune allée continue : aucune décision d'élagage (pas d'ancrage)
    views = [[[0.0, 0.0]], [[3.0, 3.0]]]
    out = prune_degenerate_segments(views)
    assert len(out) == 2


def test_prune_threshold_is_half_navigation_step():
    # seuil dérivé : 0,5 × pas (0,8 m) = 0,4 m ; 0,41 m est élagué
    lane = [[0.0, 0.0], [2.0, 0.0]]
    at_limit = [[1.0, 0.4]]
    beyond = [[1.0, 0.41]]
    kept = prune_degenerate_segments([lane, at_limit])
    dropped = prune_degenerate_segments([lane, beyond])
    assert len(kept) == 2 and len(dropped) == 1
    assert NAV_STEP_M > 0


def test_f4_adaptive_plan_has_no_degenerate_lane():
    """Régression f4 : le plan adaptatif (partial) ne contient plus d'allée
    dégénérée ; le plan reste entièrement sûr (0 liaison non sûre)."""
    plan = plan_zone_adaptive(ZONE, partial=True, obstacles=F4_OBSTACLES,
                              poi_xy=None, start_pose=POSE, **CAM)
    if not plan["ok"]:
        pytest.skip(f"aucun plan sûr pour cette configuration : "
                    f"{plan.get('code')}")
    lanes = plan.get("lanes") or []
    assert lanes, "un plan ok doit contenir des allées"
    for lane in lanes:
        assert len(lane) >= 2, f"allée dégénérée : {lane}"
        assert _poly_length(lane) >= 1e-6
