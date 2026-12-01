"""Plan de scan détaillé OBJET (V5.3 lot C) — planification HORS LIGNE.

Séparation explicite exigée par la mission :
- déplacement sûr : chaque position candidate et chaque transition est
  vérifiée contre les cercles de dégagement issus de la politique partagée ;
- vues : candidats azimuts × reculs ; la visibilité attendue est évaluée
  avec les intrinsics RÉELS de la caméra (sphere_in_field) — pas un
  simple orbite fixe déclarée « active » ;
- ordonnancement : glouton gain/coût avec diversité azimutale.

HONNÊTETÉ : ce module planifie hors ligne à partir de la carte capteur
(obstacles [(x, y, r_physique)] et centre cible estimé). La réévaluation
EN LIGNE (mise à jour de la visibilité après chaque vue acquise) n'est
PAS implémentée : `rescore_sequence` expose l'interface de branchement
futur, aucun comportement adaptatif en ligne n'est prétendu ici.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from g1_recon.viewpoint_planner import sphere_in_field
from g1_recon.safety_geometry import CLEARANCE_M

CLEARANCE_INFLATION_M = CLEARANCE_M
CAM_HEIGHT_M = 1.26687        # pose réelle mesurée (docs/DECISIONS.md)
PITCH_DOWN_RAD = 0.830776724


@dataclass
class ObjectViewpoint:
    x: float
    y: float
    yaw: float
    standoff_m: float
    sees_target: bool


@dataclass
class ObjectScanPlan:
    poi_xy: Tuple[float, float]
    target_center_xyz: Tuple[float, float, float]
    viewpoints: List[ObjectViewpoint] = field(default_factory=list)
    segments_safe: bool = True
    return_safe: bool = True
    azimuth_coverage_deg: float = 0.0
    status: str = "planned_offline"   # planned_offline | no_safe_viewpoint
    reason: str = ""

    @property
    def feasible(self) -> bool:
        return bool(self.viewpoints) and self.segments_safe


def _clearance_circles(obstacles_phys) -> List[Tuple[float, float, float]]:
    """Cercles de dégagement depuis les rayons PHYSIQUES (une seule
    inflation : r + 0,77 m — le défaut V5.3 de double inflation est la
    raison d'être de cette fonction centralisée)."""
    return [(float(x), float(y), float(r) + CLEARANCE_INFLATION_M)
            for x, y, r in obstacles_phys]


def _segment_clear(a, b, circles, samples=24) -> bool:
    ax, ay = a
    bx, by = b
    for i in range(samples + 1):
        t = i / samples
        x, y = ax + (bx - ax) * t, ay + (by - ay) * t
        for ox, oy, c in circles:
            if math.hypot(x - ox, y - oy) < c - 1e-9:
                return False
    return True


def _point_clear(p, circles) -> bool:
    return all(math.hypot(p[0] - ox, p[1] - oy) >= c - 1e-9
               for ox, oy, c in circles)


def generate_object_viewpoints(
        poi_xy, target_center_xyz, target_radius_m, obstacles_phys,
        standoffs_m: Sequence[float], azimuth_step_deg: float = 45.0,
        hfov_deg: float = 55.0, vfov_deg: float = 43.0,
        min_depth_m: float = 0.30,
        camera_offset_xy_m: Sequence[float] = (0.0576, 0.0175),
) -> List[ObjectViewpoint]:
    """Candidats sûrs dont la caméra voit la sphère cible (intrinsics réels).

    Les reculs multiples jouent le rôle d'élévations accessibles avec la
    caméra de tête à pitch fixe (plus proche = incidence plus rasante sur
    l'objet, plus loin = vue plongeante) — aucune élévation de caméra
    inventée : la hauteur/pitch sont ceux du modèle, non modifiables.
    """
    circles = _clearance_circles(obstacles_phys)
    max_clearance = max((c for _, _, c in circles), default=0.0)
    out = []
    for standoff in standoffs_m:
        if standoff < max_clearance + 0.02:
            continue  # jamais plus près que la politique de dégagement
        n = max(4, int(round(360.0 / azimuth_step_deg)))
        for k in range(n):
            az = 2.0 * math.pi * k / n
            bx = poi_xy[0] + standoff * math.cos(az)
            by = poi_xy[1] + standoff * math.sin(az)
            if not _point_clear((bx, by), circles):
                continue
            # la caméra de tête (offset du mounting) doit voir la cible
            yaw = math.atan2(target_center_xyz[1] - by,
                             target_center_xyz[0] - bx)
            cx = bx + camera_offset_xy_m[0] * math.cos(yaw) \
                - camera_offset_xy_m[1] * math.sin(yaw)
            cy = by + camera_offset_xy_m[0] * math.sin(yaw) \
                + camera_offset_xy_m[1] * math.cos(yaw)
            sees = sphere_in_field(
                (cx, cy, CAM_HEIGHT_M), target_center_xyz, target_radius_m,
                vfov_deg, hfov_deg, min_depth_m)
            out.append(ObjectViewpoint(x=bx, y=by, yaw=yaw,
                                       standoff_m=standoff, sees_target=sees))
    return out


def rescore_sequence(viewpoints, poi_xy, current_xy,
                     covered_azimuths_deg: Sequence[float] = (),
                     azimuth_step_deg: float = 45.0,
                     ) -> List[Tuple[float, ObjectViewpoint]]:
    """Interface de réévaluation (branchement NBV en ligne futur).

    Retourne les candidats triés par utilité U = gain / (coût + eps) où le
    gain est la diversité azimutale restante (vues déjà couvertes
    pénalisées) et le coût le déplacement. HORS LIGNE : l'appelant fournit
    la couverture réellement mesurée après acquisition.
    """
    covered = list(covered_azimuths_deg)
    scored = []
    for vp in viewpoints:
        az = math.degrees(math.atan2(vp.y - poi_xy[1],
                                     vp.x - poi_xy[0])) % 360.0
        gain = 0.0 if any(abs(az - c) < azimuth_step_deg * 0.5 or
                          abs(az - c) > 360.0 - azimuth_step_deg * 0.5
                          for c in covered) else 1.0
        travel = math.hypot(vp.x - current_xy[0], vp.y - current_xy[1])
        scored.append((gain / (travel + 0.1), vp))
    scored.sort(key=lambda t: -t[0])
    return scored


def plan_object_detail_scan(
        poi_xy, target_center_xyz, target_radius_m, obstacles_phys,
        start_pose, standoffs_m: Optional[Sequence[float]] = None,
        azimuth_step_deg: float = 45.0, hfov_deg: float = 55.0,
        vfov_deg: float = 43.0, min_depth_m: float = 0.30,
) -> ObjectScanPlan:
    """Construit la séquence de vues sûres maximisant la couverture azimutale
    de l'objet à déplacement raisonnable.

    - aucune vue au-delà du dégagement (r + 0,77 m) ;
    - chaque transition start->v1->v2... vérifiée segment par segment ;
    - le retour au départ est vérifié explicitement (retour alternatif non
      implémenté : False honnête si le segment direct est bloqué) ;
    - aucun point de vue inutile (hors champ caméra) n'est retenu.
    """
    if standoffs_m is None:
        max_clearance = max((float(r) for _, _, r in obstacles_phys),
                            default=0.0) + CLEARANCE_INFLATION_M
        standoffs_m = (max_clearance + 0.05, max_clearance + 0.25,
                       max_clearance + 0.45)
    circles = _clearance_circles(obstacles_phys)
    candidates = generate_object_viewpoints(
        poi_xy, target_center_xyz, target_radius_m, obstacles_phys,
        standoffs_m, azimuth_step_deg, hfov_deg, vfov_deg, min_depth_m)
    plan = ObjectScanPlan(poi_xy=(float(poi_xy[0]), float(poi_xy[1])),
                          target_center_xyz=tuple(
                              float(v) for v in target_center_xyz))
    visible = [c for c in candidates if c.sees_target]
    if not visible:
        plan.status = "no_safe_viewpoint"
        plan.reason = ("no safe camera position sees the target with the "
                       f"real intrinsics and the {CLEARANCE_INFLATION_M:.2f} "
                       "m clearance policy")
        return plan

    # glouton : depuis le départ, choisir à chaque pas la vue visible qui
    # maximise U = gain_azimut / (déplacement + eps), transition sûre.
    start = (float(start_pose[0]), float(start_pose[1]))
    remaining = list(visible)
    covered_az: List[float] = []
    current = start
    order: List[ObjectViewpoint] = []
    segments_safe = True

    def _azimuth(vp):
        return math.degrees(math.atan2(vp.y - poi_xy[1],
                                       vp.x - poi_xy[0])) % 360.0

    def _gain(vp):
        az = _azimuth(vp)
        covered = any(abs(az - c) < azimuth_step_deg * 0.5 or
                      abs(az - c) > 360.0 - azimuth_step_deg * 0.5
                      for c in covered_az)
        return 0.0 if covered else 1.0

    while remaining:
        blocked = [vp for vp in remaining
                   if not _segment_clear(current, (vp.x, vp.y), circles)]
        with_gain = [vp for vp in remaining if _gain(vp) > 0.0]
        reachable_gain = [vp for vp in with_gain if vp not in blocked]
        if reachable_gain:
            best = min(reachable_gain,
                       key=lambda vp: -(_gain(vp) /
                                        (math.hypot(vp.x - current[0],
                                                    vp.y - current[1])
                                         + 0.1)))
        elif with_gain:
            # du gain azimutal reste mais toute transition sûre est
            # impossible : arrêt honnête (secteur déclaré inatteignable),
            # la couverture déjà planifiée reste valide.
            segments_safe = True
            plan.reason = (plan.reason or
                           "remaining azimuths unreachable safely from "
                           "the last viewpoint")
            break
        else:
            break  # couverture azimutale atteinte : arrêt normal
        order.append(best)
        covered_az.append(_azimuth(best))
        current = (best.x, best.y)
        remaining.remove(best)
    plan.viewpoints = order
    plan.segments_safe = segments_safe
    plan.return_safe = _segment_clear(current, start, circles)
    seen = sorted(covered_az)
    # couverture azimutale : somme des pas retenus, plafonnée à 360
    plan.azimuth_coverage_deg = min(360.0, len(covered_az) * azimuth_step_deg)
    if not order:
        plan.status = "no_safe_viewpoint"
        plan.reason = plan.reason or "no safe sequence from the start pose"
    return plan
