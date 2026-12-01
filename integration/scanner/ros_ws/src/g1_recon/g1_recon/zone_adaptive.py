"""Planificateur adaptatif de zone (V4.8) — multi-stratégies + scan partiel.

Problème traité (mission V4.8) : un seul parcours candidat non sûr provoque
un refus global alors qu'une trajectoire sûre — ou un scan PARTIEL de la
partie accessible — existe. Ce module CHERCHE davantage de solutions :

1. Multi-stratégies : chaque orientation candidate (X, Y, arêtes, PCA) est
   combinée à chaque ordre de visite (geometry/greedy/2opt) — réutilise
   lanes_for_theta/order_segments/_assemble_chain de zone_traj_opt SANS
   dupliquer les règles de sécurité.
2. Pose de départ (lot 4) : si la pose actuelle est dans un cercle de
   dégagement SANS être en contact (distance au centre > rayon obstacle +
   rayon robot), une SORTIE RADIALE vérifiée est planifiée vers un point
   sûr, puis le scan part de là ; le retour final rejoint la pose d'origine
   par l'entrée radiale inverse. En cas de contact réel (ou d'évasion
   impossible), refus honnête avant tout mouvement — jamais de
   téléportation.
3. Scan partiel (lot 3) : si aucun parcours complet n'est sûr, les
   segments d'allée impliqués dans des liaisons non sûres sont retirés
   itérativement (pire segment d'abord) jusqu'à obtenir un parcours
   ENTIÈREMENT vérifié. La surface couverte est ESTIMÉE géométriquement
   (longueur d'allée × espacement ; vue isolée créditée à 50 % d'une
   cellule nominale — estimation conservatrice, jamais une mesure) et la
   part exclue est attribuée aux obstacles responsables. Aucune donnée de
   ground truth n'entre ici ; les zones inconnues restent inconnues.
4. Sélection (lot 5, revue V4.9) : la COUVERTURE d'abord — meilleure
   surface couverte estimée (vues isolées comptées moitié) ; parmi les
   candidats à 5 % près, longueur totale minimale. Puis élagage marginal :
   une allée dont la surface ne paie pas le détour qu'elle coûte (taux
   MARGINAL_GAIN_RATE) est retirée, re-vérification complète à chaque
   retrait. Sous les seuils minimaux (zone configurable), refus honnête
   avec les obstacles responsables.

Sécurité INCHANGÉE : cercles = rayon obstacle + 0,35 (corps) + 0,42
(marge) ; toute transition est vérifiée (route_safety) ; un plan retourné
n'a AUCUNE liaison non sûre (unrepaired ou unsafe => pas un plan). Le
retour au départ fait partie du plan et est vérifié avant tout mouvement.
"""

from __future__ import annotations

import math

from g1_recon.zone_route import (
    LANE_OVERLAP,
    camera_ground_footprint,
    lane_spacing_m,
    ring_waypoints,
)
from g1_recon.safety_geometry import (
    CLEARANCE_M,
    ROBOT_RADIUS_M,
)
from g1_recon.zone_traj_opt import (
    NAV_STEP_M,
    TRANSITION_SAMPLE_M,
    _assemble_chain,
    _point_clearance,
    _route_length,
    candidate_thetas,
    lanes_for_theta,
    order_segments,
    route_safety,
    safe_transition_points,
)

REPOSITION_PAD_M = 0.05     # écart au-delà du cercle de dégagement
REPOSITION_STEP_DEG = 15.0  # résolution de la recherche angulaire
MIN_PARTIAL_AREA_M2 = 1.0   # en dessous : fragments non exploitables
MIN_PARTIAL_RATIO = 0.10    # 10 % de la zone sélectionnée au minimum
MAX_PARTIAL_CANDIDATES = 4  # réductions approfondies au maximum
PARTIAL_PROMISE_RATIO = 0.20  # réduction explorée si promesse > +20 %
ISOLATED_VIEW_CREDIT = 0.5  # une vue isolée compte pour une demi-cellule


def clearance_circles(obstacles):
    """[(x, y, r)] obstacles -> cercles de dégagement."""
    return [(float(x), float(y), float(r) + CLEARANCE_M)
            for x, y, r in obstacles]


def _first_violating_circle(point, circles):
    x, y = float(point[0]), float(point[1])
    for ox, oy, clearance in circles:
        if math.hypot(x - ox, y - oy) < clearance:
            return (ox, oy, clearance)
    return None


def _segment_area_m2(seg, spacing):
    """Surface balayée estimée d'un segment d'allée (longueur × espacement)."""
    length = sum(math.hypot(seg[i + 1][0] - seg[i][0],
                            seg[i + 1][1] - seg[i][1])
                 for i in range(len(seg) - 1))
    return max(length, 0.0) * spacing


def _segment_sweep_m2(seg, spacing):
    """Aire estimée d'un segment : balayage continu, ou cellule nominale
    (pas × espacement) créditée ISOLATED_VIEW_CREDIT pour une vue isolée."""
    area = _segment_area_m2(seg, spacing)
    if area <= 1e-9:  # un seul waypoint : vue isolée
        return NAV_STEP_M * spacing * ISOLATED_VIEW_CREDIT
    return area


def _poly_length(pts):
    return sum(math.hypot(pts[i + 1][0] - pts[i][0],
                          pts[i + 1][1] - pts[i][1])
               for i in range(len(pts) - 1))


def _point_polyline_distance(px, py, pts):
    """Distance min entre un point et les arêtes d'une polyline."""
    best = float("inf")
    for i in range(len(pts) - 1):
        ax, ay = pts[i][0], pts[i][1]
        bx, by = pts[i + 1][0], pts[i + 1][1]
        abx, aby = bx - ax, by - ay
        denom = abx * abx + aby * aby
        t = 0.0 if denom <= 1e-12 else max(
            0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / denom))
        d = math.hypot(px - (ax + t * abx), py - (ay + t * aby))
        if d < best:
            best = d
    return best


def prune_degenerate_segments(segments, step_m=NAV_STEP_M):
    """Élague les vues isolées non rentables (lot 1 V4.9).

    Une liaison d'allée coupée par un obstacle jusqu'à ne plus contenir
    qu'un waypoint (span ≤ pas de navigation) produit une « vue isolée » :
    sa créditation (ISOLATED_VIEW_CREDIT × pas × espacement) est souvent
    inférieure au coût marginal de la transition aller-retour qui la
    dessert, ce qui allonge le parcours sans gain de couverture réel.

    Règle (dérivée du taux marginal MARGINAL_GAIN_RATE, pas un seuil
    arbitraire) : une vue isolée n'est conservée que si son éloignement
    au point le plus proche des segments balayés reste sous la moitié du
    pas — au-delà, le détour aller-retour (2·d) coûte plus de surface
    pénalisée (2·d × espacement/2) que la vue ne rapporte (0,5 × pas ×
    espacement). Les points des vues élaguées sont réévalués jusqu'à
    stabilisation.
    """
    swept = [s for s in segments if len(s) >= 2]
    isolated = [s for s in segments if len(s) < 2]
    if not isolated:
        return list(segments)
    limit = 0.5 * step_m
    changed = True
    kept_isolated = list(isolated)
    while changed and kept_isolated:
        changed = False
        anchors = [s for s in swept]
        if not anchors:
            break  # aucun balayage continu : ne rien décider seul
        for seg in list(kept_isolated):
            p = seg[0]
            d = min(_point_polyline_distance(p[0], p[1], s) for s in anchors)
            if d > limit:
                kept_isolated.remove(seg)
                changed = True
    return swept + kept_isolated


def _nearest_circle(point, circles):
    x, y = float(point[0]), float(point[1])
    best, best_d = None, None
    for ox, oy, _clearance in circles:
        d = math.hypot(x - ox, y - oy)
        if best_d is None or d < best_d:
            best, best_d = (ox, oy), d
    return best


# ---------------------------------------------------------------------------
# Lot 4 : sortie/retour radial vérifiés quand la pose est dans un cercle

def _escape_ok(from_xy, target_xy, home_circles, circles):
    """Sortie d'un ou plusieurs cercles de dégagement contenant la pose
    (lot 4). Règles, sans exception :
    - pour chaque cercle maison : distance au centre jamais inférieure au
      PLANCHER PHYSIQUE (rayon obstacle + rayon robot 0,35 m) et jamais
      croissante vers l'obstacle (la distance ne peut que monter ou rester
      stable au départ, la sortie finale est hors du cercle) ;
    - pour tous les autres obstacles : dégagement complet (r + 0,77) sur
      tout le trajet.
    La marge de planification (0,42 m) n'est pas restaurée pendant la
    sortie — impossible puisque la pose y est déjà — mais l'enveloppe
    physique, elle, est intangible. Retourne True/False.
    """
    ax, ay = float(from_xy[0]), float(from_xy[1])
    bx, by = float(target_xy[0]), float(target_xy[1])
    length = math.hypot(bx - ax, by - ay)
    steps = max(2, int(math.ceil(length / TRANSITION_SAMPLE_M)) + 1)
    for i in range(steps + 1):
        t = i / steps
        x, y = ax + t * (bx - ax), ay + t * (by - ay)
        for hx, hy, h_clearance in home_circles:
            obst_radius = h_clearance - CLEARANCE_M
            floor = obst_radius + ROBOT_RADIUS_M
            if math.hypot(x - hx, y - hy) < floor - 1e-9:
                return False
        for cx, cy, c in circles:
            if any((cx, cy) == (hx, hy) for hx, hy, _ in home_circles):
                continue
            if math.hypot(x - cx, y - cy) < c - 1e-9:
                return False
    return True


def find_safe_start(start_xy, circles):
    """Point de repositionnement sûr le plus proche d'une pose non
    admissible (lot 4) : arc sur le cercle de dégagement majoré de
    l'obstacle fautif, hors de TOUS les cercles, et joignable par une
    sortie vérifiée (_escape_ok). Retourne (x, y) ou None."""
    home = [c for c in circles
            if math.hypot(start_xy[0] - c[0], start_xy[1] - c[1]) < c[2]]
    if not home:
        return None
    ox, oy, clearance = home[0]
    radius = clearance + REPOSITION_PAD_M
    best = None
    for k in range(int(360 / REPOSITION_STEP_DEG)):
        angle = math.radians(REPOSITION_STEP_DEG * k)
        cand = (ox + radius * math.cos(angle), oy + radius * math.sin(angle))
        if any(math.hypot(cand[0] - cx, cand[1] - cy) < c
               for cx, cy, c in circles):
            continue
        if not _escape_ok(start_xy, cand, home, circles):
            continue
        d = math.hypot(cand[0] - start_xy[0], cand[1] - start_xy[1])
        if best is None or d < best[0]:
            best = (d, cand)
    return None if best is None else best[1]


def _reposition_lane(start_xy, start_yaw, safe_pt, circles):
    """Lane robot -> point sûr (sortie vérifiée par _escape_ok, ligne
    droite échantillonnée). Retourne une liste de (x, y, yaw) ou None."""
    home = [c for c in circles
            if math.hypot(start_xy[0] - c[0], start_xy[1] - c[1]) < c[2]]
    if not _escape_ok(start_xy, safe_pt, home, circles):
        return None
    poly = [(start_xy[0], start_xy[1]), (safe_pt[0], safe_pt[1])]
    lane = []
    for i, (x, y) in enumerate(poly):
        if i + 1 < len(poly):
            tx, ty = poly[i + 1]
        else:
            tx, ty = poly[i - 1]
        yaw = math.atan2(ty - y, tx - x)
        lane.append((round(x, 4), round(y, 4), round(yaw, 4)))
    return lane


def _lane_from_points(points):
    """Formate une polyligne (x, y) en allée (x, y, yaw) — caps de suivi."""
    pts = [(float(p[0]), float(p[1])) for p in points]
    if len(pts) < 2:
        return None
    lane = []
    for i, (x, y) in enumerate(pts):
        if i + 1 < len(pts):
            tx, ty = pts[i + 1]
        else:
            tx, ty = pts[i - 1]
        yaw = math.atan2(ty - y, tx - x)
        lane.append((round(x, 4), round(y, 4), round(yaw, 4)))
    return lane


def _navigable_stats(polygon, circles, cell=0.05):
    """Aire navigable RÉELLE de la sélection (V5 lot 1) : grille fine,
    cellule libre si centre dans le polygone ET dégagement complet vis-à-vis
    de chaque cercle. Retourne (aire libre m², aire totale, aires des
    composantes connexes triées desc). Les inconnues ne sont PAS ici : ce
    calcul porte sur la sélection et les obstacles connus uniquement —
    l'UI doit présenter cette aire comme borne géométrique, pas comme
    garantie capteur."""
    x0 = min(p[0] for p in polygon)
    y0 = min(p[1] for p in polygon)
    x1 = max(p[0] for p in polygon)
    y1 = max(p[1] for p in polygon)
    nx = max(1, int(math.ceil((x1 - x0) / cell)))
    ny = max(1, int(math.ceil((y1 - y0) / cell)))
    free = [[False] * nx for _ in range(ny)]
    area_free = 0.0
    for iy in range(ny):
        y = y0 + (iy + 0.5) * cell
        for ix in range(nx):
            x = x0 + (ix + 0.5) * cell
            if not _point_in_poly(x, y, polygon):
                continue
            if all(math.hypot(x - ox, y - oy) >= c - 1e-9
                   for ox, oy, c in circles):
                free[iy][ix] = True
                area_free += cell * cell
    comps = []
    seen = [[False] * nx for _ in range(ny)]
    for iy in range(ny):
        for ix in range(nx):
            if free[iy][ix] and not seen[iy][ix]:
                stack = [(ix, iy)]
                seen[iy][ix] = True
                cells = 0
                while stack:
                    px, py = stack.pop()
                    cells += 1
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            qx, qy = px + dx, py + dy
                            if 0 <= qx < nx and 0 <= qy < ny and \
                                    free[qy][qx] and not seen[qy][qx]:
                                seen[qy][qx] = True
                                stack.append((qx, qy))
                comps.append(round(cells * cell * cell, 3))
    comps.sort(reverse=True)
    return round(area_free, 3), round(nx * ny * cell * cell, 3), comps


def _point_in_poly(x, y, polygon):
    """Ray-casting standard (polygone simple, sélection opérateur)."""
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i][0], polygon[i][1]
        x2, y2 = polygon[(i + 1) % n][0], polygon[(i + 1) % n][1]
        if (y1 > y) != (y2 > y):
            xin = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < xin:
                inside = not inside
    return inside


def _return_lane(end_xy, origin_xy, home_circle, circles):
    """Retour à la pose d'origine : chemin vérifié, l'approche finale
    radiale INTRO vers le cercle maison est permise si le robot y était
    admissible (pas de contact, distance décroissante strictement)."""
    if home_circle is None:
        pts = safe_transition_points(end_xy, origin_xy, circles)
        if pts is None:
            return None
        poly = [(end_xy[0], end_xy[1])] + list(pts or []) + \
            [(origin_xy[0], origin_xy[1])]
    else:
        # approche radiale depuis le point sur le cercle majoré
        ox, oy, clearance = home_circle
        radius = clearance + REPOSITION_PAD_M
        d = math.hypot(origin_xy[0] - ox, origin_xy[1] - oy)
        if d <= 0:
            return None
        edge = (ox + radius * (origin_xy[0] - ox) / d,
                oy + radius * (origin_xy[1] - oy) / d)
        mid = safe_transition_points(end_xy, edge, circles)
        if mid is None:
            return None
        poly = [(end_xy[0], end_xy[1])] + list(mid or []) + [edge] + \
            [(origin_xy[0], origin_xy[1])]
        # vérifie l'approche radiale finale (distance décroissante, jamais
        # de contact) et les autres cercles
        if not _radial_entry_ok(edge, origin_xy, home_circle, circles):
            return None
    lane = []
    for i, (x, y) in enumerate(poly):
        if i + 1 < len(poly):
            tx, ty = poly[i + 1]
        elif i > 0:
            tx, ty = poly[i - 1]
        else:
            tx, ty = x + 1e-6, y
        yaw = math.atan2(ty - y, tx - x)
        lane.append((round(x, 4), round(y, 4), round(yaw, 4)))
    return lane


def _radial_entry_ok(from_xy, target_xy, home_circle, circles):
    """Approche finale vers la pose d'origine située dans un cercle de
    dégagement : distance au centre strictement décroissante, jamais sous
    le PLANCHER PHYSIQUE (rayon obstacle + rayon robot), autres cercles à
    dégagement complet. La pose d'origine était admissible au sens physique
    (contrôle de contact en amont) : on y revient sans jamais créer de
    nouveau risque."""
    ox, oy, _clearance = home_circle
    ax, ay = float(from_xy[0]), float(from_xy[1])
    bx, by = float(target_xy[0]), float(target_xy[1])
    d0 = math.hypot(ax - ox, ay - oy)
    d1 = math.hypot(bx - ox, by - oy)
    if d1 >= d0:
        return False
    obst_radius = home_circle[2] - CLEARANCE_M
    floor = obst_radius + ROBOT_RADIUS_M
    length = math.hypot(bx - ax, by - ay)
    steps = max(2, int(math.ceil(length / TRANSITION_SAMPLE_M)) + 1)
    for i in range(steps + 1):
        t = i / steps
        x, y = ax + t * (bx - ax), ay + t * (by - ay)
        if math.hypot(x - ox, y - oy) < floor - 1e-9:
            return False
        for cx, cy, c in circles:
            if (cx, cy) == (ox, oy):
                continue
            if math.hypot(x - cx, y - cy) < c - 1e-9:
                return False
    return True


# ---------------------------------------------------------------------------
# Lots 2+3 : exploration multi-stratégies et réduction

def _guilty_segment_ids(full, unsafe_idx, segments):
    """Segments originaux impliqués dans des liaisons non sûres.

    Appariement par coordonnées de waypoints (les copies d'order_segments
    ne partagent pas l'identité d'objet avec les segments originaux)."""
    lookup = {}
    for s_id, seg in enumerate(segments):
        for wp in seg:
            lookup[(round(wp[0], 4), round(wp[1], 4))] = s_id
    guilty = set()
    for i in unsafe_idx:
        for pt in (full[i], full[i + 1]):
            key = (round(float(pt[0]), 4), round(float(pt[1]), 4))
            if key in lookup:
                guilty.add(lookup[key])
    if not guilty and segments:
        # liaison départ/retour pure : retire le segment le plus proche de
        # la violation (ses extrémités ne sont pas des waypoints d'allée)
        a = full[unsafe_idx[0]]
        guilty.add(min(range(len(segments)),
                       key=lambda s: math.hypot(
                           segments[s][len(segments) // 2][0] - a[0],
                           segments[s][len(segments) // 2][1] - a[1])))
    return guilty


def _evaluate(segments, theta, strategy, circles, scan_start, start_yaw,
              ring_wps):
    """Assemble un candidat complet et vérifie TOUTES ses transitions
    (route = départ -> allées -> anneau -> retour)."""
    start_pose = (scan_start[0], scan_start[1], start_yaw) \
        if scan_start is not None else None
    ordered, _oi = order_segments(segments, circles, strategy=strategy,
                                  start_xy=scan_start)
    nav, ring_lane, ret, full, det, unrep = _assemble_chain(
        ordered, ring_wps, circles, start_pose,
        start_pose or (0.0, 0.0, 0.0))
    unsafe = route_safety(full, circles)
    return {
        "theta": theta, "strategy": strategy,
        "segments": [list(s) for s in segments],
        "nav_lanes": nav, "ring_lane": ring_lane, "return_lane": ret,
        "route": full, "detours": det, "unrepaired": unrep,
        "unsafe_count": len(unsafe), "unsafe_idx": unsafe,
        "total_length_m": _route_length(full),
        "lane_length_m": sum(_segment_area_m2(s, 1.0) for s in segments),
    }


def _reduce_to_safe(cand, circles, scan_start, start_yaw, ring_wps, spacing):
    """Réduit itérativement les segments d'un candidat jusqu'à un parcours
    entièrement sûr (lot 3). Retourne un nouveau candidat ou None."""
    segments = [list(s) for s in cand["segments"]]
    dropped = []
    for _attempt in range(len(cand["segments"]) + 1):
        if not segments:
            return None
        # V5 : PAS de re-élagage ici — les vues isolées secourues (tronçons
        # courts) seraient supprimées avant toute vérification. Le filtre se
        # limite aux segments vides ; les vues dont les liaisons ne sont pas
        # sûres sont retirées une par une ci-dessous (guilty), jamais
        # silencieusement.
        segments = [s for s in segments if s]
        if not segments:
            return None
        ev = _evaluate(segments, cand["theta"], cand["strategy"], circles,
                       scan_start, start_yaw, ring_wps)
        if not ev["unsafe_count"] and not ev["unrepaired"]:
            ev["area_m2"] = sum(_segment_sweep_m2(s, spacing)
                                for s in segments)
            ev["dropped"] = dropped
            return ev
        guilty = _guilty_segment_ids(ev["route"], ev["unsafe_idx"], segments)
        if not guilty or len(segments) - 1 < 1:
            return None  # plus rien à retirer : abandon honnête
        # Retrait UN PAR UN (revue V4.9) : retirer tous les segments
        # coupables d'un coup amputait des allées qui redevenaient sûres
        # après le seul retrait du pire (f4 : 9 allées réduites à 1).
        # On retire celui dont l'élimination laisse le moins de liaisons
        # non sûres ; à égalité, la plus petite surface balayée — la
        # couverture des allées saines est préservée.
        best_id, best_key = None, None
        for s_id in sorted(guilty):
            trial = segments[:s_id] + segments[s_id + 1:]
            if not trial:
                continue
            ev_t = _evaluate(trial, cand["theta"], cand["strategy"], circles,
                             scan_start, start_yaw, ring_wps)
            key = (len(ev_t["unsafe_idx"]) + len(ev_t["unrepaired"]),
                   _segment_sweep_m2(segments[s_id], spacing))
            if best_key is None or key < best_key:
                best_id, best_key = s_id, key
        if best_id is None:
            return None
        seg = segments.pop(best_id)
        dropped.append((_segment_sweep_m2(seg, spacing),
                        _nearest_circle(seg[len(seg) // 2], circles)))
    return None


# ---------------------------------------------------------------------------
# Plan complet

def plan_zone_adaptive(polygon_xy, cam_height_m, pitch_down_rad, vfov_deg,
                       far_plane_m, obstacles=(), poi_xy=None,
                       start_pose=None, overlap=LANE_OVERLAP,
                       step_m=NAV_STEP_M, partial=True,
                       min_partial_ratio=MIN_PARTIAL_RATIO,
                       min_partial_area_m2=MIN_PARTIAL_AREA_M2):
    """Plan de zone adaptatif : cherche des solutions sûres avant de refuser.

    Retourne un dict JSON-ready. ok=False avec code + message opérateur si
    aucune trajectoire sûre n'existe (même partielle). Un plan retourné est
    ENTIÈREMENT vérifié (0 liaison non sûre, retour inclus).
    """
    polygon = [[float(p[0]), float(p[1])] for p in polygon_xy]
    circles = clearance_circles(obstacles)
    d_near, d_far, half_width = camera_ground_footprint(
        cam_height_m, pitch_down_rad, vfov_deg, far_plane_m)
    spacing = lane_spacing_m(half_width, overlap)
    area_total = _polygon_area(polygon)

    # ---- lot 4 : pose de départ admissible -------------------------------
    reposition = None
    reposition_info = None
    home_circle = None
    start_xy, start_yaw = None, 0.0
    if start_pose is not None:
        start_xy = (float(start_pose[0]), float(start_pose[1]))
        start_yaw = float(start_pose[2]) if len(start_pose) > 2 else 0.0
        home_circle = _first_violating_circle(start_xy, circles)
    if home_circle is not None:
        # contact physique interdit : pour CHAQUE cercle contenant la pose,
        # distance au centre > rayon obstacle + rayon robot (enveloppe
        # physique intangible — pas seulement la marge de planification)
        home_circles = [c for c in circles
                        if math.hypot(start_xy[0] - c[0],
                                      start_xy[1] - c[1]) < c[2]]
        for hc in home_circles:
            dist = math.hypot(start_xy[0] - hc[0], start_xy[1] - hc[1])
            obst_radius = hc[2] - CLEARANCE_M
            if dist <= obst_radius + ROBOT_RADIUS_M + 1e-9:
                return {
                    "ok": False, "code": "bad_start",
                    "message": (
                        "The robot is in (or nearly in) contact with an "
                        f"obstacle ({hc[0]:.2f}; {hc[1]:.2f} — only "
                        f"{dist - obst_radius:.2f} m left < "
                        f"{ROBOT_RADIUS_M:.2f} m). Move "
                        "it back with the keyboard keys: no automatic "
                        "motion will be started from this pose."),
                    "start_pose": [round(start_xy[0], 4),
                                   round(start_xy[1], 4)],
                    "violating_obstacle": {
                        "x": round(hc[0], 3), "y": round(hc[1], 3),
                        "clearance_m": round(hc[2], 3)},
                    "obstacles": _obstacles_json(obstacles),
                }
        safe_pt = find_safe_start(start_xy, circles)
        reposition = None
        if safe_pt is not None:
            reposition = _reposition_lane(start_xy, start_yaw, safe_pt,
                                          circles)
        if reposition is None:
            names = ", ".join(f"({hc[0]:.2f} ; {hc[1]:.2f})"
                              for hc in home_circles)
            return {
                "ok": False, "code": "bad_start",
                "message": (
                    "The current robot pose is too close to an obstacle "
                    f"({names}) and no safe exit was found. Move the robot "
                    "(keyboard keys) to a free area: no automatic motion "
                    "will be started from this pose."),
                "start_pose": [round(start_xy[0], 4), round(start_xy[1], 4)],
                "violating_obstacle": {
                    "x": round(home_circle[0], 3),
                    "y": round(home_circle[1], 3),
                    "clearance_m": round(home_circle[2], 3)},
                "obstacles": _obstacles_json(obstacles),
            }
        reposition_info = {
            "reason": "pose initiale dans un cercle de dégagement — "
                      "sortie vérifiée sans jamais franchir l'enveloppe "
                      "physique (rayon obstacle + 0,35 m)",
            "target_xy": [round(reposition[-1][0], 4),
                          round(reposition[-1][1], 4)],
        }

    scan_start = (reposition[-1][0], reposition[-1][1]) if reposition \
        else start_xy

    # ---- anneau POI -------------------------------------------------------
    ring_wps = []
    ring_dropped = None
    if poi_xy is not None:
        px, py = float(poi_xy[0]), float(poi_xy[1])
        ring_wps = [wp for wp in ring_waypoints((px, py))
                    if all(_point_clearance(wp[0], wp[1], ox, oy)
                           >= clearance - 1e-9
                           for ox, oy, clearance in circles)]
        if not ring_wps:
            ring_dropped = ("POI ring impossible: all its points are "
                            "inside clearance circles (the target is too "
                            "close to an obstacle)")

    # ---- exploration orientation × ordre, puis réduction ------------------
    candidates = []
    for theta in candidate_thetas(polygon):
        try:
            raw = lanes_for_theta(polygon, theta, spacing,
                                  obstacle_circles=circles,
                                  step_m=step_m)
        except ValueError:
            continue
        if not raw:
            continue
        # V5 lot 2 : les tronçons libres courts (vues isolées < pas de
        # navigation) ne sont plus jetés — ils existent dans la sortie brute
        # de lanes_for_theta. Chaque vue isolée est essayée comme position
        # d'observation reliée par des transitions vérifiées ; celles dont
        # les liaisons ne sont pas sûres sont retirées par la réduction
        # (_reduce_to_safe), jamais acceptées. Le jeu élagué historique est
        # conservé comme premier candidat.
        swept = [s for s in raw if len(s) >= 2]
        isolated = [s for s in raw if len(s) < 2]
        seg_sets = []
        pruned = prune_degenerate_segments(raw, step_m=step_m)
        if pruned:
            seg_sets.append(pruned)
        if isolated:
            rescued = swept + isolated
            if rescued != pruned:
                seg_sets.append(rescued)
        for segments in seg_sets:
            for strategy in ("geometry", "greedy", "2opt"):
                ev = _evaluate(segments, theta, strategy, circles, scan_start,
                               start_yaw, ring_wps)
                ev["area_m2"] = sum(_segment_sweep_m2(s, spacing)
                                    for s in segments)
                ev["dropped"] = []
                candidates.append(ev)
                if ev["unsafe_count"] and ring_wps:
                    # l'anneau peut être le seul fautif : réessaie sans anneau
                    # plutôt que d'invalider des allées pourtant sûres
                    ev_noring = _evaluate(segments, theta, strategy, circles,
                                          scan_start, start_yaw, [])
                    if not ev_noring["unsafe_count"] and \
                            not ev_noring["unrepaired"]:
                        ev_noring["area_m2"] = ev["area_m2"]
                        ev_noring["dropped"] = []
                        ev_noring["ring_dropped"] = (
                            "POI ring removed: its links cannot be "
                            "verified safe")
                        candidates.append(ev_noring)

    fully_safe = [c for c in candidates if not c["unsafe_count"]
                  and not c["unrepaired"]]
    partials = []
    best = None
    if fully_safe:
        best = _select_best(fully_safe)
    # lot 3/5 (revue V4.9) : même quand un plan complet sûr existe, un
    # candidat non sûr peut PROMETTRE davantage de surface (ses allées
    # deviennent sûres après retrait des coupables). On explore les
    # réductions quand la promesse dépasse nettement le meilleur plan
    # complet — sinon on ne paie pas le coût de réduction pour rien.
    unsafe_cands = [c for c in candidates
                    if c["unsafe_count"] or c["unrepaired"]]
    promised = max((c["area_m2"] for c in unsafe_cands), default=0.0)
    best_safe_area = best["area_m2"] if best else 0.0
    if partial and unsafe_cands and \
            promised > best_safe_area * (1.0 + PARTIAL_PROMISE_RATIO) + 0.2:
        for cand in sorted(unsafe_cands,
                           key=lambda c: c["unsafe_count"]
                           )[:MAX_PARTIAL_CANDIDATES]:
            reduced = _reduce_to_safe(cand, circles, scan_start, start_yaw,
                                      ring_wps, spacing)
            if reduced is not None:
                partials.append(reduced)
    pool = fully_safe + partials
    if pool:
        # V5 : élaguer les K meilleurs candidats AVANT la sélection — la
        # promesse d'aire d'un candidat peut fondre à l'élagage (vues
        # isolées retirées) ; il doit alors être re-comparé aux candidats
        # déjà compacts, sinon on garde un plan à la fois plus long ET
        # moins couvrant qu'un autre disponible.
        top = sorted(pool, key=lambda c: c["area_m2"],
                     reverse=True)[:MAX_PRUNE_CANDIDATES]
        pruned_pool = [
            _prune_unprofitable(cand, circles, scan_start, start_yaw,
                                ring_wps, spacing)
            for cand in top]
        best = _select_best(pruned_pool)

    kept_ratio = (best["area_m2"] / area_total
                  if best and area_total > 0 else 0.0)
    # V5 lot 1 : aire navigable RÉELLE de la sélection (grille fine) —
    # bornée par les cercles de dégagement des obstacles CONNUS. Distincte
    # de kept_m2 (couverture planifiée) : l'écart navigable − planifié
    # mesure exactement ce que la recherche de transitions/allées rate.
    nav_free_m2, _bbox_m2, nav_comps = _navigable_stats(polygon, circles)
    nav_info = {
        "navigable_m2": nav_free_m2,
        "navigable_ratio": (round(nav_free_m2 / area_total, 4)
                            if area_total > 0 else 0.0),
        "navigable_components": nav_comps[:6],
    }
    # Les seuils min_partial_* ne s'appliquent qu'aux plans RÉDUITS
    # (segments retirés) : une petite zone entièrement planifiée (aucun
    # retrait) est légitime même si ses allées couvrent < 1 m² — P0/P3
    # l'acceptaient, la refuser serait une régression. En revanche
    # partial=False exige une couverture complète de la sélection.
    if best is None:
        return {
            "ok": False, "code": "no_navigable_area",
            "message": (
                "No safe usable route in this selection"
                + (", not even partial" if partial else "") +
                f": obstacle clearance circles (obstacle radius + "
                f"{CLEARANCE_M:.2f} m) "
                "occupy the whole drivable space. Draw the zone in a free "
                "part of the map."),
            "obstacles": _obstacles_json(obstacles),
            "responsible_obstacles": _responsible_obstacles(candidates,
                                                            circles),
            "coverage": {"selected_m2": round(area_total, 3),
                         "kept_m2": 0.0, "ratio": 0.0, **nav_info},
        }
    if not partial and kept_ratio < 0.999:
        return {
            "ok": False, "code": "not_fully_navigable",
            "message": (
                "Partial scan refused (partial scans not allowed): only "
                f"{round(100 * kept_ratio)}% of the selected area is "
                "safely drivable (obstacle clearance circles). Allow "
                "partial scans or shrink the selection to the free part."),
            "obstacles": _obstacles_json(obstacles),
            "responsible_obstacles": _responsible_obstacles(candidates,
                                                            circles),
            "coverage": {"selected_m2": round(area_total, 3),
                         "kept_m2": round(best["area_m2"], 3),
                         "ratio": round(kept_ratio, 4), **nav_info},
        }
    if best["dropped"] and (best["area_m2"] < min_partial_area_m2 or
                            kept_ratio < min_partial_ratio):
        return {
            "ok": False, "code": "no_navigable_area",
            "message": (
                "The drivable part of this selection is too small "
                f"({round(100 * kept_ratio)}%, "
                f"{best['area_m2']:.2f} m2) for a useful scan: obstacle "
                f"clearance circles (obstacle radius + "
                f"{CLEARANCE_M:.2f} m) occupy the "
                "rest. Draw a larger zone in a free part of the map."),
            "obstacles": _obstacles_json(obstacles),
            "responsible_obstacles": _responsible_obstacles(candidates,
                                                            circles),
            "coverage": {"selected_m2": round(area_total, 3),
                         "kept_m2": round(best["area_m2"], 3),
                         "ratio": round(kept_ratio, 4), **nav_info},
        }

    # ---- vérification finale : un plan retourné n'a AUCUNE liaison non sûre
    final_unsafe = route_safety(best["route"], circles)
    if final_unsafe or best["unrepaired"]:
        raise AssertionError(
            "zone_adaptive : plan non sûr a atteint la sortie "
            f"({len(final_unsafe)} liaisons) — bug, jamais un faux succès")

    kept = best["area_m2"]
    ratio = kept / area_total if area_total > 0 else 0.0
    # retour : refait depuis la fin des allées vers la pose d'origine
    # (inclut l'approche radiale si la pose d'origine est dans un cercle)
    end_xy = best["nav_lanes"][-1][-1][:2] if best["nav_lanes"] else scan_start
    return_wps = [] if start_xy is None else None
    return_target = None
    if start_xy is not None:
        return_wps = _return_lane(end_xy, start_xy, home_circle, circles)
        return_target = "origin"
    if return_wps is None and reposition is not None:
        # V5 lot 2 (cause dominante du screencast opérateur) : le plan
        # d'allées est sûr mais le retour à la pose d'origine — DANS un
        # cercle de dégagement, approche radiale — n'est pas garanti. Un
        # retour au point sûr de repositionnement (déjà atteint à l'aller
        # par un chemin vérifié) est strictement plus sûr qu'un refus
        # global : on ne redescend jamais vers l'enveloppe physique.
        alt = safe_transition_points(end_xy, scan_start, circles)
        if alt is not None:
            return_wps = _lane_from_points(
                [(end_xy[0], end_xy[1])] + list(alt or []) +
                [(scan_start[0], scan_start[1])])
            return_target = "reposition_point"
    if return_wps is None:
        return {
            "ok": False, "code": "no_safe_return",
            "message": (
                "A safe lane route exists, but the return to the start "
                "pose cannot be guaranteed safe. Move the robot to a more "
                "open area, then prepare the scan again."),
            "obstacles": _obstacles_json(obstacles),
            "coverage": {"selected_m2": round(area_total, 3),
                         "kept_m2": round(kept, 3),
                         "ratio": round(ratio, 4), **nav_info},
        }
    # artefact exécutable : le plan retourné (arrondi JSON) est l'EXACTE
    # chose vérifiée et exécutée — la vérification finale porte donc sur
    # l'artefact arrondi, pas sur la route interne pleine précision (un
    # arrondi à 3 décimales repoussait un point à ~0,4 mm d'un cercle et
    # faisait rejeter au lancement un plan accepté en prévisualisation).
    lanes_out = [[[round(float(x), 6), round(float(y), 6),
                   round(float(yaw), 6)] for x, y, yaw in lane]
                 for lane in best["nav_lanes"]]
    ring_out = [[round(float(x), 6), round(float(y), 6),
                 round(float(yaw), 6)]
                for x, y, yaw in best["ring_lane"]]
    return_out = [[round(float(x), 6), round(float(y), 6),
                   round(float(yaw), 6)] for x, y, yaw in return_wps]
    artifact = []
    if scan_start is not None:
        artifact.append((scan_start[0], scan_start[1], start_yaw))
    for lane in lanes_out:
        for wp in lane:
            artifact.append((wp[0], wp[1]))
    for wp in ring_out:
        artifact.append((wp[0], wp[1]))
    for wp in return_out:
        artifact.append((wp[0], wp[1]))
    artifact_flat = artifact
    # l'approche radiale finale vers la pose d'origine (dans le cercle
    # maison) est vérifiée par _radial_entry_ok au PLANCHER PHYSIQUE
    # (rayon obstacle + 0,35 m), pas au dégagement de planification —
    # la vérification d'artefact applique exactement la même sémantique
    # (cercle maison au plancher physique, autres cercles complets).
    artifact_circles = list(circles)
    if home_circle is not None and home_circle in circles:
        obst_radius = home_circle[2] - CLEARANCE_M
        idx = circles.index(home_circle)
        artifact_circles[idx] = (home_circle[0], home_circle[1],
                                 obst_radius + ROBOT_RADIUS_M)
    artifact_unsafe = route_safety(artifact_flat, artifact_circles)
    if artifact_unsafe or best["unrepaired"]:
        raise AssertionError(
            "zone_adaptive : artefact arrondi non sûr a atteint la sortie "
            f"({len(artifact_unsafe)} liaisons) — bug, jamais un faux succès")
    total_length = _route_length(best["route"]) + _route_length(return_wps)
    result = {
        "ok": True,
        "polygon_map": [[round(float(p[0]), 4), round(float(p[1]), 4)]
                        for p in polygon],
        "lanes": lanes_out,
        "waypoints_total": sum(len(lane) for lane in best["nav_lanes"]),
        "lane_count": len(best["nav_lanes"]),
        "lane_spacing_m": round(spacing, 4),
        "footprint_half_width_m": round(half_width, 4),
        "path_length_m": round(total_length, 3),
        "total_length_m": round(total_length, 3),
        "obstacles": _obstacles_json(obstacles),
        "strategy": "adaptive",
        "orientation_rad": round(best["theta"], 4),
        "order_strategy": best["strategy"],
        "detour_points": best["detours"],
        # partiel = segments retirés OU allées écourtées par les cercles de
        # dégagement : dans les deux cas la zone entière n'est pas couverte
        "partial": bool(best["dropped"]) or ratio < 0.999,
        "coverage": {
            "selected_m2": round(area_total, 3),
            "kept_m2": round(kept, 3),
            "ratio": round(ratio, 4),
            **nav_info,
            "method": "estimation géométrique : longueur d'allée × "
                      "espacement, vue isolée créditée à "
                      f"{int(ISOLATED_VIEW_CREDIT * 100)} % d'une cellule "
                      "(empreinte conservatrice, pas une mesure)",
        },
        "ring_waypoints": ring_out,
        "ring_dropped": best.get("ring_dropped") or ring_dropped,
        "reposition": None if reposition is None else {
            "lane": [[round(float(x), 6), round(float(y), 6),
                      round(float(yaw), 6)] for x, y, yaw in reposition],
            "info": reposition_info},
        "return_lane": return_out,
        "return_target": return_target,
        "return_verified": True,
        "dropped_segments": [
            {"area_m2": round(a, 3),
             "obstacle": None if o is None else
             {"x": round(o[0], 3), "y": round(o[1], 3)}}
            for a, o in best["dropped"]],
    }
    if result["partial"]:
        ret_txt_en = ("Return to the start pose verified."
                      if return_target == "origin" else
                      "Return verified to the safe repositioning point "
                      "(return to the original pose not guaranteed).")
        result["message"] = (
            f"Adapted scan available: {round(100 * ratio)}% of the "
            f"selected area is accessible ("
            f"{round(100 * (1 - ratio))}% excluded because of obstacles). "
            f"The robot will run {len(best['nav_lanes'])} lane(s) over "
            f"{total_length:.1f} m. {ret_txt_en}")
    return result


AREA_TOLERANCE_RATIO = 0.02  # perte de couverture non négociable (> 2 %)
# Taux marginal (lot 1 V4.9) : une allée n'est conservée que si sa surface
# apportée dépasse le coût de son détour marginal, au même taux que la
# pénalité de transition historique (un mètre de transition coûte la
# moitié d'une cellule nominale d'allée) — cohérence explicite, pas un
# seuil arbitraire.
MARGINAL_GAIN_RATE = 0.25
# V5 : taux marginal allégé pour les VUES ISOLÉES — couverture plus
# prioritaire que pour les allées redondantes (une vue isolée observe un
# secteur qu'aucune allée ne voit), mais pas gratuite : un point de vue
# qui coûte plus de ~3,2 m de détour marginal pour 0,26 m² crédités est
# retiré (0,26 m² = 0,125 × 0,65 × 3,2). Calibré, documenté, mesurable.
ISO_MARGINAL_GAIN_RATE = 0.125
MAX_PRUNE_CANDIDATES = 3     # candidats élagués avant sélection finale


def _select_best(cands):
    """Sélection d'un candidat (lot 5, V4.9) : la COUVERTURE d'abord.

    1. meilleure surface couverte estimée ;
    2. parmi les candidats dans AREA_TOLERANCE_RATIO de cette surface,
       longueur totale minimale.

    Une trajectoire plus courte ne rachète pas une perte de couverture
    significative ; une perte ≤ 5 % se négocie contre la distance. (La
    pénalité linéaire antérieure sous-pondérait la couverture : sur f4,
    elle préférait 1 allée à 5, amputant 12 points de couverture.)
    """
    if not cands:
        return None
    best_area = max(c["area_m2"] for c in cands)
    floor = best_area * (1.0 - AREA_TOLERANCE_RATIO)
    return min((c for c in cands if c["area_m2"] >= floor),
               key=lambda c: c["total_length_m"])


def _prune_unprofitable(cand, circles, scan_start, start_yaw, ring_wps,
                        spacing):
    """Élague les allées au gain marginal insuffisant (lot 1/lot 5 V4.9).

    Une allée est retirée si la surface qu'elle apporte ne paie pas la
    longueur de transition qu'elle économiserait en disparaissant, au taux
    MARGINAL_GAIN_RATE × espacement (même convention que la pénalité
    historique). Chaque retrait est re-vérifié en sécurité (le candidat
    d'essai doit rester entièrement sûr) et le parcours est recalculé à
    chaque itération — on retire toujours la pire allée d'abord, jusqu'à
    stabilisation. Jamais plus d'un retrait par itération ; le plan final
    reste ENTièrement vérifié.
    """
    segments = [list(s) for s in cand["segments"]]
    ev = cand
    dropped = list(cand.get("dropped") or [])
    while len(segments) > 1:
        base_area = sum(_segment_sweep_m2(s, spacing) for s in segments)
        base_len = ev["total_length_m"]
        worst = None  # (score, index, ev_sans_allée)
        for i in range(len(segments)):
            # V5 : les vues isolées (tronçons courts) sont couverture non
            # redondante — taux marginal ALLÉGÉ (ISO_MARGINAL_GAIN_RATE),
            # pas une exemption : un point de vue très éloigné qui ne paie
            # pas son détour est retiré (anti-fragments éloignés).
            trial = segments[:i] + segments[i + 1:]
            ev_t = _evaluate(trial, cand["theta"], cand["strategy"], circles,
                             scan_start, start_yaw, ring_wps)
            if ev_t["unsafe_count"] or ev_t["unrepaired"]:
                continue  # le retrait doit laisser un plan entièrement sûr
            d_area = base_area - sum(_segment_sweep_m2(s, spacing)
                                     for s in trial)
            saved = base_len - ev_t["total_length_m"]
            rate = (ISO_MARGINAL_GAIN_RATE if len(segments[i]) < 2
                    else MARGINAL_GAIN_RATE)
            score = d_area - rate * spacing * saved
            if score < 0.0 and (worst is None or score < worst[0]):
                worst = (score, i, ev_t)
        if worst is None:
            break
        _score, idx, ev_t = worst
        removed = segments.pop(idx)
        dropped.append((_segment_sweep_m2(removed, spacing),
                        _nearest_circle(removed[len(removed) // 2],
                                        circles)))
        ev = ev_t
        segments = [list(s) for s in ev["segments"]]
    ev["area_m2"] = sum(_segment_sweep_m2(s, spacing) for s in segments)
    ev["dropped"] = dropped
    return ev


def _polygon_area(polygon):
    area = 0.0
    for i in range(len(polygon)):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % len(polygon)]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def _obstacles_json(obstacles):
    return [{"x": round(float(x), 3), "y": round(float(y), 3),
             "r": round(float(r), 3),
             "clearance_m": round(float(r) + CLEARANCE_M, 3)}
            for x, y, r in obstacles]


def _responsible_obstacles(candidates, circles):
    """Obstacles les plus souvent proches des segments bloqués (diagnostic)."""
    counts = {}
    for cand in candidates:
        for seg in cand["segments"]:
            mid = seg[len(seg) // 2]
            nearest = _nearest_circle(mid, circles)
            if nearest is not None:
                key = (round(nearest[0], 2), round(nearest[1], 2))
                counts[key] = counts.get(key, 0) + 1
    return [{"x": k[0], "y": k[1]} for k, _v in
            sorted(counts.items(), key=lambda kv: -kv[1])[:3]]
