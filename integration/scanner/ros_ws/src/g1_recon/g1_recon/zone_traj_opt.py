"""Optimisation géométrique des trajectoires de zone (C1/C2/C4).

RÉFÉRENCE PRÉSERVÉE : le planificateur actuel (zone_route.plan_lanes +
zone_follow.plan_zone_follow) reste la stratégie P0, inchangée. Ce module
ajoute, sans modifier aucun seuil :

- C1 — orientation adaptative : candidates = X, Y, arêtes du polygone,
  axe principal PCA. Chaque orientation est évaluée par un COÛT EXPLICITE
  (longueur totale départ -> allées -> transitions -> anneau POI -> retour)
  et non par une supposition (le PCA n'est PAS présumé optimal).
- C2 — ordre de visite des segments d'allée : géométrique (boustrophedon),
  glouton par proximité, 2-opt. Toute transition est VÉRIFIÉE contre les
  cercles de dégagement des obstacles (jamais de ligne droite non
  vérifiée) ; une transition non sûre est signalée, jamais traversée en
  silence.
- C4 — le retour au départ fait partie du coût et de la vérification.

Sécurité inchangée : marge de dégagement SAFETY_MARGIN_M = 0,42 m,
clearance = rayon robot (0,35 m) + marge = 0,77 m depuis les centres
d'obstacles, identique à zone_route/v3_nav. Pur calcul géométrique (aucun
ROS), testable headless.

Distinction nette (mission C3) : l'espacement ENTRE ALLÉES vient de
l'empreinte caméra (recouvrement 60 %), le PAS LONGITUDINAL des waypoints
est un pas de navigation (0,8 m par défaut) — ce ne sont pas la même
grandeur ; l'adaptation du pas (P3) se décide sur la qualité d'acquisition
mesurée (benchmark), pas ici.
"""

from __future__ import annotations

import math

from g1_recon.zone_follow import point_in_polygon
from g1_recon.zone_route import (
    LANE_OVERLAP,
    RING_RADIUS_M,
    RING_VIEWS,
    ROBOT_RADIUS_M,
    SAFETY_MARGIN_M,
    _lane_offsets,
    camera_ground_footprint,
    lane_spacing_m,
    ring_waypoints,
)

CLEARANCE_M = ROBOT_RADIUS_M + SAFETY_MARGIN_M  # 0,77 m — intangible
NAV_STEP_M = 0.8          # pas longitudinal de navigation (référence M9)
TRANSITION_SAMPLE_M = 0.05  # pas d'échantillonnage des transitions
# V4.8 : les points de coupe d'allée au bord d'un cercle de dégagement
# sont repoussés de 1 mm à l'EXTÉRIEUR du cercle. L'intersection exacte
# tombe microscopiquement dedans (erreur flottante mesurée : -2e-7 m sur
# le rayon) et faisait osciller route_safety selon l'arrondi des
# waypoints — un plan accepté en prévisualisation pouvait être rejeté au
# lancement. 1 mm est négligeable géométriquement et va dans le sens de
# la sécurité (jamais vers l'obstacle).
CLIP_EPSILON_M = 1e-3
THETA_DEDUPE_DEG = 5.0    # candidates d'orientation quasi identiques


# ---------------------------------------------------------------------------
# Rotations

def _rot(polygon_xy, theta):
    """Rotate points by -theta (map -> oriented frame)."""
    c, s = math.cos(-theta), math.sin(-theta)
    return [(x * c - y * s, x * s + y * c) for x, y in polygon_xy]


def _unrot(xy, theta):
    """Rotate points by +theta (oriented frame -> map)."""
    c, s = math.cos(theta), math.sin(theta)
    return [(x * c - y * s, x * s + y * c) for x, y in xy]


# ---------------------------------------------------------------------------
# C1 : orientations candidates

def candidate_thetas(polygon_xy):
    """Orientations candidates en radians, repliées dans [0, pi).

    X (0), Y (pi/2), chaque angle d'arête (+ pi/2), axe principal PCA.
    Les candidates quasi identiques (< THETA_DEDUPE_DEG) sont dédupliquées :
    l'ordre de déduplication garde les candidates simples en premier, donc
    PCA ne remplace une candidate simple que si elle en est vraiment
    distincte (le PCA n'est jamais présumé optimal).
    """
    raw = [0.0, math.pi / 2.0]
    pts = list(polygon_xy)
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        edge = math.atan2(y2 - y1, x2 - x1)
        raw += [edge, edge + math.pi / 2.0]
    centered = [[x - sum(p[0] for p in pts) / n,
                 y - sum(p[1] for p in pts) / n] for x, y in pts]
    cov_xx = sum(x * x for x, _ in centered)
    cov_xy = sum(x * y for x, y in centered)
    cov_yy = sum(y * y for _, y in centered)
    theta_pca = 0.5 * math.atan2(2.0 * cov_xy, cov_xx - cov_yy)
    raw.append(theta_pca)

    def _fold(t):
        return t % math.pi

    kept = []
    for t in raw:
        t = _fold(t)
        if all(min(abs(t - k), math.pi - abs(t - k)) >=
               math.radians(THETA_DEDUPE_DEG) for k in kept):
            kept.append(t)
    return kept


# ---------------------------------------------------------------------------
# Allées dans un repère orienté

def lanes_for_theta(polygon_xy, theta, spacing, margin_m=SAFETY_MARGIN_M,
                    obstacle_circles=(), step_m=NAV_STEP_M):
    """Allées boustrophedon d'orientation theta, clippées au polygone.

    Même sémantique que plan_lanes + filtre polygonal de plan_zone_follow,
    dans le repère tourné : bbox orientée insetée de margin_m, allées
    espacées de `spacing`, découpage autour des cercles de clearance,
    waypoints gardés à l'intérieur du polygone, yaw le long de l'allée.
    Retourne une liste de SEGMENTS (listes de waypoints contigus, ordre
    boustrophedon de génération) : un segment s'interrompt quand la suite
    de l'allée est hors polygone ou derrière un cercle de dégagement.
    """
    rot = _rot(polygon_xy, theta)
    xs = [x for x, _ in rot]
    ys = [y for _, y in rot]
    lo_x, hi_x = min(xs) + margin_m, max(xs) - margin_m
    lo_y, hi_y = min(ys) + margin_m, max(ys) - margin_m
    if lo_x > hi_x or lo_y > hi_y:
        raise ValueError(
            "zone trop petite pour la marge de dégagement (0,42 m) : "
            "tracez un rectangle plus grand")
    circles = [(_rot([(ox, oy)], theta)[0], clearance)
               for ox, oy, clearance in obstacle_circles]
    segments = []
    for index, y in enumerate(_lane_offsets(lo_y, hi_y, spacing)):
        forward = index % 2 == 0
        spans = [(lo_x, hi_x)]
        for (ox, oy), clearance in circles:
            if abs(oy - y) >= clearance:
                continue
            half = math.sqrt(clearance ** 2 - (oy - y) ** 2)
            # borne de coupe strictement hors cercle (CLIP_EPSILON_M)
            blocked_lo = ox - half - CLIP_EPSILON_M
            blocked_hi = ox + half + CLIP_EPSILON_M
            nxt = []
            for s_lo, s_hi in spans:
                if blocked_hi <= s_lo or blocked_lo >= s_hi:
                    nxt.append((s_lo, s_hi))
                    continue
                if blocked_lo > s_lo:
                    nxt.append((s_lo, blocked_lo))
                if blocked_hi < s_hi:
                    nxt.append((blocked_hi, s_hi))
            spans = [s for s in nxt if s[1] - s[0] > 1e-6]
        for s_lo, s_hi in spans:
            if s_hi - s_lo <= step_m:
                x_vals = [(s_lo + s_hi) / 2.0]
            else:
                count = max(2, int(math.ceil((s_hi - s_lo) / step_m)) + 1)
                x_vals = [s_lo + i * (s_hi - s_lo) / (count - 1)
                          for i in range(count)]
            if not forward:
                x_vals = list(reversed(x_vals))
            yaw_local = 0.0 if forward else math.pi
            seg = []
            for x in x_vals:
                if not point_in_polygon(x, y, rot):
                    continue
                (mx, my), = _unrot([(x, y)], theta)
                seg.append((mx, my, yaw_local + theta))
            if seg:
                segments.append(seg)
    return segments


# ---------------------------------------------------------------------------
# C2 : transitions vérifiées et ordres de visite

def transition_is_safe(a, b, obstacle_circles, sample_m=TRANSITION_SAMPLE_M):
    """Vrai si le segment droit a->b respecte tous les cercles de clearance
    (échantillonné tous les sample_m) ET les deux extrémités sont sûres."""
    ax, ay = a[0], a[1]
    bx, by = b[0], b[1]
    for ox, oy, clearance in obstacle_circles:
        if _point_clearance(ax, ay, ox, oy) < clearance or \
                _point_clearance(bx, by, ox, oy) < clearance:
            return False
    length = math.hypot(bx - ax, by - ay)
    steps = max(2, int(math.ceil(length / sample_m)) + 1)
    for i in range(steps + 1):
        t = i / steps
        x, y = ax + t * (bx - ax), ay + t * (by - ay)
        for ox, oy, clearance in obstacle_circles:
            if _point_clearance(x, y, ox, oy) < clearance - 1e-9:
                return False
    return True


def _point_clearance(x, y, ox, oy):
    return math.hypot(x - ox, y - oy)


def _segment_violation(a, b, obstacle_circles):
    """Premier cercle de clearance traversé par le segment droit a->b
    (distance exacte point-segment, plus discriminant qu'un
    échantillonnage). Retourne (ox, oy, clearance) ou None."""
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    dx, dy = bx - ax, by - ay
    length2 = dx * dx + dy * dy
    for ox, oy, clearance in obstacle_circles:
        if length2 <= 1e-18:
            dist = math.hypot(ax - ox, ay - oy)
        else:
            t = ((ox - ax) * dx + (oy - ay) * dy) / length2
            t = max(0.0, min(1.0, t))
            px, py = ax + t * dx, ay + t * dy
            dist = math.hypot(px - ox, py - oy)
        if dist < clearance:
            return (ox, oy, clearance)
    return None


DETOUR_PAD_M = 0.05   # dépassement du cercle de clearance (comme avoid_point)
DETOUR_MAX_DEPTH = 3  # profondeur de récursion (cercles imbriqués)
DETOUR_ARC_STEP_DEG = 30.0  # corde ≤ 30° => milieu de corde hors clearance


def safe_transition_points(a, b, obstacle_circles, depth=0):
    """Points intermédiaires pour relier a->b sans traverser un cercle de
    clearance : arc de contournement sur le cercle (clearance + pad),
    échantillonné tous les DETOUR_ARC_STEP_DEG (une corde entre deux points
    espacés de 30° sur le cercle majoré reste hors du cercle de clearance,
    donc chaque transition de l'arc est sûre par construction).
    [] si la ligne droite est sûre. None si aucun détour n'a été trouvé à
    la profondeur autorisée (transition laissée non sûre et signalée —
    jamais de faux succès)."""
    if _segment_violation(a, b, obstacle_circles) is None:
        return []
    if depth >= DETOUR_MAX_DEPTH:
        return None
    ox, oy, _clearance = _worst_violation(a, b, obstacle_circles)
    pad = _clearance_of(ox, oy, obstacle_circles) + DETOUR_PAD_M
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    if math.hypot(ax - ox, ay - oy) < 1e-9 or \
            math.hypot(bx - ox, by - oy) < 1e-9:
        return None  # extrémité au centre : aucun détour géométrique
    angle_a = math.atan2(ay - oy, ax - ox)
    angle_b = math.atan2(by - oy, bx - ox)
    best = None
    two_pi = 2.0 * math.pi
    for direction in (+1.0, -1.0):
        span = ((angle_b - angle_a) * direction) % two_pi
        if span < 1e-9:
            span = two_pi  # demi-tour complet : l'arc ne peut pas être nul
        steps = max(1, int(math.ceil(
            math.degrees(span) / DETOUR_ARC_STEP_DEG)))
        # points d'arc k = 0..steps ANGLES ENTIERS compris : les chords
        # extrêmes (a -> p(angle_a) et p(angle_b) -> b) sont radiales et
        # donc sûres dès que les extrémités le sont
        arc = []
        for k in range(steps + 1):
            angle = angle_a + direction * span * k / steps
            point = _push_clear((ox + pad * math.cos(angle),
                                 oy + pad * math.sin(angle)),
                                obstacle_circles)
            if point is None:
                arc = None
                break
            arc.append(point)
        if arc is None:
            continue
        # reconstruit la polyligne et répare les résidus (récursion)
        poly = [(ax, ay)] + arc + [(bx, by)]
        out = [poly[0]]
        ok = True
        for i in range(len(poly) - 1):
            sub = safe_transition_points(poly[i], poly[i + 1],
                                         obstacle_circles, depth + 1)
            if sub is None:
                ok = False
                break
            out.extend(sub)
            out.append(poly[i + 1])
        if not ok:
            continue
        if any(_segment_violation(out[i], out[i + 1], obstacle_circles)
               is not None for i in range(len(out) - 1)):
            continue
        # dédoublonne les points confondus
        clean = [out[0]]
        for p in out[1:]:
            if math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > 1e-6:
                clean.append(p)
        if len(clean) < 2:
            continue
        cost = sum(math.hypot(clean[i + 1][0] - clean[i][0],
                              clean[i + 1][1] - clean[i][1])
                   for i in range(len(clean) - 1))
        if best is None or cost < best[0]:
            best = (cost, clean[1:-1])
    if best is not None:
        return list(best[1])
    return _grid_detour(ax, ay, bx, by, obstacle_circles)


# ---- V5 lot 2 : repli A* sur grille navigable ------------------------------
# Les arcs de contournement échouent dans les corridors étroits formés par
# des cercles de dégagement qui se chevauchent (scènes encombrées f4/f8) :
# chaque arc autour d'un cercle retombe dans le voisin, la récursion
# (profondeur 3) s'épuise, la transition est déclarée non réparable et la
# réduction de scan partiel supprime des allées pourtant saines. Le repli
# ci-dessous cherche un chemin sur une grille de cellules navigables —
# même convention de sécurité (dégagement complet r + 0,77), vérification
# identique en sortie (route_safety) — pour trouver les transitions qui
# EXISTENT au lieu de supprimer la couverture.

GRID_DETOUR_CELL_M = 0.05    # résolution de la grille locale
GRID_DETOUR_MARGIN_M = 0.04  # marge numérique (couvre la corde entre deux
# cellules voisines : le point le plus proche d'un cercle sur une corde de
# longueur cell*sqrt(2) perd au plus cell*sqrt(2)/2 = 0,035 m)
GRID_DETOUR_PAD_M = 1.0      # extension de la boîte locale au-delà de a,b
GRID_DETOUR_MAX_CELLS = 40000
_grid_cache = {}             # (bbox arrondie, cercles) -> (free, x0, y0, cell, nx, ny)


def _grid_free_grid(x0, y0, x1, y1, obstacle_circles):
    """Grille locale de cellules libres (cache par boîte + cercles) — les
    transitions se répètent entre candidats, la grille ne se reconstruit
    pas à chaque appel."""
    cell = GRID_DETOUR_CELL_M
    while ((x1 - x0) / cell) * ((y1 - y0) / cell) > GRID_DETOUR_MAX_CELLS:
        cell *= 2.0
    key = (round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3),
           round(cell, 4), tuple(obstacle_circles))
    hit = _grid_cache.get(key)
    if hit is not None:
        return hit
    if len(_grid_cache) > 64:
        _grid_cache.clear()
    nx = max(2, int(math.ceil((x1 - x0) / cell)))
    ny = max(2, int(math.ceil((y1 - y0) / cell)))
    free = [[False] * nx for _ in range(ny)]
    for iy in range(ny):
        y = y0 + (iy + 0.5) * cell
        for ix in range(nx):
            x = x0 + (ix + 0.5) * cell
            ok = True
            for ox, oy, clearance in obstacle_circles:
                if math.hypot(x - ox, y - oy) < \
                        clearance + GRID_DETOUR_MARGIN_M:
                    ok = False
                    break
            free[iy][ix] = ok
    _grid_cache[key] = (free, x0, y0, cell, nx, ny)
    return _grid_cache[key]


def _grid_detour(ax, ay, bx, by, obstacle_circles):
    """Dernier recours de safe_transition_points : A* sur grille locale.

    Boîte englobant a, b (+ GRID_DETOUR_PAD_M), cellules libres si la
    distance à chaque cercle >= clearance + GRID_DETOUR_MARGIN_M. Les
    extrémités doivent être hors des cercles (les approches radiales vers
    une pose dans un cercle sont traitées par _return_lane, pas ici).
    Le chemin est simplifié par visibilité : chaque corde retenue satisfait
    exactement _segment_violation is None, donc la route finale passe
    route_safety — jamais de faux succès.
    """
    if _segment_violation((ax, ay), (bx, by), obstacle_circles) is None:
        return []
    for px, py in ((ax, ay), (bx, by)):
        for ox, oy, clearance in obstacle_circles:
            if math.hypot(px - ox, py - oy) < clearance - 1e-9:
                return None  # extrémité dans un cercle : hors périmètre
    x0 = min(ax, bx) - GRID_DETOUR_PAD_M
    y0 = min(ay, by) - GRID_DETOUR_PAD_M
    x1 = max(ax, bx) + GRID_DETOUR_PAD_M
    y1 = max(ay, by) + GRID_DETOUR_PAD_M
    free, x0, y0, cell, nx, ny = _grid_free_grid(x0, y0, x1, y1,
                                                 obstacle_circles)

    def cell_of(x, y):
        return (int((x - x0) / cell), int((y - y0) / cell))

    def center(ix, iy):
        return (x0 + (ix + 0.5) * cell, y0 + (iy + 0.5) * cell)

    def nearest_free(cx, cy):
        # V5 : rayon d'ancrage large (±8 cellules = 0,4 m) — les extrémités
        # réelles (waypoint à 1 mm du cercle, pose robot près de la limite)
        # tombent souvent dans une cellule non libre ; l'ancrage est ensuite
        # raccordé à l'extrémité réelle par la simplification par visibilité
        # (vérification exacte de chaque corde).
        best, best_d = None, None
        for iy in range(max(0, cy - 8), min(ny, cy + 9)):
            for ix in range(max(0, cx - 8), min(nx, cx + 9)):
                if free[iy][ix]:
                    d = math.hypot(ix - cx, iy - cy)
                    if best_d is None or d < best_d:
                        best, best_d = (ix, iy), d
        return best

    start_c = cell_of(ax, ay)
    goal_c = cell_of(bx, by)
    start_c = nearest_free(*start_c) if not free[start_c[1]][start_c[0]] \
        else start_c
    goal_c = nearest_free(*goal_c) if not free[goal_c[1]][goal_c[0]] \
        else goal_c
    if start_c is None or goal_c is None:
        return None
    import heapq
    open_heap = [(0.0, start_c)]
    came = {start_c: None}
    gscore = {start_c: 0.0}

    def h(c):
        return math.hypot(c[0] - goal_c[0], c[1] - goal_c[1]) * cell

    found = False
    while open_heap:
        _f, cur = heapq.heappop(open_heap)
        if cur == goal_c:
            found = True
            break
        gx, gy = cur
        base = gscore[cur]
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nb = (gx + dx, gy + dy)
                if not (0 <= nb[0] < nx and 0 <= nb[1] < ny):
                    continue
                if not free[nb[1]][nb[0]]:
                    continue
                step = cell * (1.4142135623730951 if dx and dy else 1.0)
                ng = base + step
                if nb in gscore and gscore[nb] <= ng:
                    continue
                gscore[nb] = ng
                came[nb] = cur
                heapq.heappush(open_heap, (ng + h(nb), nb))
    if not found:
        return None
    cells = []
    c = goal_c
    while c is not None:
        cells.append(center(*c))
        c = came[c]
    cells.reverse()
    poly = [(ax, ay)] + cells + [(bx, by)]
    # simplification par visibilité : garder le plus loin visible
    out = [poly[0]]
    i = 0
    while i < len(poly) - 1:
        j = len(poly) - 1
        while j > i + 1:
            if _segment_violation(poly[i], poly[j], obstacle_circles) is None:
                break
            j -= 1
        out.append(poly[j])
        i = j
    # vérification exacte de la polyligne simplifiée (aucun tronçon forcé
    # entre cellules voisines ne doit rester en violation) : en cas de
    # résidu, on échoue honnêtement — route_safety revalide de toute façon
    for k in range(len(out) - 1):
        if _segment_violation(out[k], out[k + 1], obstacle_circles) is not None:
            return None
    interior = out[1:-1]
    return [p for p in interior
            if math.hypot(p[0] - ax, p[1] - ay) > 1e-6
            and math.hypot(p[0] - bx, p[1] - by) > 1e-6] or []


def _push_clear(point, obstacle_circles, passes=16):
    """Repousse un point hors de TOUS les cercles de clearance (pire
    violation d'abord, push radial vers clearance + pad). None si la
    convergence échoue — l'appelant abandonne ce candidat, jamais un
    point résiduellement en violation n'est accepté."""
    x, y = float(point[0]), float(point[1])
    for _ in range(passes):
        worst = None
        for ox, oy, clearance in obstacle_circles:
            d = math.hypot(x - ox, y - oy)
            if d < clearance and (worst is None or d < worst[0]):
                worst = (d, ox, oy, clearance)
        if worst is None:
            return (x, y)
        d, ox, oy, clearance = worst
        if d < 1e-9:
            return None
        push = (clearance + DETOUR_PAD_M - d) / d
        x += (x - ox) * push
        y += (y - oy) * push
    for ox, oy, clearance in obstacle_circles:
        if math.hypot(x - ox, y - oy) < clearance:
            return None
    return (x, y)


def _clearance_of(ox, oy, obstacle_circles):
    for cx, cy, clearance in obstacle_circles:
        if cx == ox and cy == oy:
            return clearance
    return CLEARANCE_M


def _worst_violation(a, b, obstacle_circles):
    """Cercle le plus traversé par le segment a->b (profondeur maximale)."""
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    dx, dy = bx - ax, by - ay
    length2 = dx * dx + dy * dy
    worst = None
    worst_depth = 0.0
    for ox, oy, clearance in obstacle_circles:
        if length2 <= 1e-18:
            dist = math.hypot(ax - ox, ay - oy)
        else:
            t = ((ox - ax) * dx + (oy - ay) * dy) / length2
            t = max(0.0, min(1.0, t))
            dist = math.hypot(ax + t * dx - ox, ay + t * dy - oy)
        if dist < clearance and clearance - dist > worst_depth:
            worst_depth = clearance - dist
            worst = (ox, oy, clearance)
    return worst


def repair_route(route, obstacle_circles):
    """Insère les détours nécessaires sur chaque transition droite d'un
    parcours (départ inclus). Retourne (route réparée, nb détours,
    nb transitions non réparables). Les coordonnées map des waypoints
    existants ne sont jamais modifiées."""
    if not route:
        return list(route), 0, 0
    out = [route[0]]
    detours = 0
    unrepaired = 0
    for nxt in route[1:]:
        pts = safe_transition_points(out[-1], nxt, obstacle_circles)
        if pts is None:
            unrepaired += 1
        elif pts:
            detours += len(pts)
            out.extend(_detour_waypoints(out[-1], pts, nxt))
        out.append(nxt)
    return out, detours, unrepaired


def _detour_waypoints(prev, pts, nxt):
    """Formate les points de détour comme des waypoints (x, y, yaw) avec
    le cap de déplacement ; les waypoints existants restent inchangés."""
    out = []
    for i, (x, y) in enumerate(pts):
        if i + 1 < len(pts):
            tx, ty = pts[i + 1]
        else:
            tx, ty = nxt[0], nxt[1]
        yaw = math.atan2(ty - y, tx - x)
        out.append((round(x, 4), round(y, 4), round(yaw, 4)))
    return out


def route_safety(route, obstacle_circles):
    """Vérifie TOUTES les transitions consécutives du parcours (y compris
    départ->premier waypoint et retour final). Retourne la liste des
    indices i dont la transition route[i]->route[i+1] n'est pas sûre."""
    unsafe = []
    for i in range(len(route) - 1):
        if not transition_is_safe(route[i], route[i + 1], obstacle_circles):
            unsafe.append(i)
    return unsafe


def _seg_endpoints(seg):
    return seg[0], seg[-1]


def _transition_cost(prev_point, seg):
    entry, exit_ = _seg_endpoints(seg)
    d_entry = math.hypot(prev_point[0] - entry[0], prev_point[1] - entry[1])
    d_exit = math.hypot(prev_point[0] - exit_[0], prev_point[1] - exit_[1])
    if d_entry <= d_exit:
        return d_entry, entry, exit_
    return d_exit, exit_, entry


def order_segments(segments, obstacle_circles, strategy="geometry",
                   start_xy=None):
    """Ordre de visite des segments + orientation de chacun.

    - "geometry" : ordre boustrophedon de génération (référence P0).
    - "greedy"   : depuis la position courante, segment/entrée les plus
                   proches (petit ensembles : optimal en pratique).
    - "2opt"     : glouton puis 2-opt local sur la séquence (retournement
                   de sous-séquences, directions des segments retournés
                   recalculées).

    Chaque transition choisie est vérifiée ; une transition non sûre n'est
    jamais retenue silencieusement : la stratégie retombe alors sur
    l'ordre géométrique vérifié, et si lui-même n'est pas sûr, les indices
    non sûrs sont remontés dans info (jamais de faux succès).
    Retourne (segments ordonnés avec direction appliquée, info).
    """
    if start_xy is None:
        start_xy = (segments[0][0][0], segments[0][0][1])
    ordered = [list(s) for s in segments]

    def _apply(order):
        out, prev = [], start_xy
        for seg in order:
            _cost, entry, exit_ = _transition_cost(prev, seg)
            if entry == seg[0]:
                out.append(list(seg))
            else:
                out.append(list(reversed(seg)))
            prev = out[-1][-1]
        return out

    def _total(order):
        cost, prev = 0.0, start_xy
        for seg in order:
            c, entry, exit_ = _transition_cost(prev, seg)
            cost += c
            cost += sum(math.hypot(seg[i + 1][0] - seg[i][0],
                                   seg[i + 1][1] - seg[i][1])
                        for i in range(len(seg) - 1))
            prev = exit_
        return cost

    if strategy == "geometry":
        pass
    elif strategy == "greedy":
        remaining = ordered
        order, prev = [], start_xy
        while remaining:
            best = min(
                remaining,
                key=lambda s: _transition_cost(prev, s)[0])
            order.append(best)
            prev = _transition_cost(prev, best)[2]
            remaining = [s for s in remaining if s is not best]
        ordered = order
    elif strategy == "2opt":
        greedy, _ = order_segments(
            segments, obstacle_circles, strategy="greedy",
            start_xy=start_xy)
        # normalise: segments as undirected node sequences with direction
        # chosen later; 2-opt over the ENTRY sequence of endpoints
        order = [list(s) for s in greedy]
        improved = True
        while improved:
            improved = False
            for i in range(len(order) - 1):
                for j in range(i + 1, len(order)):
                    candidate = (order[:i]
                                 + [list(reversed(s))
                                    for s in reversed(order[i:j + 1])]
                                 + order[j + 1:])
                    if _total(candidate) < _total(order) - 1e-9:
                        order = candidate
                        improved = True
        ordered = order
    else:
        raise ValueError(f"unknown ordering strategy: {strategy!r}")

    directed = _apply(ordered)
    unsafe = route_safety(_route_points(directed, start_xy),
                          obstacle_circles)
    info = {"strategy": strategy,
            "transition_length_m": round(
                _transition_length_only(directed, start_xy), 3),
            "unsafe_transitions": len(unsafe)}
    if unsafe and strategy != "geometry":
        # never keep an unsafe exotic order: verified fallback
        return order_segments(segments, obstacle_circles,
                              strategy="geometry", start_xy=start_xy)
    return directed, info


def _route_points(directed, start_xy):
    route = [(start_xy[0], start_xy[1], None)]
    for seg in directed:
        route.extend(seg)
    return route


def _transition_length_only(directed, start_xy):
    total, prev = 0.0, start_xy
    for seg in directed:
        total += math.hypot(seg[0][0] - prev[0], seg[0][1] - prev[1])
        prev = seg[-1]
    return total


# ---------------------------------------------------------------------------
# C1 + C4 : plan optimisé complet, coût explicite

def _assemble_chain(ordered, ring_wps, circles, start, start_pose):
    """Chaîne complète vérifiée : départ -> allées (détours préfixés par
    allée, frontières conservées) -> anneau POI -> retour départ.
    Retourne (nav_lanes, ring_lane, return_lane, flat_route, nb détours,
    nb transitions non réparables)."""
    start_pt = None
    if start is not None:
        start_pt = (start[0], start[1], float(start_pose[2]))
    prev = start_pt
    detours = 0
    unrepaired = 0
    nav_lanes = []
    for seg in ordered:
        chain = ([prev] if prev is not None else []) + list(seg)
        repaired, det, unrep = repair_route(chain, circles)
        detours += det
        unrepaired += unrep
        if repaired and prev is not None and \
                repaired[0][:2] == (prev[0], prev[1]):
            repaired = repaired[1:]
        if not repaired:
            repaired = list(seg)
        nav_lanes.append(repaired)
        prev = repaired[-1]
    ring_lane = []
    if ring_wps:
        chain = ([prev] if prev is not None else []) + list(ring_wps)
        repaired, det, unrep = repair_route(chain, circles)
        detours += det
        unrepaired += unrep
        if repaired and prev is not None and \
                repaired[0][:2] == (prev[0], prev[1]):
            repaired = repaired[1:]
        ring_lane = repaired
        prev = repaired[-1] if repaired else prev
    return_lane = []
    if start_pt is not None:
        repaired, det, unrep = repair_route([prev, start_pt], circles)
        detours += det
        unrepaired += unrep
        if repaired and repaired[0][:2] == (prev[0], prev[1]):
            repaired = repaired[1:]
        return_lane = repaired
    flat = [wp for lane in nav_lanes for wp in lane] + ring_lane + \
        return_lane
    if start_pt is not None and (not flat or flat[0][:2] != start_pt[:2]):
        flat = [start_pt] + flat
    return nav_lanes, ring_lane, return_lane, flat, detours, unrepaired


def plan_zone_route_optimized(polygon_xy, cam_height_m, pitch_down_rad,
                              vfov_deg, far_plane_m, obstacles=(),
                              poi_xy=None, start_pose=None,
                              overlap=LANE_OVERLAP, step_m=NAV_STEP_M,
                              orientation="auto", order="auto",
                              ring=True):
    """Trajectoire de zone optimisée (C1+C2+C4) — référence P0 intacte.

    orientation : "auto" (coût minimal parmi les candidates) ou "x"/"y"
    (référence) ou un theta explicite.
    order       : "auto" (essaye geometry/greedy/2opt, retient le coût
    minimal PARMI LES ORDRES SÛRS ; jamais un ordre non sûr) ou un nom.

    Retourne (route, info). info contient le détail des coûts par
    orientation et par stratégie (benchmark et debug), les transitions non
    sûres éventuelles, et la longueur totale DÉPART INCLUS.
    """
    d_near, d_far, half_width = camera_ground_footprint(
        cam_height_m, pitch_down_rad, vfov_deg, far_plane_m)
    # sommets normalisés en paires (x, y) : le polygone peut arriver en
    # numpy N×3 (polygone map avec z) depuis operator_ui
    polygon_xy = [[float(p[0]), float(p[1])] for p in polygon_xy]
    spacing = lane_spacing_m(half_width, overlap)
    # Cercles mesurés depuis la SURFACE (r + 0,77), même convention que le
    # contrôle de sécurité du lancement — avant V4.7 le rayon était ignoré
    # (0,77 m plats) et le planificateur émettait des waypoints refusés au
    # lancement (divergence preview/lancement, mission V4.7 F4). 0,42 m
    # inchangé, strictement plus sûr.
    circles = [(x, y, CLEARANCE_M + r) for x, y, r in obstacles]

    if orientation == "auto":
        thetas = candidate_thetas(polygon_xy)
    elif orientation == "x":
        thetas = [0.0]
    elif orientation == "y":
        thetas = [math.pi / 2.0]
    else:
        thetas = [float(orientation)]

    strategies = ["geometry", "greedy", "2opt"] if order == "auto" \
        else [order]

    start = None
    if start_pose is not None:
        start = (float(start_pose[0]), float(start_pose[1]))

    best = None
    per_orientation = []
    for theta in thetas:
        try:
            segments = lanes_for_theta(
                polygon_xy, theta, spacing, obstacle_circles=circles,
                step_m=step_m)
        except ValueError:
            continue
        if not segments:
            continue
        flat = [wp for seg in segments for wp in seg]
        if len(flat) < 2:
            continue
        ring_wps = []
        if ring and poi_xy is not None:
            ring_wps = [wp for wp in ring_waypoints(poi_xy)
                        if all(_point_clearance(wp[0], wp[1], ox, oy)
                               >= clearance - 1e-9
                               for ox, oy, clearance in circles)]
        for strategy in strategies:
            ordered, order_info = order_segments(
                segments, circles, strategy=strategy, start_xy=start)
            nav_lanes, ring_lane, return_lane, full, detours, unrepaired = \
                _assemble_chain(ordered, ring_wps, circles, start,
                                start_pose)
            unsafe = route_safety(full, circles)
            length = _route_length(
                [wp for lane in nav_lanes for wp in lane] + ring_wps)
            total = _route_length(full)
            candidate = {
                "theta": theta, "strategy": strategy,
                "route": full,
                "lanes": nav_lanes,
                "ring_lane": ring_lane,
                "return_lane": return_lane,
                "total_length_m": round(total, 3),
                "lane_length_m": round(length, 3),
                "waypoints": len(full),
                "segments": len(segments),
                "ring_views": len(ring_wps),
                "detour_points": detours,
                "unrepaired_transitions": unrepaired,
                "unsafe_transitions": len(unsafe),
                "order_info": order_info,
            }
            per_orientation.append({
                "theta": round(theta, 4),
                "strategy": strategy,
                "total_length_m": candidate["total_length_m"],
                "lane_length_m": candidate["lane_length_m"],
                "waypoints": candidate["waypoints"],
                "segments": candidate["segments"],
                "detour_points": detours,
                "unsafe_transitions": candidate["unsafe_transitions"],
            })
            if candidate["unsafe_transitions"] == 0 and \
                    (best is None or
                     candidate["total_length_m"] < best["total_length_m"]):
                best = candidate
    if best is None and per_orientation:
        # aucun ordre entièrement sûr : le meilleur (coût minimal) est
        # retourné AVEC ses transitions non sûres signalées (jamais un
        # faux succès) ; le gate aval décidera.
        best = min(per_orientation,
                   key=lambda c: c["total_length_m"])
        theta = best["theta"]
        segments = lanes_for_theta(polygon_xy, theta, spacing,
                                   obstacle_circles=circles, step_m=step_m)
        ordered, order_info = order_segments(
            segments, circles, strategy=best["strategy"], start_xy=start)
        ring_wps = [wp for wp in (ring_waypoints(poi_xy) if ring and
                                  poi_xy is not None else [])
                    if all(_point_clearance(wp[0], wp[1], ox, oy)
                           >= clearance - 1e-9
                           for ox, oy, clearance in circles)]
        nav_lanes, ring_lane, return_lane, route, detours, unrepaired = \
            _assemble_chain(ordered, ring_wps, circles, start, start_pose)
        unsafe = route_safety(route, circles)
        best = {
            "theta": theta, "strategy": best["strategy"], "route": route,
            "lanes": nav_lanes,
            "ring_lane": ring_lane,
            "return_lane": return_lane,
            "total_length_m": best["total_length_m"],
            "lane_length_m": best["lane_length_m"],
            "waypoints": len(route),
            "segments": best["segments"],
            "ring_views": len(ring_wps),
            "detour_points": detours,
            "unrepaired_transitions": unrepaired,
            "unsafe_transitions": len(unsafe),
            "order_info": order_info,
        }
    if best is None:
        raise ValueError(
            "parcours impossible dans ce polygone : aucune orientation ne "
            "laisse au moins deux points d'allée après la marge de "
            "dégagement (0,42 m) ; tracez un rectangle plus grand")

    info = {
        "footprint": {"d_near_m": round(d_near, 4),
                      "d_far_m": round(d_far, 4),
                      "half_width_m": round(half_width, 4)},
        "lane_spacing_m": round(spacing, 4),
        "orientation_rad": round(best["theta"], 4),
        "order_strategy": best["strategy"],
        "total_length_m": best["total_length_m"],
        "lane_length_m": best["lane_length_m"],
        "waypoints": best["route"],
        "waypoint_count": len(best["route"]),
        "segments": best["segments"],
        "ring_views": best["ring_views"],
        "lanes": best.get("lanes") or [best["route"]],
        "ring_lane": best.get("ring_lane") or [],
        "return_lane": best.get("return_lane") or [],
        "detour_points": best.get("detour_points", 0),
        "unrepaired_transitions": best.get("unrepaired_transitions", 0),
        "unsafe_transitions": best["unsafe_transitions"],
        "candidate_costs": per_orientation,
    }
    return best["route"], info


def _route_length(route):
    return sum(math.hypot(route[i + 1][0] - route[i][0],
                          route[i + 1][1] - route[i][1])
               for i in range(len(route) - 1))


def repair_lanes(lanes, obstacle_circles, start_xy=None):
    """Répare les transitions ENTRE allées (et depuis le départ) en
    préfixant chaque allée par les points de détour nécessaires. Les
    waypoints des allées elles-mêmes ne sont jamais déplacés.
    Retourne (allées réparées, nb détours, nb transitions non réparables)."""
    if not lanes:
        return [list(l) for l in lanes], 0, 0
    prev = None
    if start_xy is not None:
        prev = (float(start_xy[0]), float(start_xy[1]))
    out = []
    detours = 0
    unrepaired = 0
    for lane in lanes:
        chain = ([prev] if prev is not None else []) + list(lane)
        repaired, det, unrep = repair_route(chain, obstacle_circles)
        detours += det
        unrepaired += unrep
        if repaired and prev is not None and \
                repaired[0][:2] == (prev[0], prev[1]):
            repaired = repaired[1:]
        out.append(repaired if repaired else list(lane))
        if repaired:
            prev = repaired[-1]
    return out, detours, unrepaired
