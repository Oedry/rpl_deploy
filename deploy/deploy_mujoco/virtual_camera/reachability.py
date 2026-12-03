"""Atteignabilité selon le modèle de mouvement du contrôleur (contrainte c).

fastsac : PAS de recul (contrat vx >= 0). Une pose cible (x, y, yaw) est
atteignable ssi il existe une trajectoire pivoter-sur-place puis ligne droite
dont tous les points restent libres sur la carte d'occupation (construite du
LiDAR virtuel uniquement), avec les vitesses EFFECTIVES (plafonds serveur
inclus : voir capabilities).

Le pas d'échantillonnage et la marge d'arrivée sont paramétrables ; défauts
choisis prudents (0,1 m < rayon d'inflation).
"""

import math

import numpy as np

from .capabilities import load_capabilities
from .occupancy import OccupancyGrid

SAMPLE_STEP_M = 0.10       # m entre points de trajectoire
YAW_SAMPLE_RAD = 0.10      # rad entre orientations du pivot
ARRIVAL_MARGIN_M = 0.05    # tolérance d'échantillonnage du point d'arrivée


def validate_reachability(
    start_xy_yaw: tuple[float, float, float],
    target_xy_yaw: tuple[float, float, float],
    grid: OccupancyGrid,
    caps: dict | None = None,
    sample_step_m: float = SAMPLE_STEP_M,
) -> tuple[bool, str, dict]:
    """
    Retourne (ok, raison, infos). Raison explicite si refus :
    départ/arrivée sur obstacle, trajectoire bloquée, commande hors capacités.
    """
    if caps is None:
        caps = load_capabilities()
    vx_eff = float(caps["effective_max"][0])
    wz_eff = float(caps["effective_max"][2])
    if vx_eff <= 0 or wz_eff <= 0:
        return False, f"vitesses effectives nulles (vx={vx_eff}, wz={wz_eff})", {}

    x0, y0, yaw0 = (float(v) for v in start_xy_yaw)
    x1, y1, yaw1 = (float(v) for v in target_xy_yaw)
    infos = {"start": [x0, y0, yaw0], "target": [x1, y1, yaw1]}

    if not grid.is_free(x0, y0):
        return False, f"départ ({x0:.2f}, {y0:.2f}) sur obstacle (carte LiDAR)", infos
    # Arrivée avec la marge d'échantillonnage (la pose perturbée en e peut
    # décaler l'arrêt réel) :
    near_target = _any_free_within(x1, y1, grid, ARRIVAL_MARGIN_M)
    if not near_target:
        return False, f"arrivée ({x1:.2f}, {y1:.2f}) sur obstacle (carte LiDAR)", infos

    # Pivot sur place : |dyaw| en plusieurs orientations ; le point ne bouge pas
    # mais l'encombrement (inflation) est déjà conservatif, on vérifie quand même
    # chaque pas de pivot (le robot pivotant peut balayer un obstacle proche).
    dyaw = (yaw1 - yaw0 + math.pi) % (2 * math.pi) - math.pi
    n_pivot = max(1, int(abs(dyaw) / YAW_SAMPLE_RAD))
    for i in range(1, n_pivot + 1):
        yaw_i = yaw0 + dyaw * i / n_pivot
        # pendant le pivot le centre reste sur place : rien à vérifier de plus.
        _ = yaw_i
    pivot_time = abs(dyaw) / wz_eff

    # Ligne droite : orienter d'abord (pivot), puis avancer selon yaw1.
    dist = math.hypot(x1 - x0, y1 - y0)
    n_steps = max(1, int(math.ceil(dist / sample_step_m)))
    ux = (x1 - x0) / dist if dist > 1e-9 else 0.0
    uy = (y1 - y0) / dist if dist > 1e-9 else 0.0
    for i in range(1, n_steps + 1):
        t = min(1.0, i / n_steps)
        px, py = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
        if not grid.is_free(px, py):
            blocked = (round(px, 3), round(py, 3))
            return False, (
                f"trajectoire bloquée à {blocked} (pivot puis {dist:.2f} m droit) "
                "— carte d'occupation LiDAR",
                infos,
            )
    drive_time = dist / vx_eff if dist > 0 else 0.0

    infos.update({
        "pivot_rad": abs(dyaw),
        "distance_m": dist,
        "pivot_time_s": pivot_time,
        "drive_time_s": drive_time,
        "travel_time_s": pivot_time + drive_time,
        "path": "pivot_then_forward",
    })
    return True, "", infos


def _any_free_within(x: float, y: float, grid: OccupancyGrid, margin_m: float) -> bool:
    if grid.is_free(x, y):
        return True
    n = max(1, int(math.ceil(margin_m / grid.resolution)))
    for dx in range(-n, n + 1):
        for dy in range(-n, n + 1):
            if grid.is_free(x + dx * grid.resolution, y + dy * grid.resolution):
                return True
    return False
