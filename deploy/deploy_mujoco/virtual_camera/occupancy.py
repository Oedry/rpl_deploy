"""Carte d'occupation construite UNIQUEMENT à partir du LiDAR virtuel (contrainte c).

Aucune lecture du XML de scène ici (contrainte k) : la grille ne connaît que les
points renvoyés par G1ROS2Sensors.lidar_points() (raycast mj_multiRay, même
paramétrage que la sim : 180x48, FOV -7..+52, 40 m). Les points sont convertis
en repère monde avec la pose mid360 du robot virtuel.

Modèle : plan de sol supposé plat à z=0 (limitation documentée : le terrain RPL
a une pente et des escaliers — la carte d'occupation 2D n'y est qu'indicative ;
les scénarios de la tâche E sont plats). Obstacles = points à 0.10 < z < 1.60 m
(hauteur utile du G1), grille 2D avec inflation du rayon robot.
"""

import math

import numpy as np

CELL_SIZE = 0.05          # m
ROBOT_RADIUS = 0.35       # m, rayon d'encombrement horizontal du G1 (inflation)
OBSTACLE_Z_MIN = 0.10     # m : au-dessus du sol (filtre les impacts du plancher)
OBSTACLE_Z_MAX = 1.60     # m : hauteur utile robot


class OccupancyGrid:
    def __init__(self, resolution: float = CELL_SIZE, robot_radius: float = ROBOT_RADIUS):
        self.resolution = resolution
        self.robot_radius = robot_radius
        self.origin = np.zeros(2)
        self.occupied: set[tuple[int, int]] = set()
        self.inflated: set[tuple[int, int]] | None = None

    # ------------------------------------------------------------ construction
    def build_from_points(self, points_sensor: np.ndarray, sensor_pos_world: np.ndarray,
                          sensor_R_world: np.ndarray) -> "OccupancyGrid":
        """points_sensor : (N,3) repère capteur (sortie lidar_points())."""
        pts_world = points_sensor @ np.asarray(sensor_R_world).T + np.asarray(sensor_pos_world)
        obstacle = pts_world[
            (pts_world[:, 2] > OBSTACLE_Z_MIN) & (pts_world[:, 2] < OBSTACLE_Z_MAX)
        ]
        if obstacle.size:
            lo = obstacle[:, :2].min(axis=0) - 2.0
            self.origin = lo
        cells = {
            (int((px - self.origin[0]) / self.resolution),
             int((py - self.origin[1]) / self.resolution))
            for px, py in obstacle[:, :2]
        }
        self.occupied = cells
        self.inflated = None
        return self

    def _inflate(self) -> set[tuple[int, int]]:
        if self.inflated is None:
            r = int(math.ceil(self.robot_radius / self.resolution))
            out: set[tuple[int, int]] = set()
            for (cx, cy) in self.occupied:
                for dx in range(-r, r + 1):
                    for dy in range(-r, r + 1):
                        if dx * dx + dy * dy <= r * r:
                            out.add((cx + dx, cy + dy))
            self.inflated = out
        return self.inflated

    # ------------------------------------------------------------------ query
    def is_free(self, x: float, y: float) -> bool:
        """Libre = aucune cellule occupée (inflation robot) à (x, y)."""
        if not self.occupied:
            return True
        cx = int((x - self.origin[0]) / self.resolution)
        cy = int((y - self.origin[1]) / self.resolution)
        return (cx, cy) not in self._inflate()

    def as_image(self, margin_m: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """(grille 2D uint8 0/255, origine) pour sauvegarde/diagnostic."""
        if not self.occupied:
            return np.zeros((1, 1), dtype=np.uint8), self.origin
        cells = np.array(sorted(self.occupied))
        lo = cells.min(axis=0) - int(margin_m / self.resolution)
        hi = cells.max(axis=0) + int(margin_m / self.resolution) + 1
        img = np.zeros((hi[1] - lo[1], hi[0] - lo[0]), dtype=np.uint8)
        for cx, cy in self._inflate():
            ix, iy = cx - lo[0], cy - lo[1]
            if 0 <= ix < img.shape[1] and 0 <= iy < img.shape[0]:
                img[iy, ix] = 255
        return img, self.origin + lo * self.resolution
