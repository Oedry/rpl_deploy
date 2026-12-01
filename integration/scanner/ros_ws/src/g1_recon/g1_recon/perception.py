"""V4.3: cartographie fondée sur les capteurs (RGB-D maintenant, LiDAR prêt).

Séparation stricte des trois sources (mission V4.3 §3) :
- adaptateur RGB-D  : profondeur d435i + pose TF map->caméra (implémenté) ;
- adaptateur LiDAR  : interface prête, NON activé (pas de capteur simulé) ;
- ground truth MuJoCo : JAMAIS dans la carte opérationnelle — réservée aux
  tests et à la comparaison (environment_map.py, étiquetée « référence »).

Représentation hybride (mission §5, option 3) :
- occupancy grid 2D (libre/occupé/inconnu + fraîcheur) pour la SÉCURITÉ —
  sert au planificateur existant (obstacles [(x, y, r)], marge 0,42 m
  appliquée par plan_zone_follow, inchangée) ;
- BEV colorée (couleurs moyennes RGB par cellule) pour la COMPRÉHENSION
  visuelle uniquement — jamais une preuve de faisabilité.

Une cellule inconnue reste inconnue : rien ne la remplit (ni GT, ni
interpolation). Points filtrés : NaN/Inf, hors bandes de hauteur, sol
(z<z_floor -> cellule LIBRE), au-dessus de la tête (z>z_head -> ignoré).

Pur numpy/scipy : testable hors ROS, mémoire bornée (grille fixe).
"""
import base64
import math

import numpy as np

try:
    from scipy import ndimage
except ImportError:  # scipy est présent dans le conteneur ; garde-fou honnête
    ndimage = None

# Grille : 16 x 16 m à 5 cm = 320 x 320 cellules (~2,3 Mo, borné).
GRID_EXTENT_M = 16.0
GRID_RES_M = 0.05
GRID_ORIGIN_XY = (-8.0, -8.0)
DEPTH_MIN_M = 0.15
DEPTH_MAX_M = 8.0
DEPTH_PERCENTILES = (1, 5, 25, 50, 75, 95, 99)
DEPTH_PERCENTILE_MAX_SAMPLES = 65536


def click_point_from_depth(depth, x, y, intrinsics, map_to_camera,
                           window=7, z_min_m=DEPTH_MIN_M,
                           z_max_m=DEPTH_MAX_M):
    """Resolve a clicked pixel to map XYZ, rejecting invalid depth first."""
    from g1_recon.operator_selection import (
        SelectionError,
        pixel_to_map,
        reject_bare_floor_click,
        robust_click_depth,
    )

    depth_value = robust_click_depth(depth, x, y, window=window)
    if depth_value is None:
        raise SelectionError(
            f"no valid depth around pixel ({int(x)},{int(y)})")
    if not float(z_min_m) <= depth_value <= float(z_max_m):
        raise SelectionError(
            f"depth {depth_value:.3f} m outside valid range "
            f"[{float(z_min_m):.3f}, {float(z_max_m):.3f}] m")
    point = pixel_to_map(x, y, depth_value, intrinsics, map_to_camera)
    reject_bare_floor_click(point)
    return point, depth_value


def clicked_zone_polygon(point_xy, side_m):
    """Return a square map-frame polygon centered on a measured click."""
    point = np.asarray(point_xy, dtype=np.float64).reshape(-1)
    side = float(side_m)
    if point.size < 2 or not np.isfinite(point[:2]).all():
        raise ValueError("click point must contain finite map-frame x and y")
    if not math.isfinite(side) or side <= 0.0:
        raise ValueError("clicked zone side must be finite and positive")
    x, y = float(point[0]), float(point[1])
    half = side / 2.0
    return [[x - half, y - half], [x + half, y - half],
            [x + half, y + half], [x - half, y + half]]

# Bandes de hauteur pour la navigation du G1 (marcheur, ~1,3 m de haut) :
# un point sous z_floor marque la cellule LIBRE (rayon au ras du sol) ;
# entre z_floor et z_head la cellule est OCCUPÉE ; au-dessus, ignoré
# (arche, plafond : ne bloque pas le G1).
Z_FLOOR_M = 0.06
Z_HEAD_M = 1.35

# Classification d'une cellule (observations accumulées) :
MIN_HITS_OCCUPIED = 3
MIN_MISS_FREE = 3
FREE_IF_HIT_RATIO_BELOW = 0.35

# Mise à jour : n'ingère une frame que si le robot a assez bougé
# (économie CPU) ou toutes les INGEST_MAX_AGE_S secondes.
INGEST_MOVE_M = 0.06
INGEST_YAW_RAD = 0.10
INGEST_MAX_AGE_S = 2.0

# Obstacles extraits du grid, tels que le planificateur les attend
# [(x, y, rayon_physique)] — la marge 0,42 m reste appliquée par
# plan_zone_follow, comme pour la GT.
OBSTACLE_MIN_CELLS = 2
OBSTACLE_MAX_R_M = 1.2

CODE_UNKNOWN, CODE_FREE, CODE_OCCUPIED = 0, 1, 2

UNKNOWN_COLOR = (232, 234, 237)
FREE_COLOR = (250, 251, 252)


# ---------------------------------------------------------------------------
# Reprojection RGB-D -> nuage 3D dans map


def _xyz_bounds(points):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] == 0 or points.shape[1] < 3:
        return None, None
    finite = np.isfinite(points[:, :3]).all(axis=1)
    if not finite.any():
        return None, None
    values = points[finite, :3]
    return ([round(float(v), 6) for v in values.min(axis=0)],
            [round(float(v), 6) for v in values.max(axis=0)])


def decode_depth_image(data, height, width, step, encoding, is_bigendian):
    """Decode a ROS 32FC1 Image without unit conversion or row-padding loss."""
    if encoding != "32FC1":
        raise ValueError(f"unsupported depth image encoding: {encoding!r}")
    height, width, step = int(height), int(width), int(step)
    if height < 1 or width < 1:
        raise ValueError("depth image dimensions must be positive")
    row_bytes = width * 4
    if step < row_bytes:
        raise ValueError(
            f"depth image step {step} is smaller than row size {row_bytes}")
    view = memoryview(data)
    expected_bytes = height * step
    if len(view) != expected_bytes:
        raise ValueError(
            f"depth image has {len(view)} bytes; expected {expected_bytes}")
    dtype = np.dtype(">f4" if is_bigendian else "<f4")
    image = np.ndarray(
        (height, width), dtype=dtype, buffer=view, strides=(step, 4))
    return image.astype(np.float32, copy=True)


def depth_value_statistics(depth, max_samples=DEPTH_PERCENTILE_MAX_SAMPLES):
    """Full-image counts/range and deterministic sampled finite percentiles."""
    max_samples = int(max_samples)
    if max_samples < 1:
        raise ValueError("max_samples must be positive")
    values = np.asarray(depth, dtype=np.float32).reshape(-1)
    finite_mask = np.isfinite(values)
    finite_values = values[finite_mask]
    positive_values = finite_values[finite_values > 0.0]
    stride = max(1, int(math.ceil(values.size / max_samples)))
    sampled = values[::stride]
    finite_sample = sampled[np.isfinite(sampled)]
    positive_sample = finite_sample[finite_sample > 0.0]

    def summarize(population, sample):
        if population.size == 0:
            return {
               "count": 0, "min": None, "max": None,
               "percentiles": None, "sample_count": 0, "sample_stride": None,
            }
        if sample.size == 0:
            return {
               "count": int(population.size),
               "min": round(float(population.min()), 6),
               "max": round(float(population.max()), 6),
               "percentiles": None, "sample_count": 0,
               "sample_stride": stride,
            }
        percentile_values = np.percentile(sample, DEPTH_PERCENTILES)
        return {
            "count": int(population.size),
            "min": round(float(population.min()), 6),
            "max": round(float(population.max()), 6),
            "percentiles": {
               f"p{percentile:02d}": round(float(value), 6)
               for percentile, value in zip(
                   DEPTH_PERCENTILES, percentile_values)
            },
            "sample_count": int(sample.size),
            "sample_stride": stride,
        }

    return {
        "pixel_count": int(values.size),
        "zero_count": int((values == 0.0).sum()),
        "nan_count": int(np.isnan(values).sum()),
        "inf_count": int(np.isinf(values).sum()),
        "positive_finite_count": int(positive_values.size),
        "negative_finite_count": int((finite_values < 0.0).sum()),
        "finite": summarize(finite_values, finite_sample),
        "positive_finite": summarize(positive_values, positive_sample),
    }


def reproject_depth(depth, intrinsics, map_to_camera, stride=4,
                   z_min=DEPTH_MIN_M, z_max=DEPTH_MAX_M, color=None,
                   diagnostics=None):
    """Axial-Z depth pixels -> points Nx3 in map (+ optional colors).

    `depth` is HxW float32 metres (32FC1); `intrinsics` is
    (fx, fy, cx, cy). The validity bounds apply to optical-axis Z in metres,
    not Euclidean ray length.
    `map_to_camera` 4x4 (caméra optique -> map), même convention que la
    reconstruction TSDF (operator_selection.pixel_to_map). Sous-échantillonne
    d'un pas `stride` (économie : 640x480 -> 160x120 points max). Le sol de
    la scène n'est PAS exclu ici : les bandes de hauteur le traitent.
    """
    depth = np.asarray(depth, dtype=np.float64)
    h, w = depth.shape
    in_range = np.isfinite(depth) & (depth >= z_min) & (depth <= z_max)
    finite_positive = np.isfinite(depth) & (depth > 0.0)
    positive_below_min = finite_positive & (depth < z_min)
    finite_above_max = np.isfinite(depth) & (depth > z_max)
    vs = np.arange(0, h, stride)
    us = np.arange(0, w, stride)
    sub = depth[np.ix_(vs, us)]
    valid = np.isfinite(sub) & (sub >= z_min) & (sub <= z_max)
    vv, uu = np.meshgrid(vs, us, indexing="ij")
    z = sub[valid]
    u = uu[valid].astype(np.float64)
    v = vv[valid].astype(np.float64)
    fx, fy, cx, cy = (float(k) for k in intrinsics)
    x_cam = (u - cx) / fx * z
    y_cam = (v - cy) / fy * z
    pts_cam = np.stack([x_cam, y_cam, z], axis=1)
    rot = np.asarray(map_to_camera, dtype=np.float64)[:3, :3]
    tvec = np.asarray(map_to_camera, dtype=np.float64)[:3, 3]
    pts_map = pts_cam @ rot.T + tvec
    if diagnostics is not None:
        map_finite = np.isfinite(pts_map).all(axis=1)
        map_min, map_max = _xyz_bounds(pts_map)
        depth_values = depth[in_range]
        diagnostics.update({
            "depth_filter_z_min_m": float(z_min),
            "depth_filter_z_max_m": float(z_max),
            "depth_measurement": "axial_z_m",
            "depth_raw_stats": depth_value_statistics(depth),
            "depth_shape_hw": [int(h), int(w)],
            "depth_pixels_total": int(depth.size),
            "depth_pixels_finite_positive": int(finite_positive.sum()),
            "depth_pixels_zero": int((depth == 0.0).sum()),
            "depth_pixels_nonfinite": int((~np.isfinite(depth)).sum()),
            "depth_pixels_positive_below_min": int(
                positive_below_min.sum()),
            "depth_pixels_in_range": int(in_range.sum()),
            "depth_pixels_above_max": int(finite_above_max.sum()),
            "depth_range_valid_min_max_m": (
                [round(float(depth_values.min()), 6),
                 round(float(depth_values.max()), 6)]
                if depth_values.size else None),
            "depth_sampled_pixels": int(valid.size),
            "depth_sampled_valid_pixels": int(valid.sum()),
            "depth_sampled_positive_below_min": int(
                (np.isfinite(sub) & (sub > 0.0) & (sub < z_min)).sum()),
            "depth_sampled_above_max": int(
                (np.isfinite(sub) & (sub > z_max)).sum()),
            "points_camera": int(len(pts_cam)),
            "points_after_tf": int(map_finite.sum()),
            "points_tf_nonfinite": int(len(pts_map) - map_finite.sum()),
            "points_map_xyz_min": map_min,
            "points_map_xyz_max": map_max,
        })
    colors = None
    if color is not None:
        rgb = np.asarray(color, dtype=np.uint8)
        colors = rgb[np.ix_(vs, us)][valid]
    return pts_map, colors


def heading_endpoint_xy(robot_pose, length_m=1.0):
    """Map-frame endpoint in the robot's forward direction, or None."""
    if robot_pose is None:
        return None
    if len(robot_pose) != 3:
        raise ValueError("robot_pose must be (x, y, yaw)")
    x, y, yaw = (float(value) for value in robot_pose)
    length_m = float(length_m)
    if not all(math.isfinite(value) for value in (x, y, yaw, length_m)) \
            or length_m <= 0.0:
        raise ValueError("robot pose and heading length must be finite")
    return (x + length_m * math.cos(yaw),
            y + length_m * math.sin(yaw))


def reproject_lidar_points(points_map):
    """Adaptateur LiDAR (points déjà dans map) : filtrage commun uniquement.

    Accepte un Nx3 (ou Nx6 avec rgb) — LaserScan/PointCloud2 seront
    transformés en amont par le futur adaptateur ROS. Mêmes filtres que le
    RGB-D : valeurs finies uniquement.
    """
    pts = np.asarray(points_map, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3:
        return pts[:0].reshape(0, 3)
    finite = np.isfinite(pts[:, :3]).all(axis=1)
    return pts[finite, :3]


# ---------------------------------------------------------------------------
# Occupancy grid


class OccupancyGrid:
    """Grille d'occupation 2D bornée : libre / occupé / inconnu + BEV.

    - hit/miss : observations accumulées par cellule (uint16, saturé) ;
    - last_seen : fraîcheur (secondes, epoch) par cellule ;
    - rgb_sum/rgb_n : moyenne de couleur pour la BEV (visualisation).
    Une cellule jamais touchée reste INCONNUE : aucun remplissage.
    """

    def __init__(self, extent_m=GRID_EXTENT_M, res_m=GRID_RES_M,
                 origin_xy=GRID_ORIGIN_XY, z_floor_m=Z_FLOOR_M,
                 z_obstacle_max_m=Z_HEAD_M, origin_mode="fixed"):
        extent_m, res_m = float(extent_m), float(res_m)
        if not math.isfinite(extent_m) or not math.isfinite(res_m) \
                or extent_m <= 0.0 or res_m <= 0.0:
            raise ValueError("grid extent and resolution must be positive")
        n = int(round(extent_m / res_m))
        if n < 1 or not math.isclose(n * res_m, extent_m,
                                    rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("grid extent must be an integer multiple "
                             "of its resolution")
        if len(origin_xy) != 2 or not all(
                math.isfinite(float(value)) for value in origin_xy):
            raise ValueError("grid origin must contain two finite values")
        if origin_mode not in ("fixed", "camera_start"):
            raise ValueError("origin_mode must be 'fixed' or 'camera_start'")
        z_floor_m = float(z_floor_m)
        z_obstacle_max_m = float(z_obstacle_max_m)
        if not math.isfinite(z_floor_m) \
                or not math.isfinite(z_obstacle_max_m) \
                or z_floor_m < 0.0 or z_obstacle_max_m <= z_floor_m:
            raise ValueError("invalid BEV height bands")
        self.res = float(res_m)
        self.configured_origin = (float(origin_xy[0]), float(origin_xy[1]))
        self.origin = self.configured_origin
        self.origin_mode = origin_mode
        self.origin_anchor_xy = None
        self.n = n
        self.z_floor_m = z_floor_m
        self.z_obstacle_max_m = z_obstacle_max_m
        self.generation = 0
        self.revision = 0
        self.hit = np.zeros((self.n, self.n), dtype=np.uint16)
        self.miss = np.zeros((self.n, self.n), dtype=np.uint16)
        self.last_seen = np.full((self.n, self.n), np.nan, dtype=np.float32)
        self.rgb_sum = np.zeros((self.n, self.n, 3), dtype=np.float32)
        self.rgb_n = np.zeros((self.n, self.n), dtype=np.uint16)

    # -- coordonnées --------------------------------------------------------
    def cell_of(self, x, y):
        c = math.floor((x - self.origin[0]) / self.res)
        r = math.floor((y - self.origin[1]) / self.res)
        return r, c

    def inside(self, x, y):
        r, c = self.cell_of(x, y)
        return 0 <= r < self.n and 0 <= c < self.n

    def cell_center(self, r, c):
        return (self.origin[0] + (c + 0.5) * self.res,
                self.origin[1] + (r + 0.5) * self.res)

    def anchor_on_camera(self, x, y):
        """Centre la grille bornée sur la première pose caméra map réelle."""
        if self.origin_mode != "camera_start" or self.origin_anchor_xy is not None:
            return False
        x, y = float(x), float(y)
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("camera map position must be finite")
        if self.revision or self.hit.any() or self.miss.any():
            raise RuntimeError("cannot anchor a grid after observations")
        extent = self.n * self.res
        center_x = math.floor(x / self.res) * self.res
        center_y = math.floor(y / self.res) * self.res
        self.origin = (center_x - extent / 2.0,
                       center_y - extent / 2.0)
        self.origin_anchor_xy = (x, y)
        return True

    # -- intégration --------------------------------------------------------
    def integrate(self, points_map, sensor_xy, stamp_s, colors=None):
        """Une observation : points 3D (map) vus depuis sensor_xy (map).

        - points dans la bande [z_floor, z_head] -> cellule OCCUPÉE + couleur ;
        - points au sol (z < z_floor) -> cellule LIBRE + rayon capteur->point
          marqué LIBRE (le rayon passe au-dessus du sol, sous le plan d'obstacle
          bas : approximation 2D standard) ;
        - points au-dessus de z_head -> ignorés pour la navigation.
        """
        pts = np.asarray(points_map, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] < 3:
            return {
                "occupied": 0, "free": 0, "points_input": 0,
                "points_finite": 0, "points_xy_in_bounds": 0,
                "points_xy_out_of_bounds": 0, "points_below_floor": 0,
                "points_obstacle_band": 0, "points_above_obstacle_max": 0,
                "points_below_floor_in_bounds": 0,
                "points_obstacle_band_in_bounds": 0,
                "points_above_obstacle_max_in_bounds": 0,
            }
        points_input = len(pts)
        finite_mask = np.isfinite(pts[:, :3]).all(axis=1)
        pts = pts[finite_mask]
        if colors is not None:
            colors = np.asarray(colors)[finite_mask]
        z = pts[:, 2]
        stamp_s = float(stamp_s)
        n_new = 0

        occ_mask = (z >= self.z_floor_m) & (z <= self.z_obstacle_max_m)
        floor_mask = z < self.z_floor_m
        above_mask = z > self.z_obstacle_max_m
        inside_xy = (
            (pts[:, 0] >= self.origin[0])
            & (pts[:, 0] < self.origin[0] + self.n * self.res)
            & (pts[:, 1] >= self.origin[1])
            & (pts[:, 1] < self.origin[1] + self.n * self.res)
        )
        if occ_mask.any():
            occ = pts[occ_mask]
            rs = ((occ[:, 1] - self.origin[1]) / self.res).astype(np.int64)
            cs = ((occ[:, 0] - self.origin[0]) / self.res).astype(np.int64)
            ok = (rs >= 0) & (rs < self.n) & (cs >= 0) & (cs < self.n)
            rs, cs = rs[ok], cs[ok]
            if rs.size:
                np.add.at(self.hit, (rs, cs), 1)
                # fmax : last_seen initialisé à NaN, maximum le propagerait
                np.fmax.at(self.last_seen, (rs, cs), stamp_s)
                if colors is not None:
                    col = np.asarray(colors, dtype=np.float64)[occ_mask][ok]
                    np.add.at(self.rgb_sum, (rs, cs), col)
                    np.add.at(self.rgb_n, (rs, cs), 1)
                n_new = int(rs.size)

        # LIBRE = sol réellement mesuré uniquement. PAS de marquage libre
        # par rayon 2D : un rayon vers un point de sol lointain passe
        # AU-DESSUS d'obstacles bas et les déclarerait « libres » à tort
        # (faux négatif = danger). Une cellule n'est libre que si son sol
        # a été observé (tout obstacle au-dessus l'aurait occultée).
        n_free = 0
        if floor_mask.any():
            fl = pts[floor_mask]
            rs = ((fl[:, 1] - self.origin[1]) / self.res).astype(np.int64)
            cs = ((fl[:, 0] - self.origin[0]) / self.res).astype(np.int64)
            ok = (rs >= 0) & (rs < self.n) & (cs >= 0) & (cs < self.n)
            np.add.at(self.miss, (rs[ok], cs[ok]), 1)
            np.fmax.at(self.last_seen, (rs[ok], cs[ok]), stamp_s)
            n_free = int(ok.sum())

        if n_new or n_free:
            self.revision += 1
        return {
            "occupied": n_new,
            "free": n_free,
            "points_input": int(points_input),
            "points_finite": int(len(pts)),
            "points_xy_in_bounds": int(inside_xy.sum()),
            "points_xy_out_of_bounds": int((~inside_xy).sum()),
            "points_below_floor": int(floor_mask.sum()),
            "points_obstacle_band": int(occ_mask.sum()),
            "points_above_obstacle_max": int(above_mask.sum()),
            "points_below_floor_in_bounds": int(
                (floor_mask & inside_xy).sum()),
            "points_obstacle_band_in_bounds": int(
                (occ_mask & inside_xy).sum()),
            "points_above_obstacle_max_in_bounds": int(
                (above_mask & inside_xy).sum()),
        }

    # -- classification ------------------------------------------------------
    def classify(self):
        """uint8 {0 inconnu, 1 libre, 2 occupé} d'après hit/miss accumulés."""
        total = self.hit.astype(np.int32) + self.miss.astype(np.int32)
        ratio = np.where(total > 0,
                         self.hit.astype(np.float64) / np.maximum(total, 1),
                         0.0)
        occ = (self.hit >= MIN_HITS_OCCUPIED) & (ratio >= FREE_IF_HIT_RATIO_BELOW)
        free = (self.miss >= MIN_MISS_FREE) & ~occ
        out = np.zeros((self.n, self.n), dtype=np.uint8)
        out[free] = CODE_FREE
        out[occ] = CODE_OCCUPIED
        return out

    # -- obstacles pour le planificateur --------------------------------------
    def obstacles(self, min_cells=OBSTACLE_MIN_CELLS):
        """Composantes occupées -> [(x, y, r_physique)] (même contrat que GT).

        La marge 0,42 m reste appliquée par plan_zone_follow — inchangée.
        """
        if ndimage is None:
            raise RuntimeError("scipy indisponible : extraction d'obstacles "
                               "impossible")
        occ = self.classify() == CODE_OCCUPIED
        labels, n = ndimage.label(occ, structure=np.ones((3, 3), bool))
        out = []
        for label in range(1, n + 1):
            rs, cs = np.nonzero(labels == label)
            if rs.size < min_cells:
                continue
            cx = self.origin[0] + (cs.mean() + 0.5) * self.res
            cy = self.origin[1] + (rs.mean() + 0.5) * self.res
            r = max((self.cell_center(r_, c_) for r_, c_ in zip(rs, cs)),
                    key=lambda p: math.hypot(p[0] - cx, p[1] - cy))
            radius = min(OBSTACLE_MAX_R_M,
                         max(self.res, math.hypot(r[0] - cx, r[1] - cy)))
            out.append((round(float(cx), 3), round(float(cy), 3),
                        round(float(radius), 3)))
        return out

    # -- sécurité : inconnu n'est pas libre ------------------------------------
    def unknown_near(self, waypoints_xy, clearance_m):
        """Waypoints dont l'entourage (dégagement) est inconnu.

        Un waypoint n'est sûr que si TOUTES les cellules à `clearance_m`
        (0,77 m = 0,35 corps + 0,42 marge) sont connues. Aucune tolérance :
        l'inconnu n'est jamais décrété libre.
        """
        known = self.classify() > CODE_UNKNOWN
        freeish = ndimage.binary_dilation(
            known, structure=np.ones((3, 3), bool),
            iterations=int(math.ceil(clearance_m / self.res)))
        bad = []
        for x, y in waypoints_xy:
            r, c = self.cell_of(x, y)
            if not (0 <= r < self.n and 0 <= c < self.n) or not freeish[r, c]:
                bad.append([round(float(x), 3), round(float(y), 3)])
        return bad

    def unknown_fraction(self, polygon_xy):
        """Fraction de cellules inconnues dans un polygone (honnêteté UI)."""
        codes = self.classify()
        xs = np.asarray([p[0] for p in polygon_xy], dtype=np.float64)
        ys = np.asarray([p[1] for p in polygon_xy], dtype=np.float64)
        r0, c0 = self.cell_of(xs.min(), ys.min())
        r1, c1 = self.cell_of(xs.max(), ys.max())
        r0, c0 = max(r0, 0), max(c0, 0)
        r1, c1 = min(r1, self.n - 1), min(c1, self.n - 1)
        if r1 < r0 or c1 < c0:
            return 0.0
        rs, cs = np.meshgrid(np.arange(r0, r1 + 1), np.arange(c0, c1 + 1),
                             indexing="ij")
        cx = self.origin[0] + (cs + 0.5) * self.res
        cy = self.origin[1] + (rs + 0.5) * self.res
        inside = np.zeros(cx.shape, dtype=bool)
        for i in range(len(polygon_xy)):
            x1, y1 = polygon_xy[i]
            x2, y2 = polygon_xy[(i + 1) % len(polygon_xy)]
            if y1 == y2:
                continue
            crosses = ((y1 <= cy) != (y2 <= cy))
            x_int = x1 + (cy - y1) * (x2 - x1) / (y2 - y1)
            inside ^= crosses & (cx < x_int)
        total = int(inside.sum())
        if total == 0:
            return 0.0
        codes_crop = codes[r0:r1 + 1, c0:c1 + 1]
        unknown = int((codes_crop[inside] == CODE_UNKNOWN).sum())
        return round(unknown / total, 4)

    # -- BEV colorée (visualisation, jamais un preuve de faisabilité) ----------
    def bev_image(self, max_side=200):
        """(image HxWx3 uint8, stride) — couleur moyenne par cellule.

        Inconnu = gris neutre ; libre = quasi blanc ; occupé = couleur
        observée (ou orange si pas de RGB). UNIQUEMENT décoratif/diagnostique.
        """
        codes = self.classify()
        stride = max(1, self.n // max_side)
        n2 = self.n // stride
        img = np.zeros((n2, n2, 3), dtype=np.uint8)
        for key, color in ((CODE_UNKNOWN, UNKNOWN_COLOR),
                           (CODE_FREE, FREE_COLOR)):
            img[(codes[::stride, ::stride] == key)] = color
        occ = codes[::stride, ::stride] == CODE_OCCUPIED
        cnt = self.rgb_n[::stride, ::stride]
        has_rgb = occ & (cnt > 0)
        mean = (self.rgb_sum[::stride, ::stride][has_rgb] /
                cnt[has_rgb, None])
        img[has_rgb] = np.clip(mean, 0, 255).astype(np.uint8)
        img[occ & ~has_rgb] = (230, 126, 34)
        return img, stride

    # -- snapshot JSON ---------------------------------------------------------
    def snapshot(self, stamp_now_s, max_side=200):
        codes = self.classify()
        codes_small = codes[:: max(1, self.n // max_side),
                            :: max(1, self.n // max_side)]
        bev, bev_stride = self.bev_image(max_side)
        seen = ~np.isnan(self.last_seen)
        age = (stamp_now_s - self.last_seen[seen]) if seen.any() \
            else np.array([np.inf])
        observed_bounds = None
        if seen.any():
            rs, cs = np.nonzero(seen)
            observed_bounds = [
                round(self.origin[0] + int(cs.min()) * self.res, 3),
                round(self.origin[1] + int(rs.min()) * self.res, 3),
                round(self.origin[0] + (int(cs.max()) + 1) * self.res, 3),
                round(self.origin[1] + (int(rs.max()) + 1) * self.res, 3),
            ]
        return {
            "frame_id": "map",
            "res_m": self.res,
            "extent_m": round(self.n * self.res, 3),
            "origin_xy": [round(v, 3) for v in self.origin],
            "origin_mode": self.origin_mode,
            "origin_anchor_xy": (
                None if self.origin_anchor_xy is None else
                [round(v, 4) for v in self.origin_anchor_xy]),
            "z_floor_m": self.z_floor_m,
            "z_obstacle_max_m": self.z_obstacle_max_m,
            "generation": self.generation,
            "revision": self.revision,
            "observed_bounds_xy": observed_bounds,
            "n": int(codes_small.shape[0]),
            "codes_b64": base64.b64encode(codes_small.tobytes()).decode(),
            "bev_b64": base64.b64encode(bev.tobytes()).decode(),
            "bev_stride": bev_stride,
            "cells_free": int((codes == CODE_FREE).sum()),
            "cells_occupied": int((codes == CODE_OCCUPIED).sum()),
            "cells_known": int((codes > 0).sum()),
            "cells_total": int(codes.size),
            "age_newest_s": (round(float(age.min()), 2)
                             if np.isfinite(age.min()) else None),
            "obstacles": self.obstacles(),
        }


# ---------------------------------------------------------------------------
# Sources de capteurs (mission §3, §9) et moteur


class SensorSource:
    """Interface commune des sources de perception (RGB-D, LiDAR, ...).

    Une source produit des points Nx3 dans map + optionnellement des
    couleurs, et déclare sa disponibilité. Ajouter le LiDAR = écrire un
    adaptateur qui transforme sensor_msgs/LaserScan (ou PointCloud2) en
    points map via TF — AUCUNE réécriture de la cartographie.
    """

    name = "abstract"

    def available(self):
        raise NotImplementedError

    def ingest(self, grid, stamp_s):
        raise NotImplementedError


class LaserScanSource(SensorSource):
    """Adaptateur LiDAR PRÊT MAIS NON ACTIVÉ (aucun capteur en simulation).

    TODO(cam): brancher sur sensor_msgs/LaserScan (ou PointCloud2) avec
    tf2 : transform->map puis grid.integrate(points, sensor_xy, stamp).
    Testé uniquement avec des données synthétiques (test_perception.py).
    """

    name = "lidar"

    def __init__(self):
        self.last_points = None

    def available(self):
        return False  # honnête : pas de LiDAR disponible aujourd'hui

    def feed_points_map(self, points_map):
        """Point d'entrée du futur adaptateur ROS (données déjà en map)."""
        self.last_points = reproject_lidar_points(points_map)

    def ingest(self, grid, stamp_s):
        if self.last_points is None:
            return {"occupied": 0, "free": 0}
        return grid.integrate(self.last_points, (float("nan"),) * 2, stamp_s)


class RGBDSource(SensorSource):
    """Source RGB-D d435i : profondeur + intrinsèques + TF map->caméra.

    L'ingestion (reprojection + filtrage + intégration) est effectuée par
    l'appelant via reproject_depth + grid.integrate ; cette classe porte
    l'état de disponibilité (frames récentes ?).
    """

    name = "rgbd"

    def __init__(self, fresh_timeout_s=3.0):
        self.last_stamp_s = None
        self.fresh_timeout_s = float(fresh_timeout_s)

    def mark_frame(self, stamp_s):
        self.last_stamp_s = float(stamp_s)

    def available(self):
        return self.last_stamp_s is not None

    def fresh(self, now_s):
        return (self.last_stamp_s is not None
                and now_s - self.last_stamp_s <= self.fresh_timeout_s)


class PerceptionEngine:
    """Orchestration : sélection de source + mise à jour de la grille.

    Sélection (mission §3.2) : LiDAR disponible et valide -> lui ; sinon
    RGB-D ; sinon cartographie indisponible (affiché tel quel). Pas de
    fusion automatique de sources.
    """

    def __init__(self, grid=None, depth_min_m=DEPTH_MIN_M,
                 depth_max_m=DEPTH_MAX_M):
        self.grid = grid or OccupancyGrid()
        self.depth_min_m = float(depth_min_m)
        self.depth_max_m = float(depth_max_m)
        if not math.isfinite(self.depth_min_m) \
                or not math.isfinite(self.depth_max_m) \
                or self.depth_min_m <= 0.0 \
                or self.depth_max_m <= self.depth_min_m:
            raise ValueError("invalid RGB-D depth filter bounds")
        self.rgbd = RGBDSource()
        self.lidar = LaserScanSource()
        self.last_ingest_pose = None      # (x, y, yaw)
        self.last_ingest_time = None
        self.frames_seen = 0
        self.frames_ingested = 0
        self.frames_rejected_move = 0
        self.last_error = None
        self.last_diagnostics = None

    def reset(self):
        """Nouvelle scène -> carte remise à zéro (jamais de résidu).

        V4.7 (mission lot 3) : handle_scene_select ne réinitialisait pas la
        grille — les obstacles de la scène précédente restaient dans la
        carte opérationnelle (blob fantôme mesuré sur F4 après un démarrage
        sur f10_mixte). L'inconnu redevient inconnu : aucune cellule de
        l'ancienne scène ne peut être déclarée libre ou occupée.
        """
        generation = self.grid.generation + 1
        self.grid = OccupancyGrid(
            extent_m=self.grid.res * self.grid.n,
            res_m=self.grid.res,
            origin_xy=self.grid.configured_origin,
            z_floor_m=self.grid.z_floor_m,
            z_obstacle_max_m=self.grid.z_obstacle_max_m,
            origin_mode=self.grid.origin_mode)
        self.grid.generation = generation
        self.last_ingest_pose = None
        self.last_ingest_time = None
        self.frames_seen = 0
        self.frames_ingested = 0
        self.frames_rejected_move = 0
        self.last_error = None
        self.last_diagnostics = None

    # -- disponibilité -------------------------------------------------------
    def source_name(self, now_s):
        if self.lidar.available():
            return "lidar"
        if self.rgbd.available():
            return "rgbd"
        return "indisponible"

    def ready(self, now_s):
        """Carte exploitable = au moins une ingestion effectuée."""
        return self.frames_ingested > 0

    # -- ingestion RGB-D (throttlée par le mouvement) --------------------------
    def ingest_rgbd(self, depth, intrinsics, map_to_camera, robot_pose,
                    stamp_s, color=None, force=False, frame_metadata=None):
        """depth HxW float32 (m) ; robot_pose (x, y, yaw) dans map.

        Ingestion seulement si le robot a bougé (économie CPU : la carte
        n'apprend rien d'un point de vue immobile) ou toutes les
        INGEST_MAX_AGE_S. Retourne un dict de statut.
        """
        self.frames_seen += 1
        self.rgbd.mark_frame(stamp_s)
        now_s = float(stamp_s)
        pose = (float(robot_pose[0]), float(robot_pose[1]),
                float(robot_pose[2]))
        if not force and self.last_ingest_pose is not None:
            moved = math.hypot(pose[0] - self.last_ingest_pose[0],
                               pose[1] - self.last_ingest_pose[1])
            dyaw = abs((pose[2] - self.last_ingest_pose[2] + math.pi)
                       % (2 * math.pi) - math.pi)
            age = (self.last_ingest_time is not None
                   and now_s - self.last_ingest_time < INGEST_MAX_AGE_S)
            if moved < INGEST_MOVE_M and dyaw < INGEST_YAW_RAD and age:
                self.frames_rejected_move += 1
                return {"ingested": False, "reason": "immobile"}
        try:
            self.grid.anchor_on_camera(
                map_to_camera[0, 3], map_to_camera[1, 3])
            diagnostics = dict(frame_metadata or {})
            pts, colors = reproject_depth(depth, intrinsics, map_to_camera,
                                          stride=4, z_min=self.depth_min_m,
                                          z_max=self.depth_max_m, color=color,
                                          diagnostics=diagnostics)
            # capteur = position caméra en map (translation de la TF)
            sensor_xy = (float(map_to_camera[0, 3]),
                         float(map_to_camera[1, 3]))
            stats = self.grid.integrate(pts, sensor_xy, stamp_s, colors)
            map_min, map_max = _xyz_bounds(pts)
            diagnostics.update(stats)
            diagnostics["grid_origin_xy"] = [
                round(v, 4) for v in self.grid.origin]
            diagnostics["grid_xy_bounds"] = [
                round(self.grid.origin[0], 4),
                round(self.grid.origin[1], 4),
                round(self.grid.origin[0] + self.grid.n * self.grid.res, 4),
                round(self.grid.origin[1] + self.grid.n * self.grid.res, 4),
            ]
            diagnostics["points_map_xyz_min"] = map_min
            diagnostics["points_map_xyz_max"] = map_max
            diagnostics["camera_tf_xyz_map"] = [
                round(float(map_to_camera[i, 3]), 6) for i in range(3)]
            diagnostics["origin_anchor_xy"] = (
                None if self.grid.origin_anchor_xy is None else
                [round(v, 6) for v in self.grid.origin_anchor_xy])
            self.last_diagnostics = diagnostics
            self.last_ingest_pose = pose
            self.last_ingest_time = now_s
            self.frames_ingested += 1
            self.last_error = None
            return {"ingested": True, "points": int(len(pts)), **stats}
        except Exception as error:  # jamais casser le flux UI
            self.last_error = repr(error)
            self.last_diagnostics = {
                **dict(frame_metadata or {}),
                "processing": "error",
                "error": self.last_error,
            }
            return {"ingested": False, "reason": self.last_error}

    # -- API planificateur / UI ------------------------------------------------
    def obstacles(self, now_s):
        """Obstacles capteurs [(x, y, r)] — contrat identique à la GT."""
        return self.grid.obstacles()

    def safety_report(self, waypoints_xy, clearance_m):
        """Inconnu près des waypoints -> liste fautive (vide = sûr)."""
        if self.frames_ingested == 0:
            return {"ok": False, "unknown_waypoints": None,
                    "reason": "aucune observation capteur"}
        bad = self.grid.unknown_near(waypoints_xy, clearance_m)
        return {"ok": not bad, "unknown_waypoints": bad}

    def status(self, now_s):
        snap = self.grid.snapshot(now_s) if self.frames_ingested else None
        diagnostics = (
            None if self.last_diagnostics is None
            else dict(self.last_diagnostics)
        )
        if diagnostics is not None and snap is not None:
            diagnostics["cells_after_frame"] = {
                "free": snap["cells_free"],
                "occupied": snap["cells_occupied"],
                "known": snap["cells_known"],
                "unknown": snap["cells_total"] - snap["cells_known"],
                "total": snap["cells_total"],
            }
        return {
            "source": self.source_name(now_s),
            "fresh": self.rgbd.fresh(now_s),
            "frames_seen": self.frames_seen,
            "frames_ingested": self.frames_ingested,
            "frames_rejected_move": self.frames_rejected_move,
            "last_error": self.last_error,
            "diagnostics": diagnostics,
            "map": snap,
        }
