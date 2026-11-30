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


def reproject_depth(depth, intrinsics, map_to_camera, stride=4,
                    z_min=0.15, z_max=8.0, color=None):
    """Pixels de profondeur valides -> points Nx3 dans map (+ couleurs).

    `depth` HxW float32 (mètres, 32FC1) ; `intrinsics` (fx, fy, cx, cy) ;
    `map_to_camera` 4x4 (caméra optique -> map), même convention que la
    reconstruction TSDF (operator_selection.pixel_to_map). Sous-échantillonne
    d'un pas `stride` (économie : 640x480 -> 160x120 points max). Le sol de
    la scène n'est PAS exclu ici : les bandes de hauteur le traitent.
    """
    depth = np.asarray(depth, dtype=np.float64)
    h, w = depth.shape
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
    colors = None
    if color is not None:
        rgb = np.asarray(color, dtype=np.uint8)
        colors = rgb[np.ix_(vs, us)][valid]
    return pts_map, colors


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
                 origin_xy=GRID_ORIGIN_XY):
        self.res = float(res_m)
        self.origin = (float(origin_xy[0]), float(origin_xy[1]))
        self.n = int(round(extent_m / self.res))
        self.hit = np.zeros((self.n, self.n), dtype=np.uint16)
        self.miss = np.zeros((self.n, self.n), dtype=np.uint16)
        self.last_seen = np.full((self.n, self.n), np.nan, dtype=np.float32)
        self.rgb_sum = np.zeros((self.n, self.n, 3), dtype=np.float32)
        self.rgb_n = np.zeros((self.n, self.n), dtype=np.uint16)

    # -- coordonnées --------------------------------------------------------
    def cell_of(self, x, y):
        c = int((x - self.origin[0]) / self.res)
        r = int((y - self.origin[1]) / self.res)
        return r, c

    def inside(self, x, y):
        r, c = self.cell_of(x, y)
        return 0 <= r < self.n and 0 <= c < self.n

    def cell_center(self, r, c):
        return (self.origin[0] + (c + 0.5) * self.res,
                self.origin[1] + (r + 0.5) * self.res)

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
            return {"occupied": 0, "free": 0}
        pts = pts[np.isfinite(pts).all(axis=1)]
        z = pts[:, 2]
        stamp_s = float(stamp_s)
        n_new = 0

        occ_mask = (z >= Z_FLOOR_M) & (z <= Z_HEAD_M)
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
        floor_mask = z < Z_FLOOR_M
        if floor_mask.any():
            fl = pts[floor_mask]
            rs = ((fl[:, 1] - self.origin[1]) / self.res).astype(np.int64)
            cs = ((fl[:, 0] - self.origin[0]) / self.res).astype(np.int64)
            ok = (rs >= 0) & (rs < self.n) & (cs >= 0) & (cs < self.n)
            np.add.at(self.miss, (rs[ok], cs[ok]), 1)
            np.fmax.at(self.last_seen, (rs[ok], cs[ok]), stamp_s)

        return {"occupied": n_new, "free": int(floor_mask.sum())}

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
        return {
            "res_m": self.res,
            "extent_m": round(self.n * self.res, 3),
            "origin_xy": [round(v, 3) for v in self.origin],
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

    def __init__(self, grid=None):
        self.grid = grid or OccupancyGrid()
        self.rgbd = RGBDSource()
        self.lidar = LaserScanSource()
        self.last_ingest_pose = None      # (x, y, yaw)
        self.last_ingest_time = None
        self.frames_seen = 0
        self.frames_ingested = 0
        self.frames_rejected_move = 0
        self.last_error = None

    def reset(self):
        """Nouvelle scène -> carte remise à zéro (jamais de résidu).

        V4.7 (mission lot 3) : handle_scene_select ne réinitialisait pas la
        grille — les obstacles de la scène précédente restaient dans la
        carte opérationnelle (blob fantôme mesuré sur F4 après un démarrage
        sur f10_mixte). L'inconnu redevient inconnu : aucune cellule de
        l'ancienne scène ne peut être déclarée libre ou occupée.
        """
        self.grid = OccupancyGrid(
            extent_m=self.grid.res * self.grid.n,
            res_m=self.grid.res,
            origin_xy=self.grid.origin)
        self.last_ingest_pose = None
        self.last_ingest_time = None
        self.frames_seen = 0
        self.frames_ingested = 0
        self.frames_rejected_move = 0
        self.last_error = None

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
                    stamp_s, color=None, force=False):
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
            pts, colors = reproject_depth(depth, intrinsics, map_to_camera,
                                          stride=4, color=color)
            # capteur = position caméra en map (translation de la TF)
            sensor_xy = (float(map_to_camera[0, 3]),
                         float(map_to_camera[1, 3]))
            stats = self.grid.integrate(pts, sensor_xy, stamp_s, colors)
            self.last_ingest_pose = pose
            self.last_ingest_time = now_s
            self.frames_ingested += 1
            return {"ingested": True, "points": int(len(pts)), **stats}
        except Exception as error:  # jamais casser le flux UI
            self.last_error = repr(error)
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
        return {
            "source": self.source_name(now_s),
            "fresh": self.rgbd.fresh(now_s),
            "frames_seen": self.frames_seen,
            "frames_ingested": self.frames_ingested,
            "frames_rejected_move": self.frames_rejected_move,
            "last_error": self.last_error,
            "map": snap,
        }
