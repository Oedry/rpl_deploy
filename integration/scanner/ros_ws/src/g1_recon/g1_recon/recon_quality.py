"""V5.3 LOT E : statut de qualité explicite de la reconstruction détail.

Une intégration TSDF terminée n'est pas la preuve d'une bonne
reconstruction. Ce module dérive un statut explicite à partir
d'indicateurs mesurables SANS vérité terrain (la GT reste un outil de
diagnostic hors ligne, jamais une entrée du pipeline) :

- object_frames : nombre de keyframes dont la profondeur observe
  réellement le cylindre cible autour du POI ;
- couverture azimutale des positions caméra autour du POI (secteurs de
  30°, trou angulaire maximal) ;
- cohérence égocentrique multi-vues (erreur de reprojection
  profondeur d'une frame dans la suivante), rapportée à titre
  diagnostique.

Statuts :
- COMPLETE_ENOUGH  : couverture azimutale >= 0,75, trou <= 90°,
                     object_frames >= OBJECT_FRAMES_MIN.
- PARTIAL          : frames objet présentes mais couverture incomplète.
- INSUFFICIENT_VIEWS : trop peu de frames observant la cible.
- CONTEXT_ONLY     : aucun POI détail valide — la qualité objet ne peut
                     pas être évaluée ; jamais présenté comme un scan
                     détail réussi.

Seuils calibrés sur les runs réels du 29/11 (voir docs/LIVE.md) :
le run live 184242 couvre 7/12 secteurs (0,58) -> PARTIAL, honnête ;
le run 170919 sans POI -> CONTEXT_ONLY.

Limite documentée : dans une scène simulée dominée par un plan de sol,
la depth d'une translation horizontale est mathématiquement invariante
(bit-identique en raycast) et le reprojection check ne détecte pas un
z-buffer figé (le buffer EGL retarde de peu). La protection contre le
depth figé est structurelle (mode raycast, pipeline_backend.py), pas
statistique.
"""

from __future__ import annotations

import math

import numpy as np

OBJECT_FRAMES_MIN = 8
COVERAGE_MIN = 0.75
MAX_GAP_DEG = 90.0
N_SECTORS = 12
OBJECT_RADIUS_M = 0.35
OBJECT_Z_MAX_M = 2.5
REPROJ_MAX_PAIRS = 32

COMPLETE_ENOUGH = "COMPLETE_ENOUGH"
PARTIAL = "PARTIAL"
INSUFFICIENT_VIEWS = "INSUFFICIENT_VIEWS"
CONTEXT_ONLY = "CONTEXT_ONLY"
INVALID_POI = "INVALID_POI"
RECONSTRUCTION_FAILED = "RECONSTRUCTION_FAILED"


def azimuthal_coverage(cam_positions_xy, poi_xy, n_sectors=N_SECTORS):
    """Couverture des secteurs d'azimut des positions caméra autour du POI.

    cam_positions_xy : tableau (N, 2) des positions caméra en carte.
    Retourne dict(ratio, covered_sectors, n_sectors, max_gap_deg).
    """
    positions = np.asarray(cam_positions_xy, dtype=np.float64)
    if positions.size == 0 or positions.ndim != 2 or positions.shape[1] < 2:
        return {"ratio": 0.0, "covered_sectors": 0, "n_sectors": n_sectors,
                "max_gap_deg": 360.0}
    dx = positions[:, 0] - float(poi_xy[0])
    dy = positions[:, 1] - float(poi_xy[1])
    azimuths = np.degrees(np.arctan2(dy, dx)) % 360.0
    sectors = ((azimuths / 360.0 * n_sectors).astype(int) % n_sectors)
    covered = sorted(set(int(s) for s in sectors))
    if not covered:
        return {"ratio": 0.0, "covered_sectors": 0, "n_sectors": n_sectors,
                "max_gap_deg": 360.0}
    # plus grand trou angulaire entre secteurs couverts (secteurs de
    # 360/n_sectors degrés, centre à (s + 0,5) * pas)
    step = 360.0 / n_sectors
    centers = sorted((s + 0.5) * step % 360.0 for s in covered)
    gaps = [(centers[(i + 1) % len(centers)] - centers[i]) % 360.0
            for i in range(len(centers))]
    max_gap = max(gaps) if len(centers) > 1 else step
    return {
        "ratio": len(covered) / n_sectors,
        "covered_sectors": len(covered),
        "n_sectors": n_sectors,
        "max_gap_deg": max_gap,
    }


def object_frame_count(entries, intrinsic, poi_xy,
                       radius_m=OBJECT_RADIUS_M, z_max_m=OBJECT_Z_MAX_M,
                       subsample=4):
    """Nombre de keyframes dont la depth observe le cylindre cible.

    entries : séquence (rgb, depth_array (H, W), map_to_camera 4x4).
    Un frame compte si au moins un pixel depth valide se projette dans
    le cylindre (poi_xy, radius_m, z <= z_max_m) en repère carte.
    """
    fx, fy = intrinsic.get_focal_length()
    cx, cy = intrinsic.get_principal_point()
    count = 0
    for _, depth_array, map_to_camera in entries:
        height, width = depth_array.shape
        u, v = np.meshgrid(np.arange(width, dtype=np.float32),
                           np.arange(height, dtype=np.float32))
        z = depth_array[::subsample, ::subsample]
        u = u[::subsample, ::subsample]
        v = v[::subsample, ::subsample]
        valid = (z > 0.05) & (z < z_max_m)
        if not valid.any():
            continue
        points_cam = np.stack(
            [(u - cx) * z / fx, (v - cy) * z / fy, z], axis=-1)[valid]
        points_map = points_cam @ map_to_camera[:3, :3].T + \
            map_to_camera[:3, 3]
        in_cylinder = (np.hypot(points_map[:, 0] - poi_xy[0],
                                points_map[:, 1] - poi_xy[1]) <= radius_m) \
            & (points_map[:, 2] <= z_max_m)
        if in_cylinder.any():
            count += 1
    return count


def pairwise_reproj_stats(entries, intrinsic, max_pairs=32,
                          z_min=0.05, z_max=2.0, subsample=4):
    """Cohérence égocentrique : profondeur de la frame i reprojetée dans
    la frame i+1. Rapportée en diagnostic — insensible au gel de
    z-buffer dans une scène planaire (voir docstring du module)."""
    fx, fy = intrinsic.get_focal_length()
    cx, cy = intrinsic.get_principal_point()
    height, width = entries[0][1].shape
    if min(height, width) < 128:
        subsample = 1  # images déjà petites (tests synthétiques)
    min_points = 50
    meds, p95s = [], []
    step = max(1, len(entries) // max_pairs)
    for i in range(0, len(entries) - 1, step):
        d0, M0 = entries[i][1], entries[i][2]
        d1, M1 = entries[i + 1][1], entries[i + 1][2]
        u, v = np.meshgrid(np.arange(width, dtype=np.float32),
                           np.arange(height, dtype=np.float32))
        z = d0[::subsample, ::subsample]
        u = u[::subsample, ::subsample]
        v = v[::subsample, ::subsample]
        valid = (z > z_min) & (z < z_max)
        if valid.sum() < min_points:
            continue
        points_cam = np.stack(
            [(u - cx) * z / fx, (v - cy) * z / fy, z], axis=-1)[valid]
        points_map = points_cam @ M0[:3, :3].T + M0[:3, 3]
        points_next = (points_map - M1[:3, 3]) @ M1[:3, :3]
        zc = points_next[:, 2]
        ok = zc > z_min
        uu = np.round(points_next[ok, 0] * fx / zc[ok] + cx).astype(int)
        vv = np.round(points_next[ok, 1] * fy / zc[ok] + cy).astype(int)
        inb = (uu >= 0) & (uu < width) & (vv >= 0) & (vv < height)
        if inb.sum() < min_points:
            continue
        uu, vv, zc = uu[inb], vv[inb], zc[ok][inb]
        z2 = d1[vv, uu]
        m = z2 > z_min
        if m.sum() < min_points:
            continue
        err = np.abs(z2[m] - zc[m])
        meds.append(float(np.median(err)))
        p95s.append(float(np.percentile(err, 95)))
    if not meds:
        return None
    return {
        "median_mm": round(1000.0 * float(np.median(meds)), 2),
        "p95_mm": round(1000.0 * float(np.percentile(p95s, 50)), 2),
        "pairs": len(meds),
    }


def detail_quality(entries, intrinsic, poi_xy):
    """Statut de qualité du volume détail à partir des keyframes."""
    coverage = azimuthal_coverage(
        np.asarray([entry[2][:3, 3][:2] for entry in entries]), poi_xy)
    object_frames = object_frame_count(entries, intrinsic, poi_xy)
    reproj = pairwise_reproj_stats(entries, intrinsic)
    reasons = []
    if object_frames < OBJECT_FRAMES_MIN:
        status = INSUFFICIENT_VIEWS
        reasons.append(
            f"only {object_frames} keyframes observe the target volume "
            f"(< {OBJECT_FRAMES_MIN})")
    elif coverage["ratio"] < COVERAGE_MIN or \
            coverage["max_gap_deg"] > MAX_GAP_DEG:
        status = PARTIAL
        reasons.append(
            f"azimuthal coverage {coverage['ratio']:.2f} "
            f"(< {COVERAGE_MIN}) or max gap "
            f"{coverage['max_gap_deg']:.0f} deg (> {MAX_GAP_DEG})")
    else:
        status = COMPLETE_ENOUGH
    return {
        "status": status,
        "reasons": reasons,
        "object_frames": object_frames,
        "object_frames_min": OBJECT_FRAMES_MIN,
        "azimuthal_coverage": coverage,
        "multiview_reprojection": reproj,
    }
