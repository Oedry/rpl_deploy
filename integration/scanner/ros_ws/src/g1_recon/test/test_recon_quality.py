"""Tests V5.3 LOT E : statut de qualité explicite (recon_quality)."""

import numpy as np
import open3d as o3d
import pytest

from g1_recon.recon_quality import (
    COMPLETE_ENOUGH,
    CONTEXT_ONLY,
    INSUFFICIENT_VIEWS,
    PARTIAL,
    azimuthal_coverage,
    detail_quality,
    object_frame_count,
)


def _intrinsic():
    return o3d.camera.PinholeCameraIntrinsic(64, 48, 32.0, 32.0, 32.0, 24.0)


def _pose_looking_at(x, y, z=1.2):
    """Caméra en (x, y, z) regardant le point (0, 0, 0.4)."""
    pos = np.array([x, y, z])
    target = np.array([0.0, 0.0, 0.4])
    forward = target - pos
    forward /= np.linalg.norm(forward)
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    up2 = np.cross(right, forward)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2] = right, up2, forward
    M[:3, 3] = pos
    return M


def _entry_plane(pose, floor_z=0.0):
    """Depth synthétique physiquement cohérente : intersection des
    rayons pixels avec le plan de sol z=floor_z (z-depth optique)."""
    fx = fy = 32.0
    cx, cy = 32.0, 24.0
    R = pose[:3, :3]
    pz = pose[2, 3]
    yy, xx = np.mgrid[0:48, 0:64]
    dirs = np.stack([(xx - cx) / fx, (yy - cy) / fy,
                     np.ones_like(xx, dtype=np.float64)], axis=-1)
    dirs_map = dirs @ R.T
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(dirs_map[..., 2] < -1e-9,
                     (floor_z - pz) / dirs_map[..., 2], 0.0)
    depth = t.astype(np.float32)
    depth[~np.isfinite(depth)] = 0.0
    return (None, depth, pose)


POI = (0.0, 0.0)


class TestAzimuthalCoverage:
    def test_full_orbit_is_complete(self):
        angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        positions = np.stack([1.0 * np.cos(angles), 1.0 * np.sin(angles)],
                             axis=1)
        cov = azimuthal_coverage(positions, POI)
        assert cov["ratio"] == 1.0
        assert cov["covered_sectors"] == 12
        assert cov["max_gap_deg"] <= 30.0 + 1e-9

    def test_half_orbit_is_partial(self):
        angles = np.linspace(0, np.pi, 12, endpoint=False)
        positions = np.stack([1.0 * np.cos(angles), 1.0 * np.sin(angles)],
                             axis=1)
        cov = azimuthal_coverage(positions, POI)
        assert cov["ratio"] == pytest.approx(0.5)
        assert cov["max_gap_deg"] > 90.0

    def test_empty_positions(self):
        cov = azimuthal_coverage(np.zeros((0, 2)), POI)
        assert cov["ratio"] == 0.0
        assert cov["max_gap_deg"] == 360.0


class TestObjectFrames:
    def test_frames_observing_target_are_counted(self):
        entries = [_entry_plane(_pose_looking_at(1.0, 0.0)),
                   _entry_plane(_pose_looking_at(0.0, 1.0))]
        assert object_frame_count(entries, _intrinsic(), POI) == 2

    def test_frames_without_target_are_not_counted(self):
        # caméra au-dessus d'un sol vide loin du POI : le sol observé
        # n'intersecte pas le cylindre cible
        entries = [_entry_plane(_pose_looking_at(6.0, 6.0))]
        assert object_frame_count(entries, _intrinsic(), POI) == 0

    def test_invalid_poi_returns_zero_frames(self):
        entries = [_entry_plane(_pose_looking_at(1.0, 0.0))]
        assert object_frame_count(entries, _intrinsic(),
                                  (50.0, 50.0)) == 0


class TestDetailQuality:
    def test_full_orbit_is_complete_enough(self):
        angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        entries = [_entry_plane(_pose_looking_at(np.cos(a), np.sin(a)))
                   for a in angles]
        report = detail_quality(entries, _intrinsic(), POI)
        assert report["status"] == COMPLETE_ENOUGH
        assert report["object_frames"] == 24
        assert report["reasons"] == []

    def test_half_orbit_is_partial(self):
        angles = np.linspace(0, np.pi, 12, endpoint=False)
        entries = [_entry_plane(_pose_looking_at(np.cos(a), np.sin(a)))
                   for a in angles]
        report = detail_quality(entries, _intrinsic(), POI)
        assert report["status"] == PARTIAL
        assert report["reasons"]
        assert "azimuthal" in report["reasons"][0]

    def test_too_few_object_frames(self):
        entries = [_entry_plane(_pose_looking_at(1.0, 0.0))]
        report = detail_quality(entries, _intrinsic(), POI)
        assert report["status"] == INSUFFICIENT_VIEWS
        assert "keyframes" in report["reasons"][0]

    def test_multiview_reprojection_reported(self):
        entries = [_entry_plane(_pose_looking_at(1.0, 0.0)),
                   _entry_plane(_pose_looking_at(0.9, 0.1))]
        report = detail_quality(entries, _intrinsic(), POI)
        assert report["multiview_reprojection"] is not None
        # scène synthétique physiquement cohérente (plan de sol exact) :
        # l'erreur résiduelle est la quantification pixel (z/fx ~ 37 mm
        # de gradient par pixel à fx=32), pas une incohérence géométrique
        assert report["multiview_reprojection"]["median_mm"] < 20.0
