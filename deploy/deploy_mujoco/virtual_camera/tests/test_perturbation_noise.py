"""Contraintes e (perturbation d'arrivée) et g (bruit de profondeur)."""

import sys

import numpy as np
import pytest

sys.path.insert(0, ".")
from virtual_camera.noise import DepthNoiseModel  # noqa: E402
from virtual_camera.perturbation import (  # noqa: E402
    DEFAULT_TOLERANCES, PosePerturber, load_tolerances,
)


# --------------------------------------------------------------------------- e
def test_perturbation_reproductible_graine_fixee():
    p1 = PosePerturber(seed=42).perturb(1.0, 2.0, 0.5, z=0.79)
    p2 = PosePerturber(seed=42).perturb(1.0, 2.0, 0.5, z=0.79)
    assert p1 == p2


def test_perturbation_differente_si_graine_differe():
    p1 = PosePerturber(seed=0).perturb(1.0, 2.0, 0.5)
    p2 = PosePerturber(seed=1).perturb(1.0, 2.0, 0.5)
    assert p1 != p2


def test_perturbation_bornee_par_tolerances():
    tol = load_tolerances()
    p = PosePerturber(seed=7)
    for _ in range(200):
        q = p.perturb(0.0, 0.0, 0.0, z=0.79)
        assert abs(q["x"]) <= tol["x_m"] + 1e-9
        assert abs(q["y"]) <= tol["y_m"] + 1e-9
        assert abs(q["yaw"]) <= tol["yaw_rad"] + 1e-9
        assert abs(q["roll"]) <= tol["roll_rad"] + 1e-9
        assert abs(q["pitch"]) <= tol["pitch_rad"] + 1e-9
        assert abs(q["z"] - 0.79) <= tol["z_m"] + 1e-9


def test_tolerances_valeurs_mesurees_c2():
    """Tolérances remplacées par les mesures C.2 (voir perturbation_tolerances.yaml)."""
    tol = load_tolerances()
    assert tol["x_m"] == pytest.approx(0.12) and tol["y_m"] == pytest.approx(0.12)
    assert tol["yaw_rad"] == pytest.approx(0.20)
    assert tol["roll_rad"] == pytest.approx(0.08) and tol["pitch_rad"] == pytest.approx(0.08)
    assert tol["z_m"] == pytest.approx(0.03)


# --------------------------------------------------------------------------- g
def _depth_plane(z_m: float, shape=(48, 64)) -> np.ndarray:
    return np.full(shape, int(z_m * 1000), dtype=np.uint16)


def test_bruit_reproductible():
    d = _depth_plane(2.0)
    n1 = DepthNoiseModel(seed=1).apply(d)
    n2 = DepthNoiseModel(seed=1).apply(d)
    assert np.array_equal(n1, n2)


def test_bruit_nul_si_k_nul():
    d = _depth_plane(2.0)
    n = DepthNoiseModel(seed=0, k_noise_per_m=0.0).apply(d)
    assert np.array_equal(n, d)


def test_bruit_croissant_en_z2():
    """sigma = k z^2 : dispersion à 4 m ~ 16x celle à 1 m (même k)."""
    out = {}
    for z in (1.0, 4.0):
        model = DepthNoiseModel(seed=0, k_noise_per_m=0.005)
        base = np.full(20000, int(z * 1000), dtype=np.uint16)
        noisy = model.apply(base.reshape(1, -1)).astype(np.float64) / 1000.0
        out[z] = float(np.std(noisy))
    ratio = out[4.0] / max(out[1.0], 1e-9)
    assert 8.0 < ratio < 40.0, f"ratio sigma(4m)/sigma(1m) = {ratio:.1f} (attendu ~16)"


def test_pixels_invalides_hors_fenetre():
    # 0.2 m < min_depth 0.3 -> invalide ; 12 m > max_depth 10 -> invalide
    d = np.array([[200, 500, 12000]], dtype=np.uint16)
    n = DepthNoiseModel(seed=0).apply(d)
    assert n[0, 0] == 0
    assert n[0, 1] > 0
    assert n[0, 2] == 0


def test_dropout_parametrable():
    d = np.full((480, 640), 1000, dtype=np.uint16)
    n = DepthNoiseModel(seed=0, dropout_rate=0.5).apply(d)
    zero_frac = float((n == 0).mean())
    assert 0.35 < zero_frac < 0.65


def test_surfaces_sombres_invalidables():
    d = np.full((4, 4), 1000, dtype=np.uint16)
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    rgb[0, 0] = 255
    n = DepthNoiseModel(seed=0, dark_luma_threshold=60).apply(d, rgb=rgb)
    assert n[0, 0] > 0          # pixel clair conservé
    assert (n[1:] == 0).all()   # pixels sombres invalidés


def test_bruit_desactivable_par_defaut():
    d = _depth_plane(2.0)
    n = DepthNoiseModel(seed=0).apply(d)   # bruit actif par défaut k=0.005
    # sans bruit la valeur serait exactement 2000 : avec bruit ça varie
    assert not np.array_equal(n, d)
