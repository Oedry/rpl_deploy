"""Contrainte c — carte d'occupation LiDAR + atteignabilité fastsac."""

import sys

import numpy as np
import pytest

sys.path.insert(0, ".")
from virtual_camera.occupancy import OccupancyGrid  # noqa: E402
from virtual_camera.reachability import validate_reachability  # noqa: E402


def wall_points(x: float, y_from: float, y_to: float, z: float = 0.5,
                step: float = 0.02) -> np.ndarray:
    """Points de mur (repère capteur ≈ monde, capteur à l'origine) le long de y."""
    ys = np.arange(y_from, y_to, step)
    pts = np.zeros((len(ys), 3))
    pts[:, 0] = x
    pts[:, 1] = ys
    pts[:, 2] = z
    return pts


@pytest.fixture()
def grid_wall():
    return OccupancyGrid().build_from_points(
        wall_points(2.0, -2.0, 2.0), np.zeros(3), np.eye(3)
    )


def test_occupation_bloque_la_trajectoire(grid_wall):
    ok, reason, _ = validate_reachability((0, 0, 0), (3.0, 0.0, 0.0), grid_wall)
    assert not ok
    assert "trajectoire bloquée" in reason


def test_occupation_pose_libre_avant_le_mur(grid_wall):
    ok, reason, info = validate_reachability((0, 0, 0), (1.5, 0.0, 0.0), grid_wall)
    assert ok, reason
    assert info["distance_m"] == pytest.approx(1.5)


def test_negatif_arrivee_sur_obstacle(grid_wall):
    ok, reason, _ = validate_reachability((0, 0, 0), (2.0, 0.3, 0.0), grid_wall)
    assert not ok
    assert "arrivée" in reason


def test_negatif_depart_sur_obstacle(grid_wall):
    ok, reason, _ = validate_reachability((2.0, 0.0, 0.0), (0.0, 0.0, 0.0), grid_wall)
    assert not ok
    assert "départ" in reason


def test_pivot_puis_avancer_contournement():
    """Contournement en L impossible en un segment : pivot + droit bloqué par le
    mur, mais une pose latérale atteignable en pivotant puis avançant droit."""
    ok, reason, info = validate_reachability((0, 0, 0), (0.0, 1.5, 0.0), grid_wall_corner())
    assert ok, reason
    assert info["path"] == "pivot_then_forward"


def grid_wall_corner():
    g = OccupancyGrid().build_from_points(
        np.vstack([wall_points(2.0, 0.0, 2.0), wall_points(-2.0, -2.0, 0.0)]),
        np.zeros(3), np.eye(3),
    )
    return g


def test_temps_de_trajet_utilise_les_vitesses_effectives(grid_wall):
    caps = {
        "effective_min": [0.0, -0.2, -0.5],
        "effective_max": [0.3, 0.2, 0.5],
        "controller_min": [0.0, -0.4, -0.8],
        "controller_max": [0.5, 0.4, 0.8],
        "server_agent_max": [0.3, 0.2, 0.5],
    }
    ok, reason, info = validate_reachability((0, 0, 0), (1.5, 0.0, 0.9), grid_wall, caps=caps)
    assert ok, reason
    assert info["drive_time_s"] == pytest.approx(1.5 / 0.3)      # vx effectif
    assert info["pivot_time_s"] == pytest.approx(0.9 / 0.5)      # wz effectif
