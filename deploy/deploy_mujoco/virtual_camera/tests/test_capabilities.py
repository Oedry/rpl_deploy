"""Contrainte b — capacités effectives (contrôleur x plafonds serveur)."""

import sys

import pytest

sys.path.insert(0, ".")
from virtual_camera.capabilities import (  # noqa: E402
    compute_effective, load_capabilities, validate_cmd,
)


@pytest.fixture(scope="module")
def caps():
    return load_capabilities()


def test_effective_is_min_of_controller_and_server(caps):
    # fastsac : vx [0, 0.5], plafond serveur 0.3 -> effectif [0, 0.3]
    assert caps["effective_max"][0] == pytest.approx(0.3)
    assert caps["effective_min"][0] == pytest.approx(0.0)
    assert caps["effective_max"][1] == pytest.approx(0.2)   # min(0.4, 0.2)
    assert caps["effective_max"][2] == pytest.approx(0.5)   # min(0.8, 0.5)


def test_positif_cmd_dans_capacites(caps):
    ok, reason = validate_cmd([0.2, 0.1, 0.3], caps)
    assert ok, reason


def test_negatif_vitesse_superieure_plafond_agent(caps):
    ok, reason = validate_cmd([0.4, 0.0, 0.0], caps)   # > plafond serveur 0.3
    assert not ok
    assert "hors capacités effectives" in reason


def test_negatif_recul_refuse_fastsac(caps):
    ok, reason = validate_cmd([-0.1, 0.0, 0.0], caps)  # pas de recul (contrat)
    assert not ok
    assert "vx=-0.100" in reason


def test_negatif_strafe_et_yaw_hors_plafond(caps):
    ok1, _ = validate_cmd([0.0, 0.3, 0.0], caps)       # > 0.2
    ok2, _ = validate_cmd([0.0, 0.0, 0.6], caps)       # > 0.5
    assert not ok1 and not ok2


def test_yaml_engage_est_a_jour():
    """Le YAML engagé doit correspondre aux sources (test de non-péremption)."""
    caps = load_capabilities()  # lève ValueError si périmé
    live = compute_effective(caps["controller"])
    for key in ("effective_min", "effective_max"):
        assert [round(v, 6) for v in caps[key]] == [round(v, 6) for v in live[key]]
