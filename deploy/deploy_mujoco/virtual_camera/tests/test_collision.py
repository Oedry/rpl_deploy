"""Contrainte d — collision robot entier vs scène (mj_geomDistance + contacts)."""

import os
import sys

import pytest

sys.path.insert(0, ".")
from conftest import DEPLOY_DIR  # noqa: E402
from virtual_camera.collision import SceneCollisionChecker  # noqa: E402
from virtual_camera.virtual_robot import VirtualRobot  # noqa: E402

SCENES = {
    "mur": os.path.join(DEPLOY_DIR, "scene", "scenario_carton_mur.xml"),
    "coin": os.path.join(DEPLOY_DIR, "scene", "scenario_carton_coin.xml"),
    "degage": os.path.join(DEPLOY_DIR, "scene", "scenario_carton_degage.xml"),
}


def _robot_at(scene: str, x: float, y: float, yaw: float = 0.0) -> VirtualRobot:
    r = VirtualRobot(SCENES[scene], controller="fastsac")
    r.place(x, y, yaw, z=0.82)
    r.settle_to_ground()
    return r


def test_positif_robot_spawn_sans_collision():
    r = _robot_at("degage", 0.0, 0.0)
    ok, reason = SceneCollisionChecker(r.m).check(r.d)
    assert ok, reason


def test_negatif_robot_dans_le_carton():
    """Robot placé SUR/à l'intérieur du carton (0.3 m avant l'objet) -> refus."""
    r = _robot_at("degage", 1.75, 0.0)   # carton à x=2.0, demi-taille 0.225
    ok, reason = SceneCollisionChecker(r.m).check(r.d)
    assert not ok
    assert ("contact" in reason) or ("trop près" in reason)


def test_negatif_robot_dans_le_mur():
    r = _robot_at("mur", 1.95, 0.0)      # mur à x=2.0 (demi-épaisseur 0.05)
    ok, reason = SceneCollisionChecker(r.m).check(r.d)
    assert not ok


def test_positif_proche_mais_hors_marge():
    """À 0.35 m du carton : pas de contact ni de violation de marge (0.02 m)."""
    r = _robot_at("degage", 1.45, 0.0)
    ok, reason = SceneCollisionChecker(r.m).check(r.d)
    assert ok, reason


def test_negatif_marge_renforcee():
    """Marge augmentée (0.5 m) : 0.35 m du carton devient un refus."""
    r = _robot_at("degage", 1.45, 0.0)
    ok, reason = SceneCollisionChecker(r.m, margin_m=0.5).check(r.d)
    assert not ok
    assert "trop près" in reason


def test_geoms_visuels_exclus():
    """Les geoms visuels (contype=0, conaffinity=0) ne déclenchent pas de refus."""
    from virtual_camera.collision import _scene_collision_geom_ids, _robot_geom_ids

    r = _robot_at("degage", 0.0, 0.0)
    scene_ids = _scene_collision_geom_ids(r.m, _robot_geom_ids(r.m))
    visuel = [
        int(g) for g in scene_ids
        if int(r.m.geom_contype[g]) == 0 and int(r.m.geom_conaffinity[g]) == 0
    ]
    assert visuel == [], "les geoms visuels de la scène ne doivent pas être candidats"
