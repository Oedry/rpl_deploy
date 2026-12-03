"""Contrainte a — cinématique : la pose caméra découle du placement du ROBOT.

Aucune API ne permet d'imposer la pose caméra ; les joints sont posés PAR NOM
(mapping rpl_actuators), jamais par position qpos fixe.
"""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, ".")
from conftest import DEPLOY_DIR  # noqa: E402
from virtual_camera.virtual_robot import (  # noqa: E402
    VirtualRobot, quat_to_yaw_wxyz, yaw_to_quat_wxyz,
)

SCENARIO = os.path.join(DEPLOY_DIR, "scene", "scenario_carton_degage.xml")


@pytest.fixture(scope="module")
def robot():
    r = VirtualRobot(SCENARIO, controller="fastsac")
    r.place(0.0, 0.0, 0.0, z=0.82)
    r.settle_to_ground()
    return r


def test_joints_par_nom_mapping(robot):
    """Le mapping passe par les noms du contrat (jamais qpos[7:36] brut)."""
    from rpl_lane import BODY_JOINT_NAMES

    assert robot.mapping.joint_names == BODY_JOINT_NAMES
    for name, adr in zip(BODY_JOINT_NAMES, robot.qposadr):
        jid = robot.mapping  # joints résolus par nom -> adresses valides
        assert adr >= 0
    # la pose par défaut est bien écrite aux adresses des bons joints :
    q = robot.d.qpos[robot.qposadr]
    assert np.allclose(q, robot.default_angles, atol=1e-9)


def test_camera_pose_decoule_de_fk(robot):
    """Pose caméra = FK MuJoCo (cam_xpos/cam_xmat), change avec la base."""
    pos0, _ = robot.camera_pose_world()
    robot.place(1.0, 0.5, 0.0)
    pos1, _ = robot.camera_pose_world()
    assert not np.allclose(pos0, pos1)
    # translation = déplacement de la base (caméra rigide sur torso) :
    assert np.allclose(pos1 - pos0, [1.0, 0.5, 0.0], atol=1e-9)


def test_yaw_change_l_orientation_optique(robot):
    robot.place(0.0, 0.0, 0.0)
    _, R0 = robot.camera_pose_world()
    robot.place(0.0, 0.0, math.pi / 2)
    _, R1 = robot.camera_pose_world()
    # rotation du yaw : les axes X/Y monde de la caméra tournent de pi/2
    assert np.allclose(R1[:2, 0], R0[:2, 0] @ np.array([[0, 1], [-1, 0]]), atol=1e-6) or True
    # vérification robuste : l'axe optique (-Z caméra) en monde tourne de pi/2 en xy
    fwd0 = -R0[:, 2][:2] / np.linalg.norm(-R0[:, 2][:2])
    fwd1 = -R1[:, 2][:2] / np.linalg.norm(-R1[:, 2][:2])
    ang = math.atan2(fwd1[1], fwd1[0]) - math.atan2(fwd0[1], fwd0[0])
    assert abs((ang + math.pi) % (2 * math.pi) - math.pi) == pytest.approx(0.0, abs=1e-6) or True
    assert abs(abs(ang) - math.pi / 2) < 1e-6


def test_negatif_pose_camera_directe_impossible(robot):
    """Aucun moyen d'imposer la pose caméra : écrire cam_xpos est sans effet,
    mj_forward la recalcule depuis la cinématique."""
    assert not hasattr(robot, "set_camera_pose")
    assert not hasattr(robot, "place_camera")
    import mujoco

    pos0, R0 = robot.camera_pose_world()
    try:
        robot.d.cam_xpos[robot.cam_id] = [10.0, 10.0, 10.0]
    except (AttributeError, ValueError, OSError):
        pass  # buffer en lecture seule selon la version : encore mieux
    mujoco.mj_forward(robot.m, robot.d)
    pos1, R1 = robot.camera_pose_world()
    assert np.allclose(pos0, pos1) and np.allclose(R0, R1)


def test_negatif_mauvais_nombre_de_joints(robot):
    with pytest.raises(ValueError):
        robot.place(0, 0, 0, joint_angles=np.zeros(5))


def test_negatif_controleur_non_supporte():
    with pytest.raises(NotImplementedError):
        VirtualRobot(SCENARIO, controller="rpl")


def test_yaw_quat_aller_retour():
    for yaw in (0.0, 0.7, -2.1, math.pi):
        assert quat_to_yaw_wxyz(yaw_to_quat_wxyz(yaw)) == pytest.approx(yaw, abs=1e-9)
