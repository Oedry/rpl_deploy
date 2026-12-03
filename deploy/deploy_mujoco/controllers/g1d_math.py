"""Fonctions pures de la base et de la colonne du G1-D, testables sans ROS ni MuJoCo."""

import numpy as np

ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
SIDES = ("left", "right")


def wheel_targets(v, w, radius, track):
    """Vitesses des roues (rad/s) : +x devant ; axe de la roue droite +Y, de la gauche -Y (URDF officiel)."""
    return np.array([-(v - w * track / 2) / radius, (v + w * track / 2) / radius])


def height_targets(total):
    """Répartit une hauteur totale de colonne (0 à 0,42 m) également sur les deux étages."""
    return np.full(2, np.clip(total, 0.0, 0.42) / 2)
