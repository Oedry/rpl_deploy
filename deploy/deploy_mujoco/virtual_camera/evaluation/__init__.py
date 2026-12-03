"""Vérité terrain (tâche D / contrainte k) — SEUL module autorisé à lire le XML
de la scène et les données de l'objet. Les modules de planification
(capabilities, occupancy, reachability, collision, session, noise,
perturbation, virtual_robot, runner) n'importent JAMAIS ce module ni les
chemins d'assets de l'objet : c'est vérifié par
tests/test_information_separation.py.
"""

import os
import xml.etree.ElementTree as ET

import numpy as np


def object_pose_from_xml(scene_xml: str, body_name: str) -> dict:
    """
    Pose du body d'objet (ex. Carton0) dans le XML de scénario : pos + euler
    (attributs MuJoCo). Retourne {'pos': [x,y,z], 'euler': [r,p,y]} — vérité
    terrain réservée à l'évaluation des résultats.
    """
    if not os.path.exists(scene_xml):
        raise FileNotFoundError(scene_xml)
    tree = ET.parse(scene_xml)
    for body in tree.getroot().iter("body"):
        if body.get("name") == body_name:
            pos = [float(v) for v in (body.get("pos") or "0 0 0").split()]
            euler = [float(v) for v in (body.get("euler") or "0 0 0").split()]
            return {"pos": pos, "euler": euler}
    raise KeyError(f"body '{body_name}' introuvable dans {scene_xml}")


def object_visibility(rgb_depth_valid_fraction: float) -> float:
    """Fraction de pixels valides de l'objet dans la keyframe (0..1)."""
    return float(np.clip(rgb_depth_valid_fraction, 0.0, 1.0))
