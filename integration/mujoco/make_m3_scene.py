#!/usr/bin/env python3
"""Génère la scène de référence M3 (surcouche additive, upstream intact).

rpl_terrain_29dof.xml et g1_29dof_freebase_local.xml de rpl_deploy ne sont
JAMAIS modifiés. Ce script produit, dans integration/mujoco/generated/ :

  - g1_29dof_freebase_m3_local.xml : copie du robot RPL + rig D435i injecté
    comme enfant de torso_link (caméras d435_color / d435_depth, PROVISOIRE,
    montage URDF unitree_ros rev_1_0) ;
  - rpl_terrain_29dof_m3.xml : copie de la scène RPL pointant vers le robot
    généré, meshdir réécrit vers les assets originaux.

Idempotent : chaque exécution régénère les fichiers depuis l'upstream.
"""
from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

RPL_DEPLOY = Path(__file__).resolve().parents[2]
SCENE_DIR = RPL_DEPLOY / "deploy" / "deploy_mujoco" / "scene"
OUT_DIR = RPL_DEPLOY / "integration" / "mujoco" / "generated"

RIG_BODY_NAME = "d435_mount"


def build() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Rig : corps d435_mount extrait de d435_rig.xml
    rig_root = ET.parse(Path(__file__).parent / "d435_rig.xml").getroot()
    rig_body = rig_root.find("worldbody/body")
    if rig_body is None or rig_body.get("name") != RIG_BODY_NAME:
        raise RuntimeError("d435_rig.xml : corps d435_mount introuvable")

    # 2. Robot : copie + injection du rig dans torso_link
    robot_tree = ET.parse(SCENE_DIR / "g1_29dof_freebase_local.xml")
    robot_root = robot_tree.getroot()
    compiler = robot_root.find("compiler")
    if compiler is None or compiler.get("meshdir") != "assets":
        raise RuntimeError("compiler/meshdir='assets' attendu dans le robot RPL")
    # meshdir absolu : le chemin relatif est résolu par rapport au CWD
    # par MuJoCo 3.17 (comportement mesuré, non documenté), un chemin
    # absolu supprime cette dépendance. La scène est régénérée au
    # démarrage dans l'environnement d'exécution (generated/ ignoré par
    # Git), les assets originaux restent la seule source.
    compiler.set("meshdir", str(SCENE_DIR / "assets"))
    torso = robot_root.find(".//body[@name='torso_link']")
    if torso is None:
        raise RuntimeError("body torso_link introuvable dans le robot RPL")
    # Insertion en tête du corps (avant les autres enfants) : position
    # relative au repère torso_link, cf. d435_rig.xml.
    torso.insert(0, rig_body)
    robot_out = OUT_DIR / "g1_29dof_freebase_m3_local.xml"
    robot_tree.write(robot_out, encoding="unicode")

    # 3. Scène : copie + include réécrit vers le robot généré
    scene_tree = ET.parse(SCENE_DIR / "rpl_terrain_29dof.xml")
    scene_root = scene_tree.getroot()
    inc = scene_root.find("include")
    if inc is None or inc.get("file") != "g1_29dof_freebase_local.xml":
        raise RuntimeError("include du robot attendu dans rpl_terrain_29dof.xml")
    inc.set("file", robot_out.name)
    scene_root.set("model", "rpl_terrain_29dof_m3")
    # framebuffer offscreen : le rig D435i rend en 1280x720 ; l'upstream
    # n'exige que 640x480 (défaut MuJoCo). On dimensionne pour la caméra
    # la plus grande, marge incluse.
    OFFW, OFFH = 1920, 1080
    visual = scene_root.find("visual")
    if visual is None:
        visual = ET.SubElement(scene_root, "visual")
    glob = visual.find("global")
    if glob is None:
        glob = ET.SubElement(visual, "global")
    glob.set("offwidth", str(OFFW))
    glob.set("offheight", str(OFFH))
    scene_out = OUT_DIR / "rpl_terrain_29dof_m3.xml"
    scene_tree.write(scene_out, encoding="unicode")

    print(f"[m3_scene] généré : {robot_out}")
    print(f"[m3_scene] généré : {scene_out}")


if __name__ == "__main__":
    sys.exit(build())
