#!/usr/bin/env python3
"""verify_generated_scene.py — P6.C : vérification de la scène générée M3.

Vérifie, sans mujoco (ElementTree uniquement) :
  1. que la scène générée et le robot générés existent et parsent ;
  2. que la scène générée include bien le robot généré du même répertoire ;
  3. que le robot généré contient la base flottante + 29 joints corporels
     et les deux caméras D435i du rig ;
  4. que le meshdir du robot généré pointe vers un répertoire d'assets
     EXISTANT (les assets canoniques restent la seule source) ;
  5. la fraîcheur : XMLs générés plus récents que les fichiers canoniques
     (deploy/deploy_mujoco/scene) dont ils dérivent.

Exit 0 = conforme ; exit != 0 avec message = démarrage intégré refusé.
"""

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCENE_DIR = REPO / "deploy" / "deploy_mujoco" / "scene"
OUT_DIR = REPO / "integration" / "mujoco" / "generated"
SCENE_OUT = OUT_DIR / "rpl_terrain_29dof_m3.xml"
ROBOT_OUT = OUT_DIR / "g1_29dof_freebase_m3_local.xml"
CANONICAL = [SCENE_DIR / "rpl_terrain_29dof.xml", SCENE_DIR / "g1_29dof_freebase_local.xml"]

# 29 joints corporels pilotés par la politique RPL (contrat rpl_lane.BODY_JOINT_NAMES).
POLICY_JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]


def fail(msg: str) -> None:
    print(f"[P6C] REFUS : {msg}", file=sys.stderr)
    sys.exit(1)


def main() -> None:
    for path in (SCENE_OUT, ROBOT_OUT):
        if not path.exists():
            fail(f"fichier généré absent : {path} — relancer make_m3_scene.py")
    for path in (SCENE_OUT, ROBOT_OUT):
        try:
            ET.parse(path)
        except ET.ParseError as exc:
            fail(f"XML généré invalide ({path}) : {exc}")

    # 2. include du robot généré
    scene_root = ET.parse(SCENE_OUT).getroot()
    includes = [i.get("file", "") for i in scene_root.iter("include")]
    if not any(os.path.basename(inc) == ROBOT_OUT.name for inc in includes):
        fail(f"la scène générée n'include pas {ROBOT_OUT.name} (includes={includes})")

    # 3. robot généré : base flottante + les 29 joints de la politique + caméras D435i
    robot_root = ET.parse(ROBOT_OUT).getroot()
    joints = [j for j in robot_root.iter("joint")]
    free = [j for j in joints if j.get("type") == "free"]
    if len(free) != 1 or free[0].get("name") != "floating_base_joint":
        fail(f"base flottante attendue unique, trouvée : {[j.get('name') for j in free]}")
    body_joints = {j.get("name") for j in joints if j.get("type") != "free"}
    # le modèle 29 DOF peut contenir des joints non actionnés supplémentaires
    # (34 joints corporels au total) : exiger la présence des 29 joints
    # contractuels de la politique, pas un compte total exact.
    missing = [n for n in POLICY_JOINTS if n not in body_joints]
    if missing:
        fail(f"joints de la politique absents du robot généré : {missing}")
    cams = {c.get("name") for c in robot_root.iter("camera")}
    for cam in ("d435_color", "d435_depth"):
        if cam not in cams:
            fail(f"caméra '{cam}' absente du robot généré (rig D435i)")

    # 4. meshdir résolu et existant (chemin absolu du conteneur /rpl -> hôte)
    compiler = robot_root.find("compiler")
    meshdir = compiler.get("meshdir") if compiler is not None else None
    candidates = []
    if meshdir:
        candidates.append(meshdir)
        if meshdir.startswith("/rpl"):
            candidates.append(str(REPO) + meshdir[len("/rpl"):])
    if not meshdir or not any(os.path.isdir(c) for c in candidates):
        fail(f"meshdir du robot généré absent ou inexistant : '{meshdir}'")
    meshdir = next(c for c in candidates if os.path.isdir(c))

    # 5. fraîcheur vs canonique
    for canonical in CANONICAL:
        if canonical.exists() and os.path.getmtime(SCENE_OUT) < os.path.getmtime(canonical):
            fail(
                f"scène générée périmée ({SCENE_OUT.name} plus ancienne que "
                f"{canonical.name}) — relancer make_m3_scene.py"
            )

    print(
        f"[P6C] Scène générée conforme : 29 joints corporels + base flottante, "
        f"rig D435i présent, meshdir={meshdir}, fraîche vs canonique."
    )


if __name__ == "__main__":
    main()
