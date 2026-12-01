#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# deploy_mujoco_pad.py — fork TÉLÉOP MANETTE (pygame) de deploy_mujoco.py
# (unitree_rl_gym). Jumeau MuJoCo de la policy, piloté au stick.
# Structure et observation STRICTEMENT identiques au script officiel :
# seules la lecture manette et la rampe de vitesse sont ajoutées.
#
# RÈGLES DU FORK (corrections review intégrées à la source) :
#   - PAS de frein brutal : le bouton A remet la CIBLE à zéro, la rampe
#     décélère en douceur. Jamais de "cmd *= 0.5" (arrêt quasi instantané
#     = à-coup = chute).
#   - AUCUNE référence au mapping "officiel" deploy_real : c'est un autre
#     référentiel (WirelessController ≠ pygame). Tout ici = conventions
#     pygame/SDL, à vérifier à l'usage (axes ET signes).
#   - AX_LX, AX_LY, AX_RX ci-dessous = PLACEHOLDERS probablement FAUX
#     (manette Xbox sous Linux : RX est souvent l'axe 3, l'axe 2 = gâchette).
#     Procédure : script de découverte des axes -> sed -> grep de contrôle.
#   - D-pad (hat 0) PRIORITAIRE sur les sticks : cibles fixes (haut +0.5 m/s,
#     bas -0.4, côtés ±0.4). Le bouton A reste prioritaire sur tout : cible -> 0.
#
# CHANGEMENTS (résumé AVANT -> APRÈS, une ligne par changement) :
#   - D-pad (hat 0) : aucun -> si hat != (0,0), retour immédiat cible fixe [(0,1)->[+0.5,0,0], (0,-1)->[-0.4,0,0], (1,0)->[0,-0.4,0], (-1,0)->[0,+0.4,0]] (priorité sur sticks)
#   - RATE (rampe) : [2.0, 1.0, 3.0] -> [3.0, 1.5, 4.0]
#   - max_cmd (configs/g1_terrain.yaml) : [0.8, 0.5, 1.57] -> [1.0, 0.5, 1.57] (vx seul ; si le yaml définit max_cmd c'est lui qui gagne via config.get, DEFAULT_MAX_CMD inchangé)
#   - Caméra tête : aucune -> d435i_rgb dans g1_12dof_cam.xml (fovy="43", lu dans ~/Downloads/g1_camera_model/config/g1_23dof_rev_1_0_scan.xml) ; quat : "0.91496 0 0.40354 0" -> "0.91496 0 -0.40354 0" (regard arrière-bas -> avant-bas ~42°, cible (+0.74,0,-0.67)) ; pos pelvis : 0.0576235 0.01753 0.42987 -> 0.05366 0.01753 0.47387 (pose monde équivalente au montage validé, torso compensé) ; xml_path -> g1_terrain_scene_cam.xml (scène+cam ; le robot seul n'a pas de sol) ; rendu offscreen RGB+profondeur 640x480 @10 Hz, cam_calib.png au démarrage, log d_min, alerte d_min<0.8 m
#   - Estimateur d_min : bande 60 dernières lignes + min des d>0 -> lignes 360-420 + min des 0.3<d<5.0 -> filtre min 0.3 -> 0.55 m (monde utile >= 0.55, anti auto-détection ; max 5.0 et seuil alerte 0.8 m inchangés)
#   - Prints événementiels (edge-triggered, bloc 50 Hz uniquement, jamais en continu) : log 1 Hz enrichi de v=[vx,vy] m/s + wz ; [PAD] D-pad changement + appui A ; [CHUTE] z<0.40 (flag remis si z>0.60) ; [DÉRIVE] target nul >2 s ET |v|>0.15 m/s (répété 1/5 s) ; [CAM] approche/dégagé si |Δd_min|>=0.3 m ; [ATTENTION] |cmd wz|>1.0 rad/s ET d_min<2.0 m (répété 1/3 s)
#   - CORRECTIF : [ATTENTION] seuil d_min 1.5 -> 2.0 m
#   - FREIN v2 (remplace v1 vitesse pure) : ancre monde (a_x,a_y,yaw_a) capturée au front montant ; hystérésis engage si |cible|<0.05 (3 axes) / libère si >0.12 (un axe) ; correction = [clip(-0.5*e_x-0.35*vx_b,±0.15), clip(-0.5*e_y-0.35*vy_b,±0.15), clip(-0.8*e_yaw-0.25*wz,±0.20)] avec e = pos-ancre projeté corps (signe stabilisant : écart décroît) ; statut 1/5 s : écart ancre
#   - Fenêtre stream G1-CAM (PAD_CAM_VIEW=0 désactive) : à 10 Hz, hstack RGB + profondeur colorisée 0-5 m (invalides en noir) redimensionnée ~960x360, cv2.imshow+waitKey(1), destroyAllWindows en fin de script ; frames déjà rendues réutilisées (aucun rendu supplémentaire)
#   - GARDIEN v3 (remplace v2) : calibration 1,0 s après démarrage, médiane sur la MOITIÉ centrale des colonnes, garde-fou d_flat uniforme (max-min<0.05) -> mode DIAGNOSTIC (prints, aucun plafond), >30% invalides -> désactivé ; lignes 280-400 ; 3 tiers de colonnes analysés séparément (gauche|devant|droite), H par tiers = médiane des 3 dernières frames caméra ; signature H>=0.10 tenue 2 frames, fin après 2 frames sous seuil ; plafond = max des 3 tiers : 0.30 si H>=0.22 sinon 0.60 (mode NORMAL uniquement, jamais frein/recul, RB outrepasse, 1 print/épisode) ; log 1 Hz enrichi de esc: H=+NN cm (dir)
#   - CORRECTIFS caméra : CAM_X_CROP=0.15 (rognage horizontal de chaque côté AVANT d_min et AVANT les 3 tiers du gardien ; tiers sur colonnes restantes) ; d_flat = MIN par ligne (pixels valides 0.3-5.0 m) au lieu de la médiane (saturée à 1.878 par quantification du depth buffer EGL) — garde-fou max-min<0.05 inchangé ; d_min filtre min 0.55 m (monde utile >= 0.55)
#   - PAD_CONFIG=<yaml> : sélection du config au lancement (défaut g1_terrain.yaml si env absent) + print du chemin de config au démarrage ; PAD_STAIR_TEST=1 : mode test escalier (g1_stairs_scene.xml) — pilotage AUTO [PAD_TEST_VX,0,0] constant (manette ignorée sauf Start, frein jamais engagé), gardien auto-OUTREPASSÉ (prints [ESCALIER] conservés, aucun plafond), [TEST-MARCHES] marche n (h_n cm, z attendu ≈ cumul+0.78) franchie quand x dépasse STAIR_TEST_X0 + STAIR_TEST_DEPTH*n ; profil 10 marches STAIR_TEST_H=[2.5..40] cm synchro avec g1_stairs_scene.xml (cumul 1.675 m)
#   - Lane Isaac model_14250 (configs/g1_14250.yaml, champ format: isaac) : obs 48 BRUTES [lin_vel_b(3), ang_vel_b(3), projected_gravity(3), cmd(3) raw, joint_pos_rel(12), joint_vel_rel(12), last_action(12)], sans phase ni scales ; permutation joints PERM_CANDIDATE='A' (PERM_OBS deploy->train sur les 2 blocs 12 joints de l'obs, PERM_ACT train->deploy sur la sortie action) ; qvel[0:3]=linéaire MONDE -> lin_vel_b via quat_rotate_inverse, qvel[3:6]=angulaire CORPS (vérifié empiriquement) ; sans format isaac -> lane motion.pt inchangée ; export_14250.py exporte la MEAN de l'acteur en jit et ÉCHOUE si obs != 48 ou actions != 12
#   - [2026-11-24] M2C : lane format=="mjlab_stair" (configs/g1_mjstairs.yaml, G1 29 DoF + policy ONNX
#     stair parkour_mjlab 0e2cb60f + depth front_depth 64x48) — TOUT le code stair est gate sur
#     obs_format=="mjlab_stair" (module mjlab_stair_policy.py, import lazy onnxruntime) ; lanes
#     motion/isaac strictement inchangees. Hors gate, seuls deltas toleres : nom de camera depth
#     param (defaut "d435i_rgb" inchange) et clip de couple UNIQUEMENT si clip_torque_to_cmd_range
#     dans la config (absent des configs actuelles). Contrat : PORT_CONTRACT.md.
#   - [2026-11-24] M4A (diagnostic, gate automode PAD_STAIR_TEST + lane mjlab_stair uniquement) :
#     PAD_TEST_VY / PAD_TEST_YAW (defauts 0.0 -> automode = [PAD_TEST_VX,0,0] comme avant),
#     PAD_STAIR_SCENE=flat force la scene normale (terrain) en lane stair meme avec PAD_STAIR_TEST=1,
#     log [AUTO] 1 Hz en automode. Aucun comportement existant change sans ces variables.
#
# Lancement [Ubuntu natif] (venv ~/unitree_env activé) :
#   cd ~/unitree/unitree_rl_gym/deploy/deploy_mujoco
#   PYTHONPATH=../.. python3 deploy_mujoco_pad.py g1_terrain.yaml \
#       2>&1 | tee ~/jalon5_pad_v1.log
# (NOUVEAU nom de log à chaque retry.)
# Si les axes restent figés à 0 (piège SDL "dummy") :
#   SDL_VIDEODRIVER=x11 PYTHONPATH=../.. python3 deploy_mujoco_pad.py ...
# (fonctionne quelle que soit la version du script : setdefault respecte une
#  valeur déjà définie dans l'environnement.)
# Si js0 n'est pas la manette (doublon js0/js1) : remplacer Joystick(0) par
# Joystick(1) dans deploy_mujoco_pad.py ET joystick_discover.py.
# ---------------------------------------------------------------------------
import os
import sys
import time

# Driver vidéo SDL : "dummy" par défaut = pas de fenêtre pygame (le viewer
# MuJoCo affiche déjà la scène). PIÈGE CONNU : certaines versions de SDL figent
# les événements manette sous driver dummy (axes collés à 0). Sorties :
#   - PAD_NO_SDL_DUMMY=1 ...  (saute le setdefault, vraie pile X11)
#   - ou version-agnostique : SDL_VIDEODRIVER=x11 ... (setdefault la respecte,
#     marche même avec la version sans la variable)
# Même mécanisme dans joystick_discover.py.
if os.environ.get("PAD_NO_SDL_DUMMY", "0") != "1":
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

# Fenêtre stream caméra G1-CAM (cv2.imshow RGB + profondeur) : PAD_CAM_VIEW=0 pour désactiver
CAM_VIEW = os.environ.get("PAD_CAM_VIEW", "1") != "0"

import argparse

import mujoco
import mujoco.viewer
import numpy as np
import pygame
import torch
import yaml

# Ce script vit dans dev/ : remonter d'un niveau pour rpl_lane/controllers, et à la
# racine du dépôt pour legged_gym (LEGGED_GYM_ROOT_DIR).
_DEPLOY = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
for _p in (_DEPLOY, os.path.abspath(os.path.join(_DEPLOY, "..", ".."))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from legged_gym import LEGGED_GYM_ROOT_DIR


# ---------------------------------------------------------------------------
# TÉLÉOP MANETTE — réglages (axes À RÉGLER après la découverte)
# ---------------------------------------------------------------------------
# AXES PLACEHOLDERS probablement FAUX sur manette Xbox sous Linux.
# Après découverte, mettre les vrais indices puis VÉRIFIER :
#   sed -i 's/AX_LX, AX_LY, AX_RX = 0, 1, 3/AX_LX, AX_LY, AX_RX = a, b, c/' deploy_mujoco_pad.py
#   grep -n "AX_LX, AX_LY" deploy_mujoco_pad.py   # doit afficher la NOUVELLE ligne
AX_LX, AX_LY, AX_RX = 0, 1, 3  # <LX=gauche/droite> <LY=avant/arrière> <RX=rotation>
# Xbox Series X (xpad/SDL, vérifié sur /dev/input/js1) : 0=LX 1=LY 2=L2(trigger) 3=RX 4=RY 5=R2(trigger)
AX_L2 = 2  # gâchette L2 : axe 2, repos -1.0 -> plein +1.0 ; agit comme BTN_STOP (arrêt doux)

BTN_STOP = 0      # bouton A (Xbox) : cible -> zéro, la rampe décélère (arrêt doux)
BTN_QUIT = 7      # bouton START/Options : quitter proprement
BTN_FREIN = 2     # bouton X (Xbox) : bascule le frein de station anti-dérive (défaut ON)
BTN_RB = 5        # bouton RB (Xbox) : bascule l'outrepasse du gardien escalier (défaut OFF)
DEADZONE = 0.15   # zone morte des sticks (fine commande au centre)

# Rampe de vitesse (slew-rate) : la commande EFFECTIVE glisse vers la cible à
# cette vitesse maximale, par axe. Unités : m/s par seconde (vx, vy), rad/s par
# seconde (wz). Arrêt depuis max_cmd [0.8, 0.5, 1.57] : ~0.8 s / ~1.0 s / ~0.8 s.
RATE = np.array([3.0, 1.5, 4.0], dtype=np.float32)

# Bornes de commande si le yaml n'en définit pas (g1_terrain.yaml a max_cmd).
DEFAULT_MAX_CMD = np.array([0.8, 0.5, 1.57], dtype=np.float32)

# Lignes caméra échantillonnées par le gardien v3 (calibration sol + hauteur).
# v3 : on abandonne 420-460 (contaminées par les propres pieds en gait).
LIGNES_GARDIEN = [280, 300, 320, 340, 360, 380, 400]

# Rognage horizontal du champ caméra (fraction rognée de CHAQUE côté, 0 = désactivé) :
# appliqué AVANT l'estimateur d_min et AVANT le découpage en 3 tiers du gardien (les tiers
# se répartissent sur les colonnes centrales restantes), pour exclure les propres bras
# du robot (~0.45 m) qui pendent dans les bords du champ.
CAM_X_CROP = 0.15

# Mode test escalier (PAD_STAIR_TEST=1, avec PAD_CONFIG=configs/g1_stairs.yaml) :
# mesure du seuil de hauteur de marche de la policy motion.pt sur g1_stairs_scene.xml.
# Escalier frontal le long de +x : pied de la 1re marche à STAIR_TEST_X0, profondeur
# STAIR_TEST_DEPTH par marche, hauteurs INDIVIDUELLES STAIR_TEST_H (m, cumul final 1.675 m).
# SYNCHRO EXACTE avec les geoms stair* de g1_stairs_scene.xml (cette liste est la référence).
STAIR_TEST_X0 = 3.0
STAIR_TEST_DEPTH = 0.30
STAIR_TEST_H = [0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30, 0.40]
STAIR_TEST_Z0 = 0.78   # z pelvis au spawn (pour le z attendu du dessus d'une marche franchie)
STAIR_TEST = os.environ.get("PAD_STAIR_TEST", "0") == "1"
PAD_TEST_VX = float(os.environ.get("PAD_TEST_VX", "0.50"))  # vitesse auto du mode test (m/s)
# M4A : composantes latérale/yaw de l'automode (défauts 0.0 -> [PAD_TEST_VX,0,0] comme avant)
PAD_TEST_VY = float(os.environ.get("PAD_TEST_VY", "0.0"))
PAD_TEST_YAW = float(os.environ.get("PAD_TEST_YAW", "0.0"))

# Lane Isaac (format: isaac, ex. configs/g1_14250.yaml) : permutation des 12 joints entre
# l'ordre deploy MJCF (g1_12dof.xml, vérifié : par jambe L puis R
# [hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll]) et l'ordre d'entraînement
# Isaac Lab (g1_minimal.usd, inconnu -> 2 candidats) :
#   A = par jambe [hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll] (= ordre MJCF, perm identité)
#   B = par jambe [hip_yaw, hip_roll, hip_pitch, knee, ankle_pitch, ankle_roll]
# PERM_OBS : obs deploy -> obs train (blocs 12 joints) ; PERM_ACT : action train -> deploy.
PERM_CANDIDATE = "A"
_JOINTS_DEPLOY = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"]  # ordre MJCF réel
_JOINTS_TRAIN = {"A": _JOINTS_DEPLOY,
                 "B": ["hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll"]}[PERM_CANDIDATE]


def _joint_names(per_leg):
    return [f"{side}_{j}_joint" for side in ("left", "right") for j in per_leg]


_D_NAMES = _joint_names(_JOINTS_DEPLOY)
_T_NAMES = _joint_names(_JOINTS_TRAIN)
PERM_OBS = np.array([_D_NAMES.index(j) for j in _T_NAMES], dtype=np.int64)  # deploy -> train (obs)
PERM_ACT = np.array([_T_NAMES.index(j) for j in _D_NAMES], dtype=np.int64)  # train -> deploy (action)


def get_gravity_orientation(quaternion):
    qw = quaternion[0]
    qx = quaternion[1]
    qy = quaternion[2]
    qz = quaternion[3]

    gravity_orientation = np.zeros(3)

    gravity_orientation[0] = 2 * (-qz * qx + qw * qy)
    gravity_orientation[1] = -2 * (qz * qy + qw * qx)
    gravity_orientation[2] = 1 - 2 * (qw * qw + qz * qz)

    return gravity_orientation


def pd_control(target_q, q, kp, target_dq, dq, kd):
    """Calculates torques from position commands"""
    return (target_q - q) * kp + (target_dq - dq) * kd


def shape_axis(v, deadzone=DEADZONE):
    """Zone morte + renormalisation : petit déplacement du stick = commande fine."""
    v = np.clip(v, -1.0, 1.0)
    if abs(v) < deadzone:
        return 0.0
    return (v - np.sign(v) * deadzone) / (1.0 - deadzone)


def slew_toward(cmd, target, rate, dt):
    """Glisse cmd vers target à vitesse bornée, par axe. PAS de frein sec."""
    delta = np.clip(target - cmd, -rate * dt, rate * dt)
    return cmd + delta


def quat_rotate_inverse(q, v):
    """Rotation monde -> repère corps : v_b = R(q)^T v (q = w,x,y,z, convention MuJoCo)."""
    w = q[0]
    qv = q[1:4]
    t = 2.0 * np.cross(qv, v)
    return v - w * t + np.cross(qv, t)


if __name__ == "__main__":
    # get config file name from command line (PAD_CONFIG=... surcharge ; défaut g1_terrain.yaml)
    parser = argparse.ArgumentParser()
    parser.add_argument("config_file", type=str, nargs="?", default="rpl_lane_43dof.yaml",
                        help="config file name in the config folder (défaut rpl_lane_43dof.yaml ; surchargé par PAD_CONFIG)")
    args = parser.parse_args()
    config_file = os.environ.get("PAD_CONFIG", args.config_file)
    if os.path.exists(config_file):
        config_path = config_file
    elif os.path.exists(f"configs/{config_file}"):
        config_path = f"configs/{config_file}"
    else:
        config_path = f"{LEGGED_GYM_ROOT_DIR}/deploy/deploy_mujoco/configs/{config_file}"
    print(f"[SCRIPT] Config utilisée : {config_path}", flush=True)

    with open(config_path, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
        policy_path = config["policy_path"].replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)
        xml_path = config["xml_path"].replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)

        simulation_dt = config["simulation_dt"]
        control_decimation = config["control_decimation"]

        kps = np.array(config["kps"], dtype=np.float32)
        kds = np.array(config["kds"], dtype=np.float32)
        default_angles = np.array(config["default_angles"], dtype=np.float32)

        ang_vel_scale = config["ang_vel_scale"]
        dof_pos_scale = config["dof_pos_scale"]
        dof_vel_scale = config["dof_vel_scale"]
        action_scale = config["action_scale"]
        cmd_scale = np.array(config["cmd_scale"], dtype=np.float32)

        num_actions = config["num_actions"]
        num_obs = config["num_obs"]

        # g1.yaml n'a pas max_cmd -> défaut ; g1_terrain.yaml l'a (0.8, 0.5, 1.57)
        max_cmd = np.array(config.get("max_cmd", DEFAULT_MAX_CMD), dtype=np.float32)

        # format d'obs : "motion" (défaut, lane motion.pt inchangée) ou "isaac" (lane model_14250, obs 48 brutes)
        obs_format = config.get("format", "motion")

        # --- M2C : paramètres hors-gate (valeurs par défaut = comportement actuel inchangé) ---
        cam_name = config.get("camera_name", "d435i_rgb")   # nom caméra depth paramétrable ; défaut inchangé
        clip_torque = bool(config.get("clip_torque_to_cmd_range", False))  # absent des configs actuelles -> inactif
        # --- M2C lane mjlab_stair : clés supplémentaires, UNIQUEMENT sous ce gate ---
        if obs_format == "mjlab_stair":
            joint_names_cfg = list(config["joint_names"])
            spawn_z = float(config["spawn_z"])
            yaw_clip = float(config["yaw_clip"])
            cam_name = config["policy_camera"]["name"]       # "front_depth" (yaml M2B)
            # PAD_STAIR_TEST : la lane stair prend alors la scène banc via stairs_test_xml_path.
            # Les lanes existantes ne passent PAS ici : leur mécanisme actuel (scène choisie par
            # la config, ex. PAD_CONFIG=configs/g1_stairs.yaml ; PAD_STAIR_TEST = auto-pilot seul) est intact.
            if STAIR_TEST and config.get("stairs_test_xml_path"):
                # M4A : PAD_STAIR_SCENE=flat force la scène normale (terrain) même avec PAD_STAIR_TEST=1
                if os.environ.get("PAD_STAIR_SCENE", "") == "flat":
                    print(f"[SCRIPT] lane mjlab_stair + PAD_STAIR_TEST + PAD_STAIR_SCENE=flat -> scène normale : {xml_path}", flush=True)
                else:
                    xml_path = config["stairs_test_xml_path"].replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)
                    print(f"[SCRIPT] lane mjlab_stair + PAD_STAIR_TEST -> scène banc : {xml_path}", flush=True)

    # PAD_SCENE=<xml> : surcharge la scène chargée (xml_path du yaml) — ex. scène métro :
    #   PAD_SCENE=scene/rico_scene_g1.xml   (chemin relatif = dossier du script ; absolu accepté)
    # La scène doit contenir le robot EN PREMIER (freebase en qpos[0:7]) + les caméras
    # attendues par la lane (rpl : cam_front_depth/cam_back_depth ; tête : head_camera).
    pad_scene = os.environ.get("PAD_SCENE", "")
    if pad_scene:
        if not os.path.isabs(pad_scene):
            pad_scene = os.path.join(os.path.dirname(os.path.abspath(__file__)), pad_scene)
        if not os.path.exists(pad_scene):
            raise FileNotFoundError(f"[SCRIPT] PAD_SCENE introuvable : {pad_scene}")
        xml_path = pad_scene
        print(f"[SCRIPT] PAD_SCENE -> scène surchargée : {xml_path}", flush=True)

    print(f"[SCRIPT] format d'obs : {obs_format}", flush=True)
    control_dt = simulation_dt * control_decimation  # 0.002 * 10 = 50 Hz
    NDOF = len(kps)  # nb de joints du robot : slices bornés (scènes multi-objets OK si robot 1er)

    # --- Manette -------------------------------------------------------------
    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        print("[PAD] ERREUR : aucune manette détectée. Verifier : ls /dev/input/js*")
        sys.exit(1)
    pad = pygame.joystick.Joystick(0)
    pad.init()
    print(f"[PAD] {pad.get_name()} — {pad.get_numaxes()} axes, {pad.get_numbuttons()} boutons")
    print(f"[PAD] Mapping ACTUEL : AX_LX={AX_LX} AX_LY={AX_LY} AX_RX={AX_RX} AX_L2={AX_L2} | "
          f"BTN_STOP={BTN_STOP} (A) | BTN_QUIT={BTN_QUIT} (Start) | L2 (axe {AX_L2}>0.5) = stop aussi")
    pygame.event.pump()
    print(f"[PAD] axes au repos : "
          f"{[round(pad.get_axis(i), 2) for i in range(pad.get_numaxes())]}")
    if pad.get_numhats() > 0:
        print(f"[PAD] hat au repos : {pad.get_hat(0)}  (pygame : haut=+1, droite=+1)")
    print("[PAD] Conventions de travail (pygame/SDL, rien d'officiel) :")
    print("[PAD]   stick AVANT -> axe Y NEGATIF | stick DROITE -> axe X positif")
    print("[PAD]   si une direction s'inverse a l'ecran, flipper le signe dans read_pad_to_target()")

    # etat de la teleop
    cmd = np.zeros(3, dtype=np.float32)          # commande EFFECTIVE vue par la policy
    target_cmd = np.zeros(3, dtype=np.float32)    # cible issue du stick

    def read_pad_to_target():
        """Convertit la manette en cible (vx, vy, wz).

        D-pad (hat 0) PRIORITAIRE sur les sticks : commande FIXE, retour
        immédiat (les axes ne sont même pas lus). Convention pygame :
        haut=(0,1), bas=(0,-1), droite=(1,0), gauche=(-1,0).
        Le bouton A reste prioritaire sur tout : cible -> zéro (arrêt doux).

        Sinon, sticks — conventions pygame/SDL (PAS un référentiel officiel ;
        le stick AVANT renvoie un axe Y NEGATIF, c'est du pur pygame) :
          - avant       : ly < 0 -> vx = -ly * max_cmd[0]
          - strafe      : lx > 0 (droite) -> vy = -lx * max_cmd[1]  [signe a verifier a l'usage]
          - rotation    : rx > 0 (droite) -> wz = -rx * max_cmd[2]  [signe a verifier a l'usage]
        Si un sens est inversé à l'écran, flipper LE signe correspondant ici.
        """
        pygame.event.pump()
        # ---- D-pad (hat) : si hat != (0,0), retourner immédiatement la cible
        #      FIXE correspondante (priorité sur les sticks) ----
        if pad.get_numhats() > 0:
            hat = pad.get_hat(0)
            if hat != (0, 0):
                if hat == (0, 1):   return np.array([+0.5, 0.0, 0.0], dtype=np.float32)  # tout droit, wz verrouillé
                if hat == (0, -1):  return np.array([-0.4, 0.0, 0.0], dtype=np.float32)  # reculer
                if hat == (1, 0):   return np.array([0.0, -0.4, 0.0], dtype=np.float32)  # droite
                if hat == (-1, 0):  return np.array([0.0, +0.4, 0.0], dtype=np.float32)  # gauche
        # sinon : les sticks reprennent la main
        try:
            ly = pad.get_axis(AX_LY)
            lx = pad.get_axis(AX_LX)
            rx = pad.get_axis(AX_RX)
        except pygame.error as e:
            print(f"[PAD] axe indisponible ({e}) — cible zéro, arrête le script et vérifie AX_*")
            return np.zeros(3, dtype=np.float32)
        t = np.zeros(3, dtype=np.float32)
        t[0] = -shape_axis(ly) * max_cmd[0]
        t[1] = -shape_axis(lx) * max_cmd[1]
        t[2] = -shape_axis(rx) * max_cmd[2]
        return t

    # define context variables
    action = np.zeros(num_actions, dtype=np.float32)
    target_dof_pos = default_angles.copy()
    obs = np.zeros(num_obs, dtype=np.float32)

    counter = 0

    # Load robot model
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    m.opt.timestep = simulation_dt

    # Indices qpos/dof des NDOF joints du robot pilotés par le PD. Défaut : slices
    # [7:7+NDOF] / [6:6+NDOF] (robot 1er body, freebase en qpos[0:7]). Lane rpl avec
    # un modèle > NDOF joints (ex. G1 43 dof avec mains, joints de mains intercalés) :
    # remapping PAR NOM des NDOF joints du contrat RPL (BODY_JOINT_NAMES de rpl_lane).
    QPOSADR = np.arange(7, 7 + NDOF, dtype=int)
    DOFADR = np.arange(6, 6 + NDOF, dtype=int)
    RPL_ACT = None  # actuator index de chaque joint du contrat (lane rpl, modèle > NDOF)
    if obs_format == "rpl" and m.njnt > 1 + NDOF:
        from rpl_lane import BODY_JOINT_NAMES
        jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in BODY_JOINT_NAMES]
        if any(j < 0 for j in jids):
            raise ValueError("[RPL] joints du contrat absents du modèle : "
                             + str([n for n, j in zip(BODY_JOINT_NAMES, jids) if j < 0]))
        QPOSADR = np.array([m.jnt_qposadr[j] for j in jids], dtype=int)
        DOFADR = np.array([m.jnt_dofadr[j] for j in jids], dtype=int)
        # actuateur de chaque joint du contrat (transmission joint) -> ctrl par nom
        RPL_ACT = np.full(NDOF, -1, dtype=int)
        for i, j in enumerate(jids):
            for a in range(m.nu):
                if int(m.actuator_trnid[a, 0]) == j:
                    RPL_ACT[i] = a
                    break
        print(f"[SCRIPT] modèle {m.njnt - 1} dof > {NDOF} : remapping par nom des {NDOF} joints du contrat RPL", flush=True)

    # --- M2C lane mjlab_stair (gate) : contrat modèle + spawn + near plan + policy ONNX ---
    stair_policy = None
    stair_renderer = None
    rpl_lane = None
    # lane side OpenHomie (pas de côté vy) — mêmes garde-fous que controllers/locomotion.py
    homie_lane = None
    side_on = False
    side_w = 0.0
    hold_until = 0.0
    HOMIE_KP29 = None
    HOMIE_KD29 = None
    if obs_format == "mjlab_stair":
        model_joints = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, m.njnt)]
        if model_joints != joint_names_cfg:
            raise ValueError(f"[MJSTAIR] ordre des joints du modèle != config joint_names :\n"
                             f"modele={model_joints}\nconfig={joint_names_cfg}")
        if len(kps) != m.nu:
            raise ValueError(f"[MJSTAIR] len(kps)={len(kps)} != m.nu={m.nu}")
        # spawn : pelvis (0,0,spawn_z) quat identité, joints = default_angles, v=0, ctrl=0, mj_forward
        # (transcription de initialize_data, unitree_mujoco_stair_server.py:500-513)
        d.qpos[0:7] = (0.0, 0.0, spawn_z, 1.0, 0.0, 0.0, 0.0)
        d.qpos[7:7 + len(default_angles)] = default_angles
        d.qvel[:] = 0.0
        d.ctrl[:] = 0.0
        mujoco.mj_forward(m, d)
        # near plan du rendu depth = render_near_m / extent (unitree_mujoco_stair_server.py:58,477)
        m.vis.map.znear = float(config["policy_camera"]["render_near_m"]) / float(m.stat.extent)
        # policy ONNX — import LAZY : onnxruntime n'est requis que pour cette lane (règle M2C-6)
        from mjlab_stair_policy import MjlabStairPolicy  # noqa: E402  (même dossier, déjà sur sys.path)
        stair_policy = MjlabStairPolicy(policy_path, config, model=m)
        stair_policy.reset()
        # renderer dédié depth policy : 64x48 (W x H), caméra front_depth (cfg policy_camera)
        stair_renderer = mujoco.Renderer(m, height=int(config["policy_camera"]["height"]),
                                         width=int(config["policy_camera"]["width"]))
        policy = None
    elif obs_format == "rpl":
        # === lane RPL (amazon-far/RPL), 100 % additive ===
        # policy ONNX rpl_holosoma_model_19999.onnx + obs 5761/575 + double caméra depth 27x48,
        # spawn AU SOL (pas de portique), vy forcé à 0 — voir rpl_lane.py (contrat répliqué
        # depuis rpl_sim2sim). OMP_NUM_THREADS=1 imposé dans rpl_lane (boucle 50 Hz).
        from rpl_lane import RplLane  # noqa: E402  (même dossier, déjà sur sys.path)
        rpl_lane = RplLane(policy_path, config, m, d)
        # spawn : PAD_SPAWN_XY="x,y" (env) prioritaire sur config spawn_xy, défaut (0,0)
        _sxy = os.environ.get("PAD_SPAWN_XY", "")
        spawn_xy = [float(v) for v in _sxy.split(",")] if _sxy else list(config.get("spawn_xy", [0.0, 0.0]))
        rpl_lane.spawn(d, float(config.get("spawn_z", 0.78)), spawn_xy)
        policy = None
        # lane side OpenHomie chargée si side_policy_path défini (pas de côté vy uniquement)
        side_path = config.get("side_policy_path")
        if side_path:
            from homie_lane import HOMIE_KD29, HOMIE_KP29, HomieLane  # noqa: E402
            side_path = side_path.replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)
            cfg_side = dict(config)
            cfg_side["cmd_scale"] = config.get("side_cmd_scale", [2.0, 2.0, 0.25])
            cfg_side["default_cmd_height"] = float(config.get("side_default_height", 0.74))
            cfg_side["min_cmd_height"] = float(config.get("side_min_height", 0.60))
            cfg_side["max_cmd_height"] = float(config.get("side_max_height", 0.74))
            homie_lane = HomieLane(side_path, cfg_side, m, d)
            HOMIE_KP29 = HOMIE_KP29.copy() if hasattr(HOMIE_KP29, "copy") else HOMIE_KP29
            HOMIE_KD29 = HOMIE_KD29.copy() if hasattr(HOMIE_KD29, "copy") else HOMIE_KD29
            print(f"[PAD] lane side OpenHomie chargée : {side_path} "
                  f"|vy|>{config.get('side_vy_min', 0.08)}", flush=True)
    else:
        # load policy
        policy = torch.jit.load(policy_path)

    # --- Caméra tête d435i_rgb : rendu offscreen RGB + profondeur -------------
    # PUREMENT ADDITIF côté modèle (une caméra n'ajoute ni joint ni qpos, donc
    # nq/nv/nu et l'ordre des joints sont inchangés — vérifié par script).
    # Si le contexte GL échoue, la téléop continue SANS caméra.
    cam_renderer = None
    try:
        cam_renderer = mujoco.Renderer(m, height=480, width=640)
    except Exception as e:
        print(f"[CAM] AVERTISSEMENT : Renderer indisponible ({e}) — téléop sans caméra.")
    cam_slow_warned = False
    obstacle_alerted = False
    d_min = float("nan")
    # état des prints événementiels (edge-triggered : on mémorise l'état précédent)
    prev_hat_label = "relâché"
    prev_btn_stop = False
    chute_signalee = False
    still_steps = 0          # pas de contrôle consécutifs avec target_cmd nul
    last_drift_print = -10.0  # time.time() du dernier print [DÉRIVE]
    prev_d_min = float("nan")  # d_min de la frame caméra précédente
    last_rot_warn = -10.0     # time.time() du dernier print [ATTENTION]
    # état frein de station v2 (ancrage) / gardien escalier v2 (hauteur par référence sol)
    frein_on = True            # frein de station activé par défaut (bouton X)
    frein_actif_prev = False
    a_x, a_y, yaw_a = 0.0, 0.0, 0.0   # ancre monde capturée au front montant
    prev_btn_x = False
    last_frein_status = -10.0
    d_flat = {}                # calibration gardien v3 : {ligne caméra: profondeur sol médiane}
    gardien_mode = "desactive" # "desactive" | "diagnostic" (d_flat uniforme) | "normal"
    cap_vx = 0.60              # plafond vx courant du gardien (0.30 si H >= 0.22 m)
    escalier_frames = 0        # frames consécutives avec signature (H >= 0.10) — activation à 2
    escalier_sans = 0          # frames consécutives sous le seuil — fin à 2
    escalier_actif = False
    episode_cap_printed = False
    last_escalier_print = -10.0
    hist_tiers = {"gauche": [], "devant": [], "droite": []}  # H des 3 dernières frames par tiers
    esc_H_cm = 0               # estimation courante pour le log 1 Hz : esc: H=+NN cm (dir)
    esc_dir = "devant"
    gardien_outrepasse = False  # bouton RB (défaut : gardien réarmé)
    prev_btn_rb = False
    cam_view_ok = True         # fenêtre stream G1-CAM (désactivée si cv2/fenêtre indisponible)
    cam_win_created = False
    stair_next = 1             # mode test : prochaine marche à signaler (1..8)
    mjstair_ticks = 0          # M2C lane mjlab_stair : compteur de ticks policy
    last_mjstair_log = -10.0   # M2C : dernier print [MJSTAIR]
    if STAIR_TEST:
        gardien_outrepasse = True   # test policy brute : aucun plafond (prints [ESCALIER] conservés)
        print("[TEST-MARCHES] mode test escalier : gardien OUTREPASSÉ (mesure de la policy brute)", flush=True)

    # --- Calibration (avant la boucle) : 1 image RGB au repos -> cam_calib.png
    if cam_renderer is not None:
        try:
            mujoco.mj_forward(m, d)
            cam_renderer.update_scene(d, camera=cam_name)
            img = cam_renderer.render()
            try:
                import cv2
                cv2.imwrite("cam_calib.png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            except ImportError:
                from PIL import Image
                Image.fromarray(img).save("cam_calib.png")
            print(f"[CAM] Calibration OK : cam_calib.png ({img.shape[1]}x{img.shape[0]}, caméra {cam_name})")
        except Exception as e:
            print(f"[CAM] AVERTISSEMENT : calibration échoue ({e}) — on continue.")

    # --- Calibration gardien v3 : référence sol d_flat[r] (robot posé, 1,0 s après le démarrage)
    if cam_renderer is not None:
        try:
            time.sleep(1.0)   # attendre 1,0 s après le démarrage (robot posé) avant la capture
            cam_renderer.update_scene(d, camera=cam_name)
            cam_renderer.enable_depth_rendering()
            depth0 = cam_renderer.render()
            cam_renderer.disable_depth_rendering()
            w0 = depth0.shape[1]
            c0, c1 = w0 // 4, 3 * w0 // 4     # médiane sur la MOITIÉ centrale des colonnes
            for r in LIGNES_GARDIEN:
                vals = depth0[r, c0:c1]
                vals = vals[(vals > 0.3) & (vals < 5.0)]   # pixels valides 0.3-5.0 m seulement
                if vals.size > 0:
                    d_flat[r] = float(vals.min())          # MIN par ligne (médiane saturée par quantification EGL)
            n_inval = len(LIGNES_GARDIEN) - len(d_flat)
            if n_inval / len(LIGNES_GARDIEN) > 0.30:
                gardien_mode = "desactive"
                print(f"[GARDIEN] calibration INSUFFISANTE ({n_inval}/{len(LIGNES_GARDIEN)} lignes invalides > 30%) — gardien DÉSACTIVÉ",
                      flush=True)
            elif len(d_flat) > 0 and (max(d_flat.values()) - min(d_flat.values())) < 0.05:
                gardien_mode = "diagnostic"
                print(f"[GARDIEN] CALIBRATION SUSPECTE : d_flat uniforme ({min(d_flat.values()):.2f}..{max(d_flat.values()):.2f} m, écart < 0.05) "
                      f"— le sol plat doit donner des valeurs décroissantes vers le bas de l'image ; mode DIAGNOSTIC (prints, aucun plafond)",
                      flush=True)
            else:
                gardien_mode = "normal"
                print(f"[GARDIEN] d_flat = { {r: round(v, 2) for r, v in d_flat.items()} } — mode NORMAL", flush=True)
        except Exception as e:
            gardien_mode = "desactive"
            print(f"[GARDIEN] AVERTISSEMENT : calibration échoue ({e}) — gardien désactivé.")

    with mujoco.viewer.launch_passive(m, d) as viewer:
        # TELEOP : pas de fermeture automatique — la boucle vit jusqu'à la
        # fermeture de la fenêtre MuJoCo ou du bouton BTN_QUIT.
        print("[SCRIPT] Teleop manette prete. Fermer la fenetre (ou bouton Start) pour arreter.")
        start = time.time()
        while viewer.is_running():
            step_start = time.time()
            # PD généralisé à N = len(kps) (les arrays viennent de la config : N=12 lanes existantes,
            # N=29 lane mjlab_stair) : tau = kp*(q_des-q) - kd*dq avec dq_des=0 (pd_control:160-162)
            # Slices bornés [7:7+NDOF] / [6:6+NDOF] : le robot doit être le 1er body de la scène
            # (freebase qpos[0:7]) pour que ça marche aussi avec des scènes multi-objets (ex. métro).
            # gains PD avec blend RPL<->Homie pendant un pas de côté (lane side)
            if HOMIE_KP29 is not None:
                kps_now = (1.0 - side_w) * kps + side_w * HOMIE_KP29
                kds_now = (1.0 - side_w) * kds + side_w * HOMIE_KD29
            else:
                kps_now, kds_now = kps, kds
            tau = pd_control(target_dof_pos, d.qpos[QPOSADR], kps_now, np.zeros_like(kds_now), d.qvel[DOFADR], kds_now)
            if clip_torque:
                # clip UNIQUEMENT si la config le demande (lane mjlab_stair) : bornes = actuator
                # ctrlrange DU MODÈLE compilé — comme leur serveur (unitree_mujoco_stair_server.py:887-890),
                # PAS la table effort_limit du yaml (hip_roll = ±88 dans le XML, cf. leur WARN :1196-1216)
                tau = np.clip(tau, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
            if obs_format == "rpl" and m.nu > tau.shape[0]:
                # tau (NDOF) placed sur les actuateurs des NDOF joints du contrat PAR NOM
                # (RPL_ACT) ; le reste à 0 : 6 moteurs factices freebase en tête (sim RPL)
                # + moteurs hors contrat (ex. 14 moteurs de mains sur un modèle 43 dof).
                # Sur le modèle 29 dof freebase (35 moteurs) = [0]*6 + tau, identique à avant.
                d.ctrl[:] = 0.0
                if RPL_ACT is not None:
                    ok = RPL_ACT >= 0
                    d.ctrl[RPL_ACT[ok]] = tau[ok]
                else:
                    d.ctrl[:] = np.concatenate([np.zeros(m.nu - tau.shape[0]), tau])
            else:
                d.ctrl[:] = tau
            mujoco.mj_step(m, d)

            counter += 1
            if counter % control_decimation == 0:
                # ---- lecture manette (a 50 Hz, pas a chaque pas de physique) ----
                if pad.get_numbuttons() > BTN_QUIT and pad.get_button(BTN_QUIT):
                    print("[SCRIPT] BTN_QUIT -> arret propre")
                    break
                stop_pressed = (pad.get_numbuttons() > BTN_STOP and pad.get_button(BTN_STOP)) \
                    or pad.get_axis(AX_L2) > 0.5   # L2 (gâchette, axe 2) = arrêt aussi
                if stop_pressed:
                    # ARRET DOUX : cible -> zéro, la RAMPE découpe la vitesse.
                    # (PAS de "cmd *= 0.5" : arrêt quasi instantané = à-coup.)
                    target_cmd[:] = 0.0
                else:
                    target_cmd[:] = read_pad_to_target()
                # mode test escalier : pilotage AUTO constant (manette ignorée sauf Start/quit ;
                # cible jamais nulle -> le frein ne peut pas s'engager)
                if STAIR_TEST:
                    # M4A : automode = [PAD_TEST_VX, PAD_TEST_VY, PAD_TEST_YAW] (VY/YAW défaut 0.0
                    # -> [PAD_TEST_VX, 0.0, 0.0] strictement comme avant)
                    target_cmd[:] = [PAD_TEST_VX, PAD_TEST_VY, PAD_TEST_YAW]
                # ---- FREIN DE STATION + GARDIEN ESCALIER : cible envoyée à la rampe ----
                # cap yaw du pelvis (quat qpos[3:7], convention MuJoCo w,x,y,z) + vitesse en repère corps
                qw, qx, qy, qz = d.qpos[3], d.qpos[4], d.qpos[5], d.qpos[6]
                yaw = float(np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))
                vx_b = np.cos(yaw) * d.qvel[0] + np.sin(yaw) * d.qvel[1]    # yaw=0 -> vx_b = qvel[0]
                vy_b = -np.sin(yaw) * d.qvel[0] + np.cos(yaw) * d.qvel[1]   # yaw=0 -> vy_b = qvel[1]
                # hystérésis v2 : engagement si |cible|<0.05 sur les 3 axes ; désengagement si >0.12 sur un axe
                if not frein_on:
                    frein_actif = False
                elif not frein_actif_prev:
                    frein_actif = bool(np.all(np.abs(target_cmd) < 0.05))
                else:
                    frein_actif = not bool(np.any(np.abs(target_cmd) > 0.12))
                if frein_actif and not frein_actif_prev:
                    # ancre positionnelle capturée au front montant (avant toute correction)
                    a_x, a_y = float(d.qpos[0]), float(d.qpos[1])
                    yaw_a = yaw
                    last_frein_status = time.time()
                    print(f"[FREIN] actif — ancre=({a_x:.2f},{a_y:.2f}) "
                          f"pos=[{d.qpos[0]:+.2f},{d.qpos[1]:+.2f},{d.qpos[2]:+.2f}]", flush=True)
                elif not frein_actif and frein_actif_prev:
                    print(f"[FREIN] inactif pos=[{d.qpos[0]:+.2f},{d.qpos[1]:+.2f},{d.qpos[2]:+.2f}]", flush=True)
                frein_actif_prev = frein_actif
                if frein_actif:
                    # correction v2 (ancrage) : erreur e = pos - ancre projetée en repère corps
                    # (rotation monde->corps au yaw courant). Signe choisi STABILISANT : la loi
                    # -0.5*e converge vers l'ancre (avec Δ = ancre-pos littéral, -0.5*e divergerait).
                    dx = d.qpos[0] - a_x
                    dy = d.qpos[1] - a_y
                    e_x = np.cos(yaw) * dx + np.sin(yaw) * dy
                    e_y = -np.sin(yaw) * dx + np.cos(yaw) * dy
                    e_yaw = (yaw - yaw_a + np.pi) % (2.0 * np.pi) - np.pi   # écart de cap enroulé ±π
                    target_cmd[:] = [np.clip(-0.5 * e_x - 0.35 * vx_b, -0.15, 0.15),
                                     np.clip(-0.5 * e_y - 0.35 * vy_b, -0.15, 0.15),
                                     np.clip(-0.8 * e_yaw - 0.25 * d.qvel[5], -0.20, 0.20)]
                elif escalier_actif and gardien_mode == "normal" and not gardien_outrepasse and target_cmd[0] > cap_vx:
                    # gardien v3 : plafond vx dynamique (0.30 si H>=0.22, 0.60 sinon) sur la composante
                    # avant issue du pilote uniquement (jamais frein ni recul) — mode NORMAL seulement
                    target_cmd[0] = cap_vx
                    if not episode_cap_printed:
                        print(f"[GARDIEN] vx plafonné à {cap_vx:.2f} m/s (RB pour outrepasser) "
                              f"pos=[{d.qpos[0]:+.2f},{d.qpos[1]:+.2f},{d.qpos[2]:+.2f}]", flush=True)
                        episode_cap_printed = True
                if frein_actif and time.time() - last_frein_status > 5.0:
                    ecart = float(np.hypot(a_x - d.qpos[0], a_y - d.qpos[1]))
                    print(f"[FREIN] écart ancre = {ecart:.3f} m (v résiduelle vx_b={vx_b:+.3f} vy_b={vy_b:+.3f} m/s "
                          f"wz={d.qvel[5]:+.3f} rad/s) pos=[{d.qpos[0]:+.2f},{d.qpos[1]:+.2f},{d.qpos[2]:+.2f}]", flush=True)
                    last_frein_status = time.time()
                # bouton X (edge) : bascule le frein de station
                btn_x = pad.get_numbuttons() > BTN_FREIN and pad.get_button(BTN_FREIN)
                if btn_x and not prev_btn_x:
                    frein_on = not frein_on
                    print(f"[FREIN] {'ON' if frein_on else 'OFF'} (bouton X) "
                          f"pos=[{d.qpos[0]:+.2f},{d.qpos[1]:+.2f},{d.qpos[2]:+.2f}]", flush=True)
                prev_btn_x = btn_x
                # rampe : glissement borné de cmd vers la cible
                cmd[:] = slew_toward(cmd, target_cmd, RATE, control_dt)

                if obs_format == "mjlab_stair":
                    # === lane mjlab_stair (M2C) : obs 96 brutes + depth front_depth + ONNX récurrent ===
                    # contrat H : seul le yaw est clippé (±yaw_clip) — g1_stair_unitree_mujoco.py:466-475
                    cmd_s = stair_policy.target_to_command(cmd)
                    # rendu depth UNE fois par tick policy (50 Hz) AVANT l'inférence (skew 0 comme M1)
                    depth_z, miss_frac = stair_policy.render_depth_z(stair_renderer, d)
                    depth_t = stair_policy.preprocess_depth(depth_z)     # sdk2_depth_codec.py:340-367
                    obs96 = stair_policy.build_obs(d, cmd_s)              # g1_stair_unitree_mujoco.py:478-497
                    action = stair_policy.step(obs96, depth_t)            # policy_runtime.py:295-321
                    # cible articulaire : q_des = default_angles + action_scale * action,
                    # AUCUN clip d'action (contrat D) — g1_stair_unitree_mujoco.py:500-508
                    target_dof_pos = default_angles + np.asarray(action_scale, dtype=np.float32) * action
                    mjstair_ticks += 1
                    if time.time() - last_mjstair_log >= 5.0:
                        last_mjstair_log = time.time()
                        print(f"[MJSTAIR] t={counter * simulation_dt:6.1f}s z={d.qpos[2]:.3f} "
                              f"cmd=[{cmd_s[0]:+.2f},{cmd_s[1]:+.2f},{cmd_s[2]:+.2f}] "
                              f"max|action|={float(np.max(np.abs(action))):.3f} ticks={mjstair_ticks} "
                              f"depth_miss={miss_frac:.3f}", flush=True)
                elif obs_format == "rpl":
                    # === lane RPL + dispatch side OpenHomie (pas de côté vy uniquement) ===
                    # garde-fous identiques à controllers/locomotion.py : hystérésis
                    # |vy|, blend des cibles, reset_history à l'activation, watchdog.
                    cdt = simulation_dt * control_decimation
                    t_now = counter * simulation_dt
                    vy_min = float(config.get("side_vy_min", 0.08))
                    vx_max = float(config.get("side_vx_max", 0.15))  # pas de combiné vx+vy
                    if homie_lane is not None and abs(cmd[1]) > vy_min and abs(cmd[0]) <= vx_max:
                        if not side_on:
                            side_on = True
                            homie_lane.reset_history(d, cmd, base_height=float(config.get("default_cmd_height", 0.75)))
                            print(f"[SIDE] activation Homie (vy={cmd[1]:+.2f})", flush=True)
                        hold_until = t_now + float(config.get("side_hold_s", 0.4))
                    elif side_on and t_now >= hold_until and abs(cmd[1]) <= 0.5 * vy_min:
                        side_on = False
                        print("[SIDE] fin pas de côté -> RPL", flush=True)
                    blend_s = max(float(config.get("side_blend_s", 0.4)), 1e-3)
                    side_w = min(1.0, side_w + cdt / blend_s) if side_on else max(0.0, side_w - cdt / blend_s)

                    if side_w > 0.0:
                        qw, qx, qy, qz = d.qpos[3], d.qpos[4], d.qpos[5], d.qpos[6]
                        pitch = float(np.arcsin(np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0)))
                        roll = float(np.arctan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy)))
                        wd_z = float(config.get("side_watchdog_z", 0.66))
                        wd_rp = float(config.get("side_watchdog_rp", 0.35))
                        if d.qpos[2] < wd_z or abs(roll) > wd_rp or abs(pitch) > wd_rp:
                            cmd[1] = 0.0
                            target_cmd[1] = 0.0
                            side_on = False
                            print(f"[SIDE] watchdog z={d.qpos[2]:.3f} r={roll:+.2f} p={pitch:+.2f} -> vy coupé, RPL",
                                  flush=True)
                            target_dof_pos = rpl_lane.step(d, cmd)
                        else:
                            rpl_t = rpl_lane.step(d, cmd)  # RPL continue (vy forcé 0) pour le blend
                            homie_t = homie_lane.step(d, cmd, base_height=float(config.get("default_cmd_height", 0.75)))
                            target_dof_pos = (1.0 - side_w) * rpl_t + side_w * homie_t
                    else:
                        target_dof_pos = rpl_lane.step(d, cmd)
                    action = rpl_lane.last_action[0]
                    if counter % 50 == 0:
                        print(f"[RPL] t={counter * simulation_dt:6.1f}s z={d.qpos[2]:.3f} "
                              f"cmd=[{cmd[0]:+.2f},{cmd[1]:+.2f},{cmd[2]:+.2f}] stand={rpl_lane.stand_command:.0f} "
                              f"max|act|={float(np.max(np.abs(action))):.3f}", flush=True)
                else:
                    # create observation (lane motion = identique au deploy_mujoco.py officiel ;
                    # lane isaac = contrat Isaac Lab 48 obs brutes, voir CHANGEMENTS)
                    qj = d.qpos[7:7 + num_actions]
                    dqj = d.qvel[6:6 + num_actions]
                    quat = d.qpos[3:7]
                    omega = d.qvel[3:6]

                    if obs_format == "isaac":
                        # contrat Isaac (48 dims, BRUT : pas de phase, pas de scales) :
                        # [lin_vel_b(3), ang_vel_b(3), projected_gravity(3), cmd(3),
                        #  joint_pos_rel(12), joint_vel_rel(12), last_action(12)]
                        # qvel[0:3] = linéaire MONDE -> repère corps ; qvel[3:6] = angulaire CORPS (vérifié)
                        obs[:3] = quat_rotate_inverse(quat, d.qvel[0:3])
                        obs[3:6] = d.qvel[3:6]
                        obs[6:9] = get_gravity_orientation(quat)
                        obs[9:12] = cmd                                  # commandes BRUTES (pas de cmd_scale)
                        obs[12:24] = (d.qpos[7:] - default_angles)[PERM_OBS]
                        obs[24:36] = d.qvel[6:][PERM_OBS]
                        obs[36:48] = action                              # last_action = sortie policy précédente (repère train)
                    else:
                        qj = (qj - default_angles) * dof_pos_scale
                        dqj = dqj * dof_vel_scale
                        gravity_orientation = get_gravity_orientation(quat)
                        omega = omega * ang_vel_scale

                        period = 0.8
                        count = counter * simulation_dt
                        phase = count % period / period
                        sin_phase = np.sin(2 * np.pi * phase)
                        cos_phase = np.cos(2 * np.pi * phase)

                        obs[:3] = omega
                        obs[3:6] = gravity_orientation
                        obs[6:9] = cmd * cmd_scale
                        obs[9 : 9 + num_actions] = qj
                        obs[9 + num_actions : 9 + 2 * num_actions] = dqj
                        obs[9 + 2 * num_actions : 9 + 3 * num_actions] = action
                        obs[9 + 3 * num_actions : 9 + 3 * num_actions + 2] = np.array(
                            [sin_phase, cos_phase]
                        )
                    obs_tensor = torch.from_numpy(obs).unsqueeze(0)
                    # policy inference
                    action = policy(obs_tensor).detach().numpy().squeeze()
                    # transform action to target_dof_pos (lane isaac : action en repère train -> PERM_ACT)
                    if obs_format == "isaac":
                        target_dof_pos = action[PERM_ACT] * action_scale + default_angles
                    else:
                        target_dof_pos = action * action_scale + default_angles

                # ---- rendu caméra offscreen : 1 image tous les 5 pas de contrôle (10 Hz)
                if counter % (control_decimation * 5) == 0 and cam_renderer is not None:
                    try:
                        t_cam = time.time()
                        cam_renderer.update_scene(d, camera=cam_name)
                        rgb_frame = cam_renderer.render()        # RGB (réutilisé par la fenêtre stream)
                        cam_renderer.enable_depth_rendering()
                        depth_frame = cam_renderer.render()     # profondeur float32 (m)
                        cam_renderer.disable_depth_rendering()
                        cam_ms = (time.time() - t_cam) * 1000.0
                        if cam_ms > 20.0 and not cam_slow_warned:
                            print(f"[CAM] AVERTISSEMENT : rendu {cam_ms:.1f} ms > 20 ms (une seule fois)")
                            cam_slow_warned = True
                        # rognage horizontal anti auto-détection (bras ~0.45 m dans les bords) :
                        # AVANT d_min et AVANT les 3 tiers du gardien (tiers sur colonnes restantes)
                        w_full = depth_frame.shape[1]
                        x_crop = int(w_full * CAM_X_CROP)
                        depth_c = depth_frame[:, x_crop:w_full - x_crop] if x_crop > 0 else depth_frame
                        # ---- estimateur "obstacle/marche devant" v0 ----
                        # bande = lignes 360-420, tiers central des colonnes rognées ;
                        # d_min = min des valeurs retenues 0.55 < d < 5.0 (m) — 0.55 = seuil monde utile (anti auto-détection bras/jambes)
                        band = depth_c[360:420, depth_c.shape[1] // 3 : 2 * depth_c.shape[1] // 3]
                        valid = band[(band > 0.55) & (band < 5.0)]
                        if valid.size > 0:
                            d_min = float(valid.min())
                        # alerte au franchissement du seuil (pas en continu)
                        if d_min < 0.8 and not obstacle_alerted:
                            print(f"[CAM] OBSTACLE <0.8m (d_min={d_min:.2f} m)")
                            obstacle_alerted = True
                        elif d_min >= 0.8:
                            obstacle_alerted = False
                        # approche / dégagé : variation de d_min >= 0.3 m entre deux frames caméra
                        if not np.isnan(d_min) and not np.isnan(prev_d_min):
                            if prev_d_min - d_min >= 0.3:
                                print(f"[CAM] approche : d_min {prev_d_min:.2f}→{d_min:.2f} m "
                                      f"pos=[{d.qpos[0]:+.2f},{d.qpos[1]:+.2f}]", flush=True)
                            elif d_min - prev_d_min >= 0.3:
                                print(f"[CAM] dégagé : d_min={d_min:.2f} m "
                                      f"pos=[{d.qpos[0]:+.2f},{d.qpos[1]:+.2f}]", flush=True)
                        prev_d_min = d_min
                        # ---- gardien v3 : hauteur par référence d_flat, 3 tiers de colonnes, médiane 3 frames
                        if gardien_mode != "desactive":
                            z_cam = float(d.qpos[2]) + 0.474   # caméra à +0.474 m du pelvis, robot debout
                            w = depth_c.shape[1]              # tiers sur les colonnes restantes (après crop)
                            tiers = [(0, w // 3, "gauche"), (w // 3, 2 * w // 3, "devant"), (2 * w // 3, w, "droite")]
                            H_third = {}
                            dist_third = {}
                            for c0, c1, nom in tiers:
                                H_t = 0.0
                                dist_t = 0.0
                                for r in LIGNES_GARDIEN:
                                    if r not in d_flat:
                                        continue                 # ligne invalide à la calibration : sautée
                                    vals = depth_c[r, c0:c1]
                                    vals = vals[(vals > 0.05) & (vals < 8.0)]
                                    if vals.size == 0:
                                        continue                 # ligne invalide cette frame : sautée
                                    d_r = float(np.median(vals))
                                    d_ref = d_flat[r]
                                    H = z_cam * (1.0 - d_r / d_ref) if d_r < d_ref else 0.0
                                    dist = float(np.sqrt(max(d_ref * d_ref - z_cam * z_cam, 0.0)))
                                    if 0.3 <= dist <= 2.2 and H > H_t:
                                        H_t = H
                                        dist_t = dist
                                hist_tiers[nom].append(H_t)
                                if len(hist_tiers[nom]) > 3:
                                    hist_tiers[nom].pop(0)
                                H_third[nom] = float(np.median(hist_tiers[nom]))  # anti-bruit : médiane 3 frames
                                dist_third[nom] = dist_t
                            H_max = max(H_third.values())
                            dir_H = max(H_third, key=H_third.get)
                            esc_H_cm = int(round(H_max * 100))
                            esc_dir = dir_H
                            cap_vx = 0.30 if H_max >= 0.22 else 0.60   # plafond = max des 3 tiers
                            if H_max >= 0.10:
                                escalier_frames += 1
                                escalier_sans = 0
                            else:
                                escalier_sans += 1
                                escalier_frames = 0
                            if not escalier_actif and escalier_frames >= 2:
                                escalier_actif = True
                                episode_cap_printed = False
                                last_escalier_print = time.time()
                                print(f"[ESCALIER] dénivelé ≈ {int(H_max * 100)} cm à {dist_third[dir_H]:.1f} m ({dir_H}) — ralentir "
                                      f"pos=[{d.qpos[0]:+.2f},{d.qpos[1]:+.2f}]", flush=True)
                            elif escalier_actif and H_max >= 0.10 and time.time() - last_escalier_print > 3.0:
                                last_escalier_print = time.time()
                                print(f"[ESCALIER] dénivelé ≈ {int(H_max * 100)} cm à {dist_third[dir_H]:.1f} m ({dir_H}) — ralentir "
                                      f"pos=[{d.qpos[0]:+.2f},{d.qpos[1]:+.2f}]", flush=True)
                            if escalier_actif and escalier_sans >= 2:
                                escalier_actif = False
                                print(f"[ESCALIER] dégagé pos=[{d.qpos[0]:+.2f},{d.qpos[1]:+.2f}]", flush=True)
                        # ---- fenêtre stream G1-CAM : RGB + profondeur colorisée (frames déjà rendues)
                        if CAM_VIEW and cam_view_ok:
                            try:
                                import cv2
                                invalid = (depth_frame <= 0) | ~np.isfinite(depth_frame)
                                norm = np.clip(depth_frame / 5.0, 0.0, 1.0)   # normalisation 0-5 m
                                col = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
                                col[invalid] = 0                              # pixels invalides en noir
                                view = np.hstack([cv2.resize(rgb_frame, (480, 360)), cv2.resize(col, (480, 360))])
                                if not cam_win_created:
                                    cv2.namedWindow("G1-CAM", cv2.WINDOW_NORMAL)
                                    cam_win_created = True
                                cv2.imshow("G1-CAM", view)
                                cv2.waitKey(1)
                            except Exception as e:
                                cam_view_ok = False
                                print(f"[CAM] AVERTISSEMENT : fenêtre stream indisponible ({e}) — vue désactivée (voir PAD_CAM_VIEW).",
                                      flush=True)
                    except Exception as e:
                        print(f"[CAM] AVERTISSEMENT : rendu échoue ({e}) — caméra désactivée.")
                        cam_renderer = None

                # ---- prints événementiels (edge-triggered, jamais en continu) ----
                # manette : à chaque CHANGEMENT de direction du hat D-pad
                hat_now = pad.get_hat(0) if pad.get_numhats() > 0 else (0, 0)
                hat_label = {(0, 1): "haut", (0, -1): "bas", (1, 0): "droite", (-1, 0): "gauche"}.get(
                    hat_now, "relâché" if hat_now == (0, 0) else "autre")
                if hat_label != prev_hat_label:
                    print(f"[PAD] D-pad {hat_label} → target=[{target_cmd[0]:+.2f},{target_cmd[1]:+.2f},{target_cmd[2]:+.2f}]",
                          flush=True)
                    prev_hat_label = hat_label
                # manette : appui (edge, pas en continu) sur BTN_STOP
                btn_stop_now = (pad.get_numbuttons() > BTN_STOP and pad.get_button(BTN_STOP)) \
                    or pad.get_axis(AX_L2) > 0.5
                if btn_stop_now and not prev_btn_stop:
                    print(f"[PAD] A/L2 → arrêt doux pos=[{d.qpos[0]:+.2f},{d.qpos[1]:+.2f},{d.qpos[2]:+.2f}]", flush=True)
                prev_btn_stop = btn_stop_now
                # chute : z < 0.40, un seul print tant que z < 0.60 (flag ré-armé au-dessus) — PRIORITAIRE
                if d.qpos[2] < 0.40 and not chute_signalee:
                    print(f"[CHUTE] z={d.qpos[2]:.2f} m pos=[{d.qpos[0]:+.2f},{d.qpos[1]:+.2f},{d.qpos[2]:+.2f}] — LE ROBOT EST TOMBE",
                          flush=True)
                    chute_signalee = True
                elif d.qpos[2] > 0.60:
                    chute_signalee = False
                # dérive debout : target_cmd nul depuis > 2 s ET |v mesurée| > 0.15 m/s (répété au plus toutes les 5 s)
                if np.all(target_cmd == 0):
                    still_steps += 1
                else:
                    still_steps = 0
                v_meas = float(np.hypot(d.qvel[0], d.qvel[1]))
                if still_steps * control_dt > 2.0 and v_meas > 0.15 and time.time() - last_drift_print > 5.0:
                    print(f"[DÉRIVE] immobile commandé mais v=[{d.qvel[0]:+.2f},{d.qvel[1]:+.2f}] m/s (|v|={v_meas:.2f}) "
                          f"pos=[{d.qpos[0]:+.2f},{d.qpos[1]:+.2f},{d.qpos[2]:+.2f}] — freine avec le stick gauche",
                          flush=True)
                    last_drift_print = time.time()
                # rotation rapide près d'un obstacle (règle terrain) : au plus 1 print toutes les 3 s
                if abs(cmd[2]) > 1.0 and not np.isnan(d_min) and d_min < 2.0 and time.time() - last_rot_warn > 3.0:
                    print(f"[ATTENTION] rotation rapide wz={cmd[2]:+.2f} rad/s à {d_min:.2f} m d'un obstacle "
                          f"pos=[{d.qpos[0]:+.2f},{d.qpos[1]:+.2f},{d.qpos[2]:+.2f}]",
                          flush=True)
                    last_rot_warn = time.time()

                # bouton RB (edge) : bascule l'outrepasse du gardien escalier
                btn_rb = pad.get_numbuttons() > BTN_RB and pad.get_button(BTN_RB)
                if btn_rb and not prev_btn_rb:
                    gardien_outrepasse = not gardien_outrepasse
                    print(f"[GARDIEN] {'OUTREPASSÉ' if gardien_outrepasse else 'réarmé'} "
                          f"pos=[{d.qpos[0]:+.2f},{d.qpos[1]:+.2f},{d.qpos[2]:+.2f}]", flush=True)
                prev_btn_rb = btn_rb

                # mode test escalier : print par palier franchi (face de la marche n à x = STAIR_TEST_X0 + STAIR_TEST_DEPTH*n)
                if STAIR_TEST:
                    while stair_next <= len(STAIR_TEST_H) and d.qpos[0] > STAIR_TEST_X0 + STAIR_TEST_DEPTH * stair_next:
                        h_cm = STAIR_TEST_H[stair_next - 1] * 100
                        z_att = sum(STAIR_TEST_H[:stair_next]) + STAIR_TEST_Z0   # z attendu du dessus de la marche
                        print(f"[TEST-MARCHES] marche {stair_next} (h={h_cm:.1f} cm, z attendu ≈ {z_att:.2f}) franchie, "
                              f"x={d.qpos[0]:.2f}, z={d.qpos[2]:.2f}", flush=True)
                        stair_next += 1

                # log 1 Hz : cmd effective + cible (pour diagnostiquer le .log apres coup)
                if (counter // control_decimation) % 50 == 0:
                    print(
                        f"[SCRIPT] t={counter * simulation_dt:6.1f}s "
                        f"cmd=[{cmd[0]:+.2f},{cmd[1]:+.2f},{cmd[2]:+.2f}] "
                        f"target=[{target_cmd[0]:+.2f},{target_cmd[1]:+.2f},{target_cmd[2]:+.2f}] "
                        f"pos=[{d.qpos[0]:+.1f},{d.qpos[1]:+.1f},{d.qpos[2]:+.2f}] "
                        f"v=[{d.qvel[0]:+.2f},{d.qvel[1]:+.2f}] m/s wz={d.qvel[5]:+.2f} rad/s "
                        f"esc: H={esc_H_cm:+d} cm ({esc_dir}) "
                        f"cam: d_min={d_min:.2f} m",
                        flush=True,
                    )
                # M4A : log [AUTO] 1 Hz en automode PAD_STAIR_TEST (diagnostic domaine de commandes)
                if STAIR_TEST and (counter // control_decimation) % 50 == 0:
                    print(f"[AUTO] t={counter * simulation_dt:6.1f}s pos=[{d.qpos[0]:+.2f},{d.qpos[1]:+.2f}] "
                          f"yaw={yaw:+.2f} cmd=[{cmd[0]:+.2f},{cmd[1]:+.2f},{cmd[2]:+.2f}] "
                          f"v=[{d.qvel[0]:+.2f},{d.qvel[1]:+.2f}] wz={d.qvel[5]:+.2f} z={d.qpos[2]:.3f}",
                          flush=True)

            # Pick up changes to the physics state, apply perturbations, update options from GUI.
            viewer.sync()

            # Rudimentary time keeping, will drift relative to wall clock.
            time_until_next_step = m.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

    pygame.quit()
    if CAM_VIEW:
        try:
            import cv2
            cv2.destroyAllWindows()   # ferme proprement la fenêtre stream G1-CAM
        except Exception:
            pass
    print(f"[SCRIPT] Fini. Duree : {time.time() - start:.1f} s, {counter} pas de physique.")