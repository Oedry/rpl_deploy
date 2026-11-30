# M4 — Référence actionneurs (Phase 0, mesurée)

Valeurs lues dans MuJoCo 3.17.0 depuis `g1_scan:m2` (script d'extraction :
`mj_id2name(mjOBJ_ACTUATOR)` + `actuator_trnid` + `actuator_ctrlrange`).
Source XML : `deploy/deploy_mujoco/scene/g1_29dof_freebase_local.xml` et
`g1_43dof_freebase_local.xml` (jamais modifiés).

## 1. G1 29 DOF — `g1_29dof_freebase_local.xml` (nu=35, njnt=30)

### Actionneurs de base libre — NE JAMAIS ÉCRIRE (indices ctrl 0–5)

| idx ctrl | nom | joint | gear | ctrlrange |
|---|---|---|---|---|
| 0 | `fx` | floating_base_joint | (1,0,0,0,0,0) | **non borné** |
| 1 | `fy` | floating_base_joint | (0,1,0,0,0,0) | **non borné** |
| 2 | `fz` | floating_base_joint | (0,0,1,0,0,0) | **non borné** |
| 3 | `tx` | floating_base_joint | (0,0,0,1,0,0) | **non borné** |
| 4 | `ty` | floating_base_joint | (0,0,0,0,1,0) | **non borné** |
| 5 | `tz` | floating_base_joint | (0,0,0,0,0,1) | **non borné** |

Ces six actionneurs appliquent une force/couple **direct** sur la base flottante,
sans limite. Y écrire un torque articulaire (±88 N·m) projette le robot : c'est
la cause n°1 des chutes (voir `REPORT_STABILITY_INVESTIGATION.md` §1, chute
mesurée à t = 0.36 s).

### Actionneurs corporels (indices ctrl 6–34, trntype = 0 = mjTRN_JOINT)

| idx ctrl | actionneur | joint | ctrlrange |
|---|---|---|---|
| 6 | left_hip_pitch | left_hip_pitch_joint | ±88 |
| 7 | left_hip_roll | left_hip_roll_joint | ±88 |
| 8 | left_hip_yaw | left_hip_yaw_joint | ±88 |
| 9 | left_knee | left_knee_joint | ±139 |
| 10 | left_ankle_pitch | left_ankle_pitch_joint | ±50 |
| 11 | left_ankle_roll | left_ankle_roll_joint | ±50 |
| 12 | right_hip_pitch | right_hip_pitch_joint | ±88 |
| 13 | right_hip_roll | right_hip_roll_joint | ±88 |
| 14 | right_hip_yaw | right_hip_yaw_joint | ±88 |
| 15 | right_knee | right_knee_joint | ±139 |
| 16 | right_ankle_pitch | right_ankle_pitch_joint | ±50 |
| 17 | right_ankle_roll | right_ankle_roll_joint | ±50 |
| 18 | waist_yaw | waist_yaw_joint | ±88 |
| 19 | waist_roll | waist_roll_joint | ±50 |
| 20 | waist_pitch | waist_pitch_joint | ±50 |
| 21–27 | left_shoulder_pitch/roll/yaw, left_elbow, left_wrist_roll/pitch/yaw | left_*_joint | ±25, ±25, ±25, ±25, ±25, ±5, ±5 |
| 28–34 | right_shoulder_pitch/roll/yaw, right_elbow, right_wrist_roll/pitch/yaw | right_*_joint | ±25, ±25, ±25, ±25, ±25, ±5, ±5 |

L'ordre des 29 joints du contrat (`rpl_lane.BODY_JOINT_NAMES`) correspond ici à
l'ordre XML ; mais le mapping est construit **par nom** (jamais par position).

## 2. G1 43 DOF — `g1_43dof_freebase_local.xml` (nu=49, njnt=44)

- Indices 0–5 : mêmes six actionneurs de base libre (identiques).
- Indices 6–34 : les mêmes 29 actionneurs corporels, mêmes noms, même ordre.
- Indices 35–48 : **14 actionneurs de main Dex3-1** (`*_hand_*_joint`,
  ctrlrange ±1 / ±2, joints intercalés dans l'ordre XML).

Comportement de la politique sur le 43 DOF : les 29 sorties couvrent les 29
joints corporels (mapping par nom). Les actionneurs de main ne sont **pas**
pilotés par cette politique : ils restent gérés par le module `hands`
(`run_sim.py`, servos positionnels via `arbiter.hand_targets`). En
`--only locomotion` sans module mains, ils conservent le comportement existant
(ctrl écrit par la boucle `hand_actuators` avec les cibles par défaut de
l'arbiter). Aucune sortie politique n'est détournée vers eux.

## 3. Règles de mapping (implémentées dans `deploy/deploy_mujoco/rpl_actuators.py`)

1. Chaque sortie de la politique est identifiée par le **nom** de joint du
   contrat RPL (`BODY_JOINT_NAMES`, 29 noms).
2. L'actionneur est trouvé via `actuator_trnid[a,0] == joint_id` **et**
   `actuator_trntype[a] == mjTRN_JOINT` (transmission articulaire réelle).
3. Aucune dépendance à `njnt`, à un ordre supposé ou à une tranche `ctrl[:N]`.
4. Joint absent du modèle → **erreur explicite** au démarrage (liste des noms).
5. Aucun actionneur → **erreur explicite**. Deux actionneurs sur un même joint
   → **erreur explicite** (ambiguïté).
6. Protection base libre : un actionneur ciblant un joint `mjJNT_FREE` n'est
   jamais retenu ; la fonction expose leurs indices (`base_actuator_ids`) et
   le code appelant doit les laisser à zéro.
7. L'écriture se fait uniquement aux indices retenus ; les indices de ctrl non
   mappés restent à zéro.

## 4. Vérification appliquée après écriture (test, pas supposition)

`d.ctrl[0:6] == 0` (base libre), `d.ctrl[6:35] == tau` (29 DOF), et sur le
43 DOF `d.ctrl[35:49]` non écrit par la politique. Voir
`integration/ros2/test_m4_mapping.py`.
