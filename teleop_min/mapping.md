# PROVENANCE (mission M-PACK) : copié depuis rpl_deploy @ c07d5fa20b9e15a7a5c08fcc9efc299bfda71ef4 — deploy/deploy_real/mapping.md. inchangé.
# mapping.md — G1 EDU 29 DDL : correspondance nom ↔ id moteur ↔ côté

CHANGEMENTS (M1.7) : fichier 100 % nouveau, créé dans `deploy/deploy_real/`. Aucune source
existante modifiée. Toutes les valeurs ci-dessous sont copiées telles quelles de sources
officielles citées ligne par ligne — aucune valeur inventée.

## Sources

- **S1** — SDK officiel `unitree_sdk2_python` (GitHub `unitreerobotics/unitree_sdk2_python`,
  installé dans le venv en v1.0.1), exemple `example/g1/low_level/g1_low_level_example.py`
  (référence officielle « ankle swing » G1, citée par la doc Unitree
  https://support.unitree.com/home/en/G1_developer) : classe `G1JointIndex` (ids moteurs 0–28),
  `G1_NUM_MOTOR = 29`, `Mode.PR = 0` / `Mode.AB = 1`, `motor_cmd[i].mode = 1` (Enable),
  champs `LowCmd_` = `mode_pr, mode_machine, motor_cmd[29], reserve, crc`, topics
  `rt/lowcmd` / `rt/lowstate`, type `unitree_hg`.
- **S2** — Configs du repo : `deploy/deploy_real/configs/g1.yaml` (copie officielle SDK :
  `msg_type: "hg"`, `lowcmd_topic: "rt/lowcmd"`, `lowstate_topic: "rt/lowstate"`,
  `leg_joint2motor_idx: [0..11]`, `arm_waist_joint2motor_idx: [12..28]`).
- **S3** — Contrat 29 DDL du harness sim : `deploy/deploy_mujoco/rpl_lane.py::BODY_JOINT_NAMES`
  (ordre XML du modèle G1 29dof, vérifié identique à l'ordre `dof_names` du contrat) et
  `deploy/deploy_mujoco/homie_lane.py` (HOMIE27_IDX29 = 29 DDL sans waist_roll/pitch).
- **S4** — Doc Unitree « Joint Motor Sequence » (page G1_developer) : ordre des moteurs identique
  à `G1JointIndex` (S1).

## Tableau des 29 joints (ordre moteur = ordre contrat = ordre XML 29dof)

| # | nom joint (XML / contrat) | id moteur | côté / groupe | sources |
|---|---------------------------|-----------|----------------|---------|
| 0 | left_hip_pitch_joint | 0 | jambe G | S1, S2, S3 |
| 1 | left_hip_roll_joint | 1 | jambe G | S1, S2, S3 |
| 2 | left_hip_yaw_joint | 2 | jambe G | S1, S2, S3 |
| 3 | left_knee_joint | 3 | jambe G | S1, S2, S3 |
| 4 | left_ankle_pitch_joint | 4 | jambe G | S1, S2, S3 |
| 5 | left_ankle_roll_joint | 5 | jambe G | S1, S2, S3 |
| 6 | right_hip_pitch_joint | 6 | jambe D | S1, S2, S3 |
| 7 | right_hip_roll_joint | 7 | jambe D | S1, S2, S3 |
| 8 | right_hip_yaw_joint | 8 | jambe D | S1, S2, S3 |
| 9 | right_knee_joint | 9 | jambe D | S1, S2, S3 |
| 10 | right_ankle_pitch_joint | 10 | jambe D | S1, S2, S3 |
| 11 | right_ankle_roll_joint | 11 | jambe D | S1, S2, S3 |
| 12 | waist_yaw_joint | 12 | taille | S1, S2, S3 |
| 13 | waist_roll_joint | 13 | taille | S1, S2, S3 |
| 14 | waist_pitch_joint | 14 | taille | S1, S2, S3 |
| 15 | left_shoulder_pitch_joint | 15 | bras G | S1, S2, S3 |
| 16 | left_shoulder_roll_joint | 16 | bras G | S1, S2, S3 |
| 17 | left_shoulder_yaw_joint | 17 | bras G | S1, S2, S3 |
| 18 | left_elbow_joint | 18 | bras G | S1, S2, S3 |
| 19 | left_wrist_roll_joint | 19 | bras G | S1, S2, S3 |
| 20 | left_wrist_pitch_joint | 20 | bras G | S1, S2, S3 |
| 21 | left_wrist_yaw_joint | 21 | bras G | S1, S2, S3 |
| 22 | right_shoulder_pitch_joint | 22 | bras D | S1, S2, S3 |
| 23 | right_shoulder_roll_joint | 23 | bras D | S1, S2, S3 |
| 24 | right_shoulder_yaw_joint | 24 | bras D | S1, S2, S3 |
| 25 | right_elbow_joint | 25 | bras D | S1, S2, S3 |
| 26 | right_wrist_roll_joint | 26 | bras D | S1, S2, S3 |
| 27 | right_wrist_pitch_joint | 27 | bras D | S1, S2, S3 |
| 28 | right_wrist_yaw_joint | 28 | bras D | S1, S2, S3 |

Vérification croisée effectuée le jour de la rédaction (script exécuté dans le venv) :
`njnt=30`, ordre XML de `scene/rpl_terrain_29dof.xml` == `BODY_JOINT_NAMES` (S3) == ordre
`G1JointIndex` (S1) == `leg_joint2motor_idx + arm_waist_joint2motor_idx` (S2). **Aucune
incohérence** entre le repo et la doc officielle.

## Constantes lowlevel (toutes sourcées, aucune inventée)

| constante | valeur | source |
|-----------|--------|--------|
| `G1_NUM_MOTOR` | 29 | S1 (`g1_low_level_example.py`) |
| topics | `rt/lowcmd`, `rt/lowstate` | S1, S2 |
| type de message | `unitree_hg` (`LowCmd_` / `LowState_`) | S1, S2 (`msg_type: "hg"`) |
| `mode_pr` | `Mode.PR = 0` (Series Control Pitch/Roll) ; `Mode.AB = 1` | S1 |
| `motor_cmd[i].mode` | `1` = Enable, `0` = Disable | S1 |
| champs moteur | `q, dq, tau, kp, kd, mode` (+ `reserve`) | S1 (idl `unitree_hg/msg/dds_/_MotorCmd_`) |
| `crc` | `CRC().Crc(low_cmd)` avant chaque `Write` | S1 (`unitree_sdk2py.utils.crc.CRC`) |
| `mode_machine` | lu depuis `low_state.mode_machine`, recopié dans chaque cmd | S1 |
| PC robot | 192.168.123.99/24, `ChannelFactoryInitialize(0, <iface vers robot>)` | S1 (`__main__` de l'exemple) |
| gains kp/kd appliqués | ceux de la lane homie du repo (`HOMIE_KP29`/`HOMIE_KD29`, issus des
  `kps/kds` de `configs/homie_lane_43dof.yaml` = OpenHomie g1.yaml) — la policy ONNX a été
  entraînée avec ces gains | S3 + config repo |
| pose par défaut | `STAND` de `rpl_lane.py` = `default_angles` de la config homie | S3 + config repo |

Note G1 29dof « waist locked » : S1 marque WaistRoll/Pitch (13/14) « INVALID for g1 23dof/29dof
with waist locked » — sur le G1 EDU 29dof du hackathon les 3 moteurs de taille sont bien
présents (S2/S3 listent 12..28) ; le runtime pilote les 12 jambes et TIENT les 17 moteurs
restants (taille + bras) en PD sur la pose par défaut, conformément au contrat homie.
