# PORT_CONTRACT — Port de la policy « stair » parkour_mjlab dans deploy_mujoco

> Note (refactor 2026-11-29) : `deploy_mujoco_pad.py` et les scripts de test vivent
> désormais dans `dev/` ; le point d'entrée est `run_sim.py` à la racine de
> `deploy_mujoco/`. Les références ci-dessous à `deploy_mujoco_pad.py` sont
> historiques (elles désignent `dev/deploy_mujoco_pad.py`).

CHANGEMENTS
[2026-11-24] Création — Milestone 0 : contrat de port policy stair parkour_mjlab.
Source : https://github.com/yhx1203/parkour_mjlab commit 0e2cb60f4af9645ea9fc0a9645ae752129f80645 (Apache-2.0)

Conventions de citation : les chemins sont relatifs à `~/unitree/parkour_mjlab` (clone figé) sauf mention contraire ; `mon harness` = `~/unitree/unitree_rl_gym/deploy/deploy_mujoco`. Tous les fichiers sim2sim ont été lus en entier (3 352 lignes + assets), les imports non-stdlib ont été suivis (mjlab installé, `src/tasks/php/*`, `src/assets/robots/unitree_g1/*`), et le contrat ONNX a été vérifié à l'exécution avec onnxruntime 1.32.0 (env conda `mjlab`, Python 3.11.18).

---

## A. Source et artefacts

| Élément | Valeur | Source |
|---|---|---|
| Commit figé du clone | `0e2cb60f4af9645ea9fc0a9645ae752129f80645` (2026-10-21 10:14:41 +0800, « Add Apache-2.0 license for code and pretrained policies ») | `git rev-parse HEAD` dans `~/unitree/parkour_mjlab` |
| Policy stair | `logs/rsl_rl/g1_stair/stair_test/policy.onnx` — **5 933 057 octets** — **SHA256 `a063b8b4efb17cac2e233c31f13aa6afd92a3ddb9d91d485653b269a819926a3`** | `ls -la` + `sha256sum` (STOP règle 5a non déclenché : fichier présent) |
| run_path interne ONNX | `2026-07-20_10-13-13_stair__v1` | métadonnée ONNX `run_path` (inspectée via onnxruntime) |
| Autres checkpoints du repo | `logs/rsl_rl/g1_php_{locomotion,low_step,high_step,low_climb,high_climb}_teacher/model_20000.pt` (10 312 703 o chacun) ; `g1_php_student/model_23000.pt` (50 786 467 o) + `model_23000.onnx` (12 399 974 o) ; `go2_pie/policy.onnx` (2 628 706 o) + `model_8000.pt` (11 972 126 o) | `find logs -type f \( -name "*.onnx" -o -name "*.pt" \) -exec ls -la {} \;` |
| Licence | Apache-2.0 (code + poids dans `logs/`) | `LICENSE`, `logs/LICENSE`, README:232-238 |

## B. Modèle robot attendu par le serveur stair

| Élément | Valeur | Source |
|---|---|---|
| Scène chargée | `deploy/stair/sim2sim/assets/unitree_g1/scene_stair.xml` (défaut `--scene-file`) | `unitree_mujoco_stair_server.py:67-70` |
| XML robot inclus | `assets/unitree_g1/g1_29dof.xml` (G1 **29 DoF**, dérivé de unitree_mujoco commit c598f103… ) | `scene_stair.xml:2` ; `assets/unitree_g1/ASSET_SOURCE.md:5-8` |
| Formes modèle imposées | **nq=36, nv=35, nu=29** (free joint 7 qpos/6 dof + 29 hinges) | `unitree_mujoco_stair_server.py:389-394` |
| Free joint / base | `floating_base_joint` (type free) sur body `pelvis` pos `0 0 0.793` ; site `imu` à l'origine pelvis | `assets/unitree_g1/g1_29dof.xml:63,64,67` |
| Spawn | root qpos = (spawn_x, spawn_y, **0.8**, quat identité), `--spawn-z` défaut 0.8 ; qvel=0, ctrl=0 ; joints = G1_HOME | `unitree_mujoco_stair_server.py:500-513` (`def initialize_data`), `:1089` |
| DOF actionnés (29, ordre exact = ordre DDS = ordre modèle) | left_hip_pitch, left_hip_roll, left_hip_yaw, left_knee, left_ankle_pitch, left_ankle_roll, right_hip_pitch, right_hip_roll, right_hip_yaw, right_knee, right_ankle_pitch, right_ankle_roll, waist_yaw, waist_roll, waist_pitch, left_shoulder_pitch, left_shoulder_roll, left_shoulder_yaw, left_elbow, left_wrist_roll, left_wrist_pitch, left_wrist_yaw, right_shoulder_pitch, right_shoulder_roll, right_shoulder_yaw, right_elbow, right_wrist_roll, right_wrist_pitch, right_wrist_yaw (suffix `_joint`) | `sdk2_depth_codec.py:37-67` ; `policy_runtime.py:18-53` ; identité modèle↔DDS forcée par `g1_stair_unitree_mujoco.py:63-65` + `_validate_mapping:455-463` |
| Actionneurs | 29 `<motor>` à transmission joint directe, **gear=1, gainprm=1, dyntype NONE, gaintype FIXED, biastype NONE**, `ctrlrange` = ±effort (voir D) | `assets/unitree_g1/g1_29dof.xml:393-427` ; vérifié `unitree_mujoco_stair_server.py:440-466` |
| Pose par défaut / home (29, ordre ci-dessus) | [-0.1, 0, 0, 0.3, -0.2, 0] ×2 (jambes), [0, 0, 0] (waist), [0.35, 0.18, 0, 0.87, 0, 0, 0] (bras G), [0.35, -0.18, 0, 0.87, 0, 0, 0] (bras D) | `sdk2_depth_codec.py:96-104` (`G1_HOME`) = `policy_runtime.py:57-88` (`DEFAULT_JOINT_POS`) |
| Ranges des joints (rad) | ex. hip_pitch ±(-2.5307/2.8798), hip_roll G (-0.5236/2.9671) R inversé, hip_yaw ±2.7576, knee (-0.087267/2.8798), ankle_pitch (-0.87267/0.5236), ankle_roll ±0.2618, waist_yaw ±2.618, waist_roll/pitch ±0.52, shoulder_pitch (-3.0892/2.6704), elbow (-1.0472/2.0944), wrist ±1.97222 / ±1.61443 | `assets/unitree_g1/g1_29dof.xml:74-380` (attributs `range` de chaque joint) |
| Effort max par joint (Nm, = ctrlrange) | jambes [88, 139, 88, 139, 50, 50] ×2 ; waist [88, 50, 50] ; bras [25, 25, 25, 25, 25, 5, 5] ×2 | `assets/unitree_g1/g1_29dof.xml:393-427` (`ctrlrange`) = `sdk2_depth_codec.py:134-146` (`G1_EFFORT_LIMIT`) |
| Dynamique des joints | damping 0.05, armature 0.01, frictionloss 0.2 (wrist 0.1) | `assets/unitree_g1/g1_29dof.xml:5-20` (classes `*_motor`) |
| Contacts pieds | remplacés à la volée par **14 capsules** (7/pied) rayon 0.01, friction (0.6, 0.005, 0.0001), condim 3, priority 1, group 3 | `unitree_mujoco_stair_server.py:76-117` (`TRAINING_FOOT_*`) + `_install_training_foot_collisions:181-214` |
| Capteurs IMU utilisés | `imu_quat` (framequat site imu, 4), `imu_gyro` (gyro, 3), `imu_acc` (accelerometer, 3) | `assets/unitree_g1/g1_29dof.xml:520-522` ; adresses `unitree_mujoco_stair_server.py:482-485` |
| Caméra | **aucune dans le XML** ; le serveur ajoute `front_depth` sur `torso_link` (voir F) ; coque visuelle non-collidente `front_depth_camera_visual` déjà dans le XML | `unitree_mujoco_stair_server.py:366-379` ; `assets/unitree_g1/g1_29dof.xml:227-230` |
| Terrain scène | plan + escalier montant 6 marches (x=1.35→2.85, dessus 0.12→0.72 m, giron 0.30 m, hauteur marche 0.12 m), plateforme 0.72 m (x=3.35→6.25), escalier descendant (x=8.25→6.75) | `assets/unitree_g1/scene_stair.xml:20-21` |

## C. Fréquences

| Boucle | Fréquence | Source |
|---|---|---|
| Physique MuJoCo serveur | **200 Hz** (`PHYSICS_DT = 0.005`, `spec.option.timestep = 0.005`) | `unitree_mujoco_stair_server.py:55,383,396-397` |
| Publication LowState (rt/lowstate) | à chaque pas physique → **200 Hz** ; `tick` = ms de `mj_data.time` | `unitree_mujoco_stair_server.py:1036-1037`, `:682` |
| Rendu + publication depth (rt/camera/stair_depth) | **50 Hz** (`DEPTH_DECIMATION = 4`, `DEPTH_DT = 0.02`, publié si `(physics_steps+1) % 4 == 0`) | `unitree_mujoco_stair_server.py:56-57,1025-1030` |
| Policy ONNX (côté contrôleur) | **50 Hz** (`CONTROL_DT = 0.02`) ; la boucle attend chaque nouvelle trame depth (`wait_for_next_pair`) | `policy_runtime.py:14` ; `g1_stair_unitree_mujoco.py:627,642` + `wait_for_next_pair:247-294` |
| Envoi LowCmd SDK2 (rt/lowcmd) | **200 Hz** (`DEFAULT_LOWCMD_RATE_HZ = 200.0`, période `1/lowcmd_rate`) | `g1_stair_unitree_mujoco.py:57,408-436` |
| Transport DDS | domain 6, interface `lo` (défauts) ; domaine 0 interdit (robot réel) | `g1_stair_unitree_mujoco.py:55-56` ; `sdk2_depth_codec.py:150-167` (`validate_sim_transport`) |

## D. PD (gains, formule de couple, bornes)

| Élément | Valeur | Source |
|---|---|---|
| Formule exacte côté serveur | `control = tau_ff + kp*(q_des - q) + kd*(dq_des - dq)`, puis **`np.clip(control, actuator_ctrl_min, actuator_ctrl_max)`** | `unitree_mujoco_stair_server.py:865-890` (`_compute_control`) ; echo « Torque contract: tau + kp*(q_des-q) + kd*(dq_des-dq), clipped to each official actuator ctrlrange » `:1193-1194` |
| Ce que le client envoie | par moteur : `mode=1, q=target, dq=0.0, tau=0.0, kp=G1_KP[i], kd=G1_KD[i]` (+ CRC) | `g1_stair_unitree_mujoco.py:416-426` (`_publish_loop`) |
| Couple effectif avec ce client | `tau = clip(kp*(q_des - q) - kd*dq, -effort_i, +effort_i)` (car tau_ff=0, dq_des=0) | dérivé de `:878-881` + `:420-422` |
| Bornes du clip | `actuator_ctrlrange` du XML = **±G1_EFFORT_LIMIT** par joint (table B) ; le serveur avertit si écart (`:1196-1216`) | `unitree_mujoco_stair_server.py:887-890` ; `assets/unitree_g1/g1_29dof.xml:393-427` |
| Watchdog serveur | si aucune commande ou commande périmée (> `--watchdog-timeout` 0.1 s) : `control = G1_KP*(hold_q - q) - G1_KD*dq`, même clip | `unitree_mujoco_stair_server.py:875-876,1018-1024` ; timeout `:1092` |
| Cible articulaire | `q_des = DEFAULT_JOINT_POS + ACTION_SCALE * action` (29) ; **pas de clip de l'action** côté client (max\|a\| observé = 0.907 sur obs nulles) | `g1_stair_unitree_mujoco.py:500-508` (`_policy_target`) |

**kp par joint (ordre DDS, 29)** — `sdk2_depth_codec.py:106-118` (constantes moteur `:80-87`) :

| # | joint | kp | kd | moteur |
|---|---|---|---|---|
| 0 | left_hip_pitch | 40.17923863450712 | 2.557889775413375 | 7520_14 |
| 1 | left_hip_roll | 99.09842777666111 | 6.308801853496639 | 7520_22 |
| 2 | left_hip_yaw | 40.17923863450712 | 2.557889775413375 | 7520_14 |
| 3 | left_knee | 99.09842777666111 | 6.308801853496639 | 7520_22 |
| 4 | left_ankle_pitch | 28.50124619574858 (=2×14.25062309787429) | 1.814445686584846 (=2×0.907222843292423) | 2×5020 |
| 5 | left_ankle_roll | 28.50124619574858 | 1.814445686584846 | 2×5020 |
| 6-11 | right_hip_pitch … right_ankle_roll | idem 0-5 | idem | idem |
| 12 | waist_yaw | 40.17923863450712 | 2.557889775413375 | 7520_14 |
| 13 | waist_roll | 28.50124619574858 | 1.814445686584846 | 2×5020 |
| 14 | waist_pitch | 28.50124619574858 | 1.814445686584846 | 2×5020 |
| 15-19 | left_shoulder_pitch/roll/yaw, left_elbow, left_wrist_roll | 14.25062309787429 | 0.907222843292423 | 5020 |
| 20 | left_wrist_pitch | 16.77832748089279 | 1.06814150219 | 4010 |
| 21 | left_wrist_yaw | 16.77832748089279 | 1.06814150219 | 4010 |
| 22-28 | right_shoulder_pitch … right_wrist_yaw | idem 15-21 | idem | idem |

Valeurs de base : `_KP_5020=14.25062309787429, _KD_5020=0.907222843292423, _KP_7520_14=40.17923863450712, _KD_7520_14=2.557889775413375, _KP_7520_22=99.09842777666111, _KD_7520_22=6.308801853496639, _KP_4010=16.77832748089279, _KD_4010=1.06814150219` — `sdk2_depth_codec.py:80-87`.
**Provenance** : ces gains sont les `STIFFNESS_*`/`DAMPING_*` de `g1_constants.py` (kp = armature·(10·2π)², kd = 2·ζ·armature·(10·2π), ζ=2, armatures moteurs 5020/7520_14/7520_22/4010). Le fichier `src/assets/robots/unitree_g1/g1_constants.py` référencé en commentaire (`sdk2_depth_codec.py:78`) est **absent du clone à ce commit**, mais le fichier identique existe dans le paquet mjlab installé : `mjlab/asset_zoo/robots/unitree_g1/g1_constants.py:44-142` — **vérifié numériquement égal à 1e-15 près** (script de vérification exécuté dans l'env mjlab).

**ACTION_SCALE (29, ordre DDS)** — `policy_runtime.py:91-113` : jambes `[0.5475464629911068, 0.35066146637882434, 0.5475464629911068, 0.35066146637882434, 0.43857731392336724, 0.43857731392336724]` ×2 ; waist `[0.5475464629911068, 0.43857731392336724, 0.43857731392336724]` ; bras `[0.43857731392336724 ×5, 0.07450087032950714, 0.07450087032950714]` ×2.

## E. Observations (frame par frame)

Taille totale : **OBS_DIM = 96** float32 (`policy_runtime.py:55` = 3+3+3+29·3). Construction exacte (`g1_stair_unitree_mujoco.py:478-497`, `_observation`) :

| Slice | Contenu | Détail / frame | Source |
|---|---|---|---|
| [0:3] | `base_ang_vel` | gyroscope IMU **frame corps**, **brut (pas de scale)** ; quat wxyz normalisé, R = `_quat_to_rotation` | `g1_stair_unitree_mujoco.py:484-493` ; capteur `g1_29dof.xml:521` ; `_quat_to_rotation` `policy_runtime.py:323-347` |
| [3:6] | `projected_gravity` | `R.T @ (0,0,-1)` (gravité projetée dans le frame base) | `g1_stair_unitree_mujoco.py:484` |
| [6:9] | `command` = (cmd_x, cmd_y, yaw) | **brut, pas de cmd_scale** | `g1_stair_unitree_mujoco.py:466-475,486-487` |
| [9:38] | `joint_pos - DEFAULT_JOINT_POS` (29) | ordre modèle = DDS (`MODEL_TO_DDS_IDS` identité) | `g1_stair_unitree_mujoco.py:488-490` |
| [38:67] | `joint_vel` (29) | brut (dq) | `g1_stair_unitree_mujoco.py:491` |
| [67:96] | `actions` = dernière sortie policy | init à 0, reset si reset du temps sim | `g1_stair_unitree_mujoco.py:630,645` |

- Ordre confirmé par la métadonnée ONNX `observation_names = base_ang_vel,projected_gravity,command,joint_pos,joint_vel,actions` (`policy_runtime.py:262-275`, lu dans le binaire) — **cohérent, pas de contradiction (règle 5b OK)**.
- **Normalisation dans le graphe ONNX** (`obs_normalizer` Sub/Div, visible dans les noms de nœuds), pas en Python.
- **Pas d'historique d'obs côté client** (1 frame) ; la récurrence est interne au ONNX : état LSTM `estimator_h/c` (1,1,128) + GRU `recurrent_h` (1,1,256), remis à zéro par `reset()` (`policy_runtime.py:194-207,290-293`) ; reset aussi sur détection de reset du temps MuJoCo (`g1_stair_unitree_mujoco.py:636-639`).
- **Aucune perturbation/bruit ajoutée** dans le sim2sim (contrairement à l'entraînement php qui ajoute du bruit d'obs : `src/tasks/php/config/g1/student_env_cfg.py:60-64`).
- `joint_pos`/`joint_vel` reçus du serveur = qpos/qvel MuJoCo des 29 hinges, réordonnés DDS (`unitree_mujoco_stair_server.py:626-700`).

## F. Depth (caméra + transport + prétraitement)

| Élément | Valeur | Source |
|---|---|---|
| Résolution | **48 × 64** (H×W), rendu `mujoco.Renderer(height=48, width=64)`, depth only, geomgroups 0-2, ombres/réflexions off | `policy_runtime.py:15-16` ; `sdk2_depth_codec.py:23-24` ; `unitree_mujoco_stair_server.py:733-746` |
| fovy | **58.0° vertical** | `sdk2_depth_codec.py:25` ; caméra `fovy=DEPTH_FOVY_DEG` `unitree_mujoco_stair_server.py:374-379` |
| near / far | near render = **0.001 m** (`model.vis.map.znear = 0.001/extent`) ; far = `vis.map.zfar*extent` ; **miss** si depth ≤ 0, non fini, ou ≥ 0.99·far → forcé à **0.0** | `unitree_mujoco_stair_server.py:58-59,477,760-766` |
| Clip policy | **[0.05 m, 3.0 m]** (`DEPTH_MIN_M`, `DEPTH_MAX_M`) | `sdk2_depth_codec.py:26-27` |
| Pose caméra dans le corps | caméra `front_depth` sur `torso_link`, **pos (0.10, 0.0, 0.10)**, **quat wxyz (0.9396926, 0, -0.3420201, 0)** → axe optique (0.643, 0, -0.766), soit **pitch −50°** (avant-bas), fovy 58° | `unitree_mujoco_stair_server.py:60-61,374-379` ; validé `:326-345` |
| Transport SDK2 | topic `rt/camera/stair_depth`, `PointCloud2_` : height 48, width 64, **1 seul PointField `name="z", offset=0, datatype=7 (FLOAT32), count=1`**, `is_bigendian=False`, `point_step=4`, `row_step=256`, `data` = **12 288 octets = 3072 × float32 little-endian `<f4`, ordre C (ligne par ligne) de l'image z 48×64**, `is_dense=False`, `header.frame_id="stair_depth_optical"`, `header.stamp` = `mj_data.time` (s + ns) | `sdk2_depth_codec.py:16-19,29-34,220-262` (`encode_depth`) |
| Décodage bit à bit | `np.frombuffer(msg.data, dtype="<f4", count=3072).reshape(48, 64).astype(float32)` + contrôles stricts (height/width/point_step/row_step/field/len) | `sdk2_depth_codec.py:290-337` (`decode_depth`) |
| Prétraitement exact | z optique → **rayon euclidien** : `f = 0.5·48/tan(29°) ≈ 43.30 px` ; `px=(x+0.5−32)/f`, `py=(y+0.5−24)/f` ; `ray = z·sqrt(1+py²+px²)` ; miss (z==0) → 0.05 ; `clip(ray, 0.05, 3.0)/3.0` ; tenseur final **(1,1,48,64) float32** | `sdk2_depth_codec.py:340-367` (`preprocess_depth_z`) |
| Vérification numérique (exécutée) | 3.0 m → 1.0 ; miss → 1/60 ≈ 0.016667 ; scale rayon centre 1.00013, coin 1.35051 | script onnxruntime/preprocess exécuté dans env mjlab |

## G. Entrées/sorties ONNX (vérifiées à l'exécution, onnxruntime 1.32.0, CPUExecutionProvider)

| Nom | Shape | dtype | Rôle | Source code |
|---|---|---|---|---|
| IN `obs` | [1, 96] | tensor(float) | obs proprio (section E) | `policy_runtime.py:195` |
| IN `depth` | [1, 1, 48, 64] | tensor(float) | depth prétraitée (section F) | `policy_runtime.py:196` |
| IN `estimator_h_in` | [1, 1, 128] | tensor(float) | état LSTM estimateur | `policy_runtime.py:197` |
| IN `estimator_c_in` | [1, 1, 128] | tensor(float) | cellule LSTM estimateur | `policy_runtime.py:198` |
| IN `recurrent_h_in` | [1, 1, 256] | tensor(float) | état GRU récurrent | `policy_runtime.py:199` |
| OUT `actions` | [1, 29] | tensor(float) | action policy | `policy_runtime.py:202` |
| OUT `estimator_h_out` | [1, 1, 128] | tensor(float) | | `policy_runtime.py:203` |
| OUT `estimator_c_out` | [1, 1, 128] | tensor(float) | | `policy_runtime.py:204` |
| OUT `recurrent_h_out` | [1, 1, 256] | tensor(float) | | `policy_runtime.py:205` |

- Contrat imposé au chargement (`_validate_contract`, shapes + métadonnées joint_names/observation_names/default_joint_pos/action_scale) : `policy_runtime.py:236-288` — **exécuté avec succès contre le vrai policy.onnx** (aucune exception → pas de contradiction).
- Réseau : acteur seul côté sortie, mais **récurrent** : `obs_normalizer` (Sub/Div) + `depth_encoder` (Conv2d/Elu ×N + LayerNorm `depth_token_norm` + `depth_compressor`) + estimateur LSTM 128 + GRU 256 (noms de nœuds lus dans le graphe ONNX).
- Moteur d'inférence : **onnxruntime**, provider `CPUExecutionProvider` seul par défaut (`--provider` défaut `cpu`) ; `cuda`/`auto` → CUDA+CPU si dispo | `policy_runtime.py:212-222` ; arg CLI `g1_stair_unitree_mujoco.py:688`.
- Inférence : `session.run(["actions","estimator_h_out","estimator_c_out","recurrent_h_out"], {...})`, états réinjectés à chaque appel, reset à zéro | `policy_runtime.py:295-321,290-293`.
- Métadonnées ONNX : `run_path=2026-07-20_10-13-13_stair__v1`, `command_names=twist`, `joint_names` (29), `observation_names`, `default_joint_pos`, `action_scale`, `joint_stiffness`, `joint_damping` — **arrondies à 3 décimales** (ex. 40.179) : **ne pas utiliser pour le contrôle** (commentaire `sdk2_depth_codec.py:77-79` ; utiliser les constantes exactes de la section D).

## H. Commandes

| Élément | Valeur | Source |
|---|---|---|
| Vecteur commande | `(cmd_x, cmd_y, yaw)` : cmd_x = vitesse **avant** (m/s, frame base), cmd_y = **latérale** (m/s), yaw = vitesse de rotation (rad/s) | `g1_stair_unitree_mujoco.py:466-475` |
| heading_hold (défaut **True**) | `yaw = clip(heading_kp · wrap_pi(heading_target − heading), −0.8, +0.8)` avec `heading_kp=1.2`, `heading_target=0.0` ; heading = `atan2(R[1,0], R[0,0])` | `g1_stair_unitree_mujoco.py:468-472,693-696` |
| Sans heading_hold | `yaw = clip(cmd_yaw, ±0.8)` | `g1_stair_unitree_mujoco.py:473-474` |
| Defaults CLI | `--cmd-x 0.5`, `--cmd-y 0.0`, `--cmd-yaw 0.0` ; le README documente `--cmd-x 0.6` pour la démo stair | `g1_stair_unitree_mujoco.py:689-691` ; `README.md:204-211` |
| Bornes | yaw clipé à **±0.8 rad/s** ; **pas de clip sur cmd_x/cmd_y** côté contrôleur | `g1_stair_unitree_mujoco.py:470-474` |
| Signe | +x = avant du robot (heading du base) | `g1_stair_unitree_mujoco.py:468` |

## I. Pont vers mon harness (`deploy_mujoco_pad.py`) — écarts connus

| Aspect | Contrat stair (parkour_mjlab) | Mon harness actuel | Sources |
|---|---|---|---|
| DOF actionnés | **29** (jambes+waist+bras), nq=36/nv=35 | **12** (jambes seules), nq=19/nv=18 | `unitree_mujoco_stair_server.py:389` vs `configs/g1_stairs.yaml` (`num_actions: 12`) + `resources/robots/g1_description/g1_12dof.xml:42` (free) + 12 hinges |
| XML robot / scène | `g1_29dof.xml` + `scene_stair.xml` (escalier généré 0.12 m/marche) | `g1_12dof.xml`/`g1_12dof_cam.xml` + `g1_stairs_scene.xml` | `unitree_mujoco_stair_server.py:67-70` vs `configs/g1_stairs.yaml` (`xml_path`) |
| kp/kd | 29 valeurs hétérogènes (section D, ex. knee 99.1/6.31) | `[100,100,100,150,40,40]×2` / `[2,2,2,4,2,2]×2` | `sdk2_depth_codec.py:106-131` vs `configs/g1_stairs.yaml` (`kps`,`kds`) |
| Clip du couple | **clip ±ctrlrange XML** (±effort) | **aucun clip** : `d.ctrl[:] = tau` direct | `unitree_mujoco_stair_server.py:887-890` vs `deploy_mujoco_pad.py:411-412` |
| action → cible | `q_des = default_29 + ACTION_SCALE_29 ⊙ a` (échelle par joint 0.0745–0.5475) | `target = action · 0.25 + default_angles_12` | `g1_stair_unitree_mujoco.py:500-508` vs `deploy_mujoco_pad.py:534-536`, `configs/g1_stairs.yaml` (`action_scale`) |
| Pose par défaut | 29 valeurs (les 12 premières = nos 12 jambes) | 12 valeurs identiques en tête | `policy_runtime.py:57-88` vs `configs/g1_stairs.yaml` (`default_angles`) |
| Obs policy | **96** brut : ang_vel(3) brut, proj_grav(3), cmd(3) **brut**, (q−def)(29), dq(29) brut, last_action(29) + normalisation **dans le ONNX** + récurrence LSTM/GRU | 47 « motion » (scales : ang_vel×0.25, q×1.0, dq×0.05, cmd×[2,2,0.25], + sin/cos phase) ou 48 « isaac » brut avec lin_vel_b(3) en plus | `g1_stair_unitree_mujoco.py:478-497` vs `deploy_mujoco_pad.py:496-527`, `configs/g1_stairs.yaml` |
| Policy | ONNX récurrent 50 Hz **avec depth** (acteur+estimateur+LSTM/GRU) | torch JIT 12 DOF, 50 Hz, **sans depth** (motion.pt / model_14250) | `policy_runtime.py:194-207` vs `configs/g1_stairs.yaml` (`policy_path`) |
| dt sim / décimation | 0.005 s, depth tous les 4 pas (50 Hz) | 0.002 s × 10 = 50 Hz contrôle ; caméra rendue à 10 Hz | `unitree_mujoco_stair_server.py:55-57` vs `configs/g1_stairs.yaml` (`simulation_dt`,`control_decimation`), `deploy_mujoco_pad.py:230,540` |
| Caméra depth | `front_depth` **48×64, fovy 58°, pitch −50°**, pos torso (0.10, 0, 0.10), prétraitement rayon-euclidien clip [0.05,3]/3.0 | `d435i_rgb` **640×480, fovy 43°, pitch ≈ −42.5°** (quat 0.91496 0 −0.40354 0), pos pelvis (0.05366, 0.01753, 0.47387), depth normalisée /5.0 → [0,1], crop/garde-fous maison | `unitree_mujoco_stair_server.py:60-61,374-379`, `sdk2_depth_codec.py:355-367` vs `resources/robots/g1_description/g1_12dof_cam.xml:53`, `deploy_mujoco_pad.py:25,636` |
| Capteurs base | quat IMU (site `imu` pelvis) + gyro site | qpos[3:7] (quat) + qvel[3:6] (gyro corps) | `g1_29dof.xml:64,520-521` vs `deploy_mujoco_pad.py:503-504` |
| Transport commande | DDS SDK2 `rt/lowcmd` 200 Hz, domain 6/lo, CRC | boucle interne directe, ctrl à chaque `mj_step` | `g1_stair_unitree_mujoco.py:55-57,408-436` vs `deploy_mujoco_pad.py:411-413` |

## J. Constat STOP (règles 5a/5b/5c) et points INTROUVABLE

| Règle | Résultat |
|---|---|
| 5a — `policy.onnx` absent ? | **NON** : présent, 5 933 057 o, sha256 section A. Pas de STOP. |
| 5b — contrat obs autofactoré/contradit ? | **NON** : `StairOnnxPolicy._validate_contract()` exécuté contre le vrai ONNX dans l'env mjlab → OK (shapes + joint_names + observation_names + default_joint_pos + action_scale). Le code d'entraînement `g1_stair` est **absent du repo à ce commit** (roadmap README: « Release the G1 Goal Stair code » non cochée, `README.md:227-237`) : la contre-vérification s'appuie sur les métadonnées ONNX + la validation câblée, cohérentes. Le seul code d'entraînement perceptif publié (php student, `src/tasks/php/`) a un contrat depth/obs **différent** (caméra 106×60 → crop → 58×87, fovy ≈ 58.6°, pos (0.01,0.01,0.44) pitch 27°, normalisation (d−0.3)/2.7−0.5, historique 6 trames lag 3-4 — `src/tasks/php/mdp/depth.py:9-151`, `config/g1/student_env_cfg.py:96-110`) : c'est une policy distincte (g1_php_student), **pas une contradiction** du contrat stair. |
| 5c — `pip install -e .` en échec ? | **NON** : `PIP_EXIT=0`, « Successfully installed … parkour_mjlab-0.1.0 mjlab-1.2.0 mujoco-3.5.0 mujoco-warp-3.5.0 onnxruntime-1.32.0 torch-2.15.0 … » (log `/home/daniel/pip_install_mjlab.log`, 486 lignes). |
| INTROUVABLE | `src/assets/robots/unitree_g1/g1_constants.py` (commentaire `sdk2_depth_codec.py:78`) et `src/assets/robots/unitree_g1/xmls/g1.xml` (commentaire `unitree_mujoco_stair_server.py:73`) **absents du clone** à ce commit. **Résolu** : fichiers identiques dans le paquet mjlab installé (`mjlab/asset_zoo/robots/unitree_g1/g1_constants.py`, `…/xmls/g1.xml`) ; gains vérifiés égaux à 1e-15. Plus proche candidat dans le repo : `src/assets/robots/unitree_g1/g1_sphere_hand_constants.py`. |
| Piège noté | Métadonnées ONNX `joint_stiffness`/`joint_damping`/`action_scale`/`default_joint_pos` **arrondies à 3 décimales** → ne pas utiliser pour le contrôle ; utiliser `sdk2_depth_codec.py:80-146` / `policy_runtime.py:57-113` (commentaire `sdk2_depth_codec.py:77-79`). |
| Installations milestone 0 | env conda `mjlab` Python 3.11.18 OK ; 5 paquets apt déjà `install ok installed` (dpkg) ; `pip install -e .` parkour_mjlab OK ; `unitree_sdk2py-1.0.1` OK après `conda install -c conda-forge cyclonedds=0.10.5` + `CYCLONEDDS_HOME=$CONDA_PREFIX pip install -e .` (chemin documenté par le README de unitree_sdk2_python, erreur « Could not locate cyclonedds »). `~/unitree_env` non touché ; aucun fichier de `unitree_rl_gym` modifié hors ce contrat ; aucun commit dans le clone. |
