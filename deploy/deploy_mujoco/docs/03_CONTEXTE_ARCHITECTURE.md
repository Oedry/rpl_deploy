# 03 — Contexte, architecture et choix de conception

Document de référence permettant de comprendre l'organisation du code, les flux de données et les choix techniques du projet.

## 1. Objectif du projet
Le projet réalise le déploiement **sim2sim dans MuJoCo** d'une politique de locomotion bipède par apprentissage par renforcement (**RPL / Holosoma**) sur le robot humanoïde **Unitree G1 (43 degrés de liberté)**, couplée à un système de **téléopération du haut du corps** en temps réel :
- **Locomotion et équilibre :** pilotés à la manette et stabilisés par un réseau de neurones ONNX (29 DDL du corps).
- **Bras (épaules et coudes) :** pilotés par webcam via MediaPipe dans un plan parallèle au torse.
- **Mains (poignets et doigts Dex3-1) :** pilotées par un capteur infrarouge Ultraleap / Leap Motion via ROS 2.
- **Environnement :** station de métro interactive (`rico_scene`) intégrant des objets physiques manipulables (`<freejoint>`).

## 2. Rôle détaillé des fichiers (`deploy/deploy_mujoco/`)

| Fichier / Dossier | Rôle et responsabilité |
|---|---|
| `run_sim.py` | **Orchestrateur principal.** Charge la scène MuJoCo et la configuration YAML, instancie `JointArbiter` et les contrôleurs (`LocomotionController`, `ManipBrasController`, `HandsLeapController`), gère la bascule temporisée de 3 s sur la touche `B`, exécute la boucle physique à 500 Hz (`pd_control`) et appelle les contrôleurs à 50 Hz. |
| `arbiter.py` | **`JointArbiter`.** Fusionne sans conflit les consignes des trois modules dans `body_target` (29 DDL corps) et `hand_targets` (14 DDL doigts) selon l'état du verrou `lock_arms_for_manip`. |
| `rpl_lane.py` | **`RplLane`.** Encapsule l'inférence ONNX de la politique RPL, construit les tenseurs d'observation proprioceptive et de caméras de profondeur, applique le masque des bras (`mask_arms_obs`), gère le verrou `crouch ≠ walk` et initialise la pose du robot au spawn (`spawn()`). |
| `controllers/locomotion.py` | **`LocomotionController`.** Lit les axes/boutons de la manette Xbox (`pygame`), gère le frein de station, le gardien d'obstacles via caméra tête, la hauteur d'accroupissement (`cmd_height`) et appelle `RplLane.step()`. |
| `controllers/manip_bras.py` | **`ManipBrasController`.** Souscrit aux topics ROS 2 `/arm_pose/{left,right}/joints`, verrouille `shoulder_roll` et `shoulder_yaw` pour garder les bras parallèles au torse, synchronise la posture initiale via `sync_from_qpos()` et limite la vitesse articulaire (`1,8 rad/s`). |
| `controllers/hands_leap.py` | **`HandsLeapController`.** Souscrit aux topics `/leap_motion/{left,right}/{fingers,wrist_pose}`, gère la calibration ouverte/fermée/neutre (`O`/`F`/`N`) et pilote les 6 DDL de poignets et 14 DDL de doigts Dex3-1. |
| `arm_ros_publisher.py` | **Nœud ROS 2 externe (Webcam).** Détecte le squelette 2D via `mediapipe.tasks.python.vision.PoseLandmarker` et reconstruit l'élévation d'épaule et la flexion du coude par géométrie 2D + Pythagore à partir des mensurations réelles (`41 / 28 / 25 cm`). |
| `leap_ros_publisher.py` | **Nœud ROS 2 externe (Leap Motion).** Interroge le service Ultraleap via `leapc-python-bindings` et publie les positions de doigts et orientations de poignets sur ROS 2. |
| `utils/math_tools.py` | Fonctions mathématiques utilitaires : contrôleur PD (`pd_control`), conversions de quaternions et lissage. |
| `configs/rpl_lane_43dof.yaml` | Paramètres physiques et de contrôle du G1 43 DDL : gains `kps`/`kds`, angles par défaut, pas de temps (`0.002 s`), décimation (`10`), bornes de hauteur et chemin du modèle ONNX. |
| `policies/rpl_holosoma_model_19999.onnx` | Politique student de locomotion bipède entraînée avec RPL / Holosoma (29 actions). |
| `scene/` | Modèles XML du robot (`g1_43dof_freebase_local.xml`), terrains RPL (`rpl_terrain_*.xml`), scènes métro Rico (`rico_scene_g1_43dof_canette_mobile.xml`, `*_static.xml`), maillages 3D (`assets/`) et textures. |
| `dev/` | Scripts autonomes de diagnostic, tests headless EGL (`test_crouch_and_locomotion_headless.py`) et démonstrations (`demo_crouch_scan_viewer.py`). |

## 3. Flux de données et fréquences d'exécution

Le simulateur fonctionne sur deux cadences imbriquées :

1. **Boucle de contrôle à 50 Hz (`dt = 0,02 s`, toutes les 10 étapes physiques) :**
   - `LocomotionController.step()` $\rightarrow$ calcule `target_dof_pos` (29 DDL) via la policy ONNX $\rightarrow$ `JointArbiter.update_locomotion()`.
   - `ManipBrasController.step()` $\rightarrow$ lit les angles épaules/coudes depuis ROS 2 $\rightarrow$ `JointArbiter.update_arms()` (écrase les 8 DDL des bras uniquement si `B ON`).
   - `HandsLeapController.step()` $\rightarrow$ lit poignets/doigts depuis ROS 2 $\rightarrow$ `JointArbiter.update_hands()` (écrase les 6 DDL des poignets et les 14 DDL des doigts uniquement si `B ON`).
2. **Boucle physique MuJoCo à 500 Hz (`simulation_dt = 0,002 s`) :**
   - Les 29 articulations du corps sont commandées en couple via un régulateur PD (`pd_control`) à partir de `arbiter.body_target`.
   - Les 14 articulations des doigts Dex3-1 sont commandées en position (ou en couple PD selon le type d'actionneur) à partir de `arbiter.hand_targets`.
   - `mujoco.mj_step(m, d)` avance la physique.

## 4. Contrat de la policy RL (RPL ONNX)
- **Entrées :**
  - `actor_obs_lower_body` `[1, 5761]` : historique de 5 pas d'observation proprioceptive (`5 × 115 = 575`) + 2 caméras de profondeur `48×27` sur 2 pas (`5184`) + commande de vitesse linéaire (`2`).
  - `actor_obs_upper_body` `[1, 575]` : historique proprioceptif haut du corps.
- **Sortie :** `actions` `[1, 29]`, convertie en consigne articulaire par `q_target = STAND + 0.25 * action`.
- **Périmètre :** la policy ne voit ni ne commande les 14 articulations des doigts.
- **Extensions intégrées dans `RplLane.step()` :** support optionnel de `base_height` (hauteur du bassin), `waist_dofs` (`[yaw, roll, pitch]`, permettant le balayage caméra latéral puisque le G1 n'a pas de moteur de cou) et `stand` (`0` = stance statique, `1` = marche).

## 5. Choix de conception et invariants critiques

### 1. Remapping par nom (29 vs 43 DDL) et préservation des `<freejoint>` (`qpos0[7:]`)
- Dans le modèle XML 43 DDL, les 7 articulations de chaque main sont intercalées entre les bras dans l'arbre cinématique. Tout accès par tranches fixes (`qpos[7:36]`) tombe sur les mauvais joints : `run_sim.py` et `RplLane` résolvent donc systématiquement les indices `qposadr`, `dofadr` et `rpl_act` **par nom** (`BODY_JOINT_NAMES`).
- Dans une scène contenant des objets mobiles (`rico_scene_g1_43dof_canette_mobile.xml`), `m.nq` dépasse `50` car chaque objet mobile possède un `<freejoint>` à partir de `qpos[50:]`. Lors du spawn du robot, `RplLane.spawn()` exécute `d.qpos[7:] = self.m.qpos0[7:]` (et jamais `= 0.0`) afin de conserver les positions initiales de tous les objets de la scène.

### 2. Suivi des bras planaire (parallèle au torse) + reconstruction 2D/Pythagore sans calibration
- **Problème résolu :** l'estimation de profondeur `Z` d'une webcam monoculaire et les rotations `shoulder_roll` / `shoulder_yaw` génèrent du bruit et des croisements de bras devant le torse.
- **Solution retenue :**
  - Verrouillage mécanique logiciel de `shoulder_roll` (`±0,08 rad`) et `shoulder_yaw` (`0,0 rad`) dans `ManipBrasController` : les bras évoluent uniquement dans le plan sagittal parallèle au buste.
  - Suppression complète de la calibration manuelle dans `arm_ros_publisher.py` : l'échelle `cm/px` est recalculée à chaque image depuis la largeur d'épaules réelle (`41,0 cm`, corrigée du lacet du buste), et l'avancée sagittale $\Delta z = \sqrt{\max(0, L^2 - \Delta y^2)}$ est déduite par Pythagore à partir des longueurs réelles du bras (`28,0 cm`) et de l'avant-bras (`25,0 cm`) projetées sur l'axe vertical du torse.

### 3. Temporisation de 3 secondes et synchronisation `sync_from_qpos()`
- Lors du passage du mode locomotion au mode manipulation (`B`), un écart important peut exister entre la position courante des bras en marche et la posture de l'opérateur devant la caméra.
- Le décompte de **3 secondes** laisse le temps à l'opérateur de placer ses bras, puis `sync_from_qpos()` initialise les consignes cibles sur l'état articulaire réel du robot (`d.qpos`) au moment exact de la bascule. La rampe de vitesse (`1,8 rad/s`) assure ensuite une transition progressive qui ne déstabilise pas l'équilibre bipède.

### 4. Masquage des bras dans l'observation (`mask_arms_obs`) et masse des mains
- **Masque d'observation :** lorsque `B ON` est actif, les 14 DDL des bras sont remis à zéro dans l'observation envoyée au réseau ONNX (`mask_arms_obs = True`) pour éviter que la policy ne compense inutilement les gestes de téléopération en faisant basculer le bassin.
- **Inertie des mains :** la policy ayant été entraînée avec des mains rigides `rubber_hand` de `2,5 kg`, le modèle 43 DDL conserve cette inertie sur `rubber_hand` (sans géométrie de collision) tout en affectant une masse négligeable (`0,01 kg`, `density="0"`) aux 14 phalanges articulées afin de préserver la stabilité dynamique.
- **Boucle 100 % physique :** aucun contrôleur n'écrit directement dans `d.qpos` ou `d.qvel` pendant la simulation (à l'exception du figement de racine en mode `--only hands` ou `--only arms`).

## 6. Limites connues
- **Hémisphère avant :** la reconstruction 2D + Pythagore contraint l'avancée des bras vers l'avant du buste ($\Delta z \ge 0$) et suppose l'opérateur globalement face à la caméra.
- **Accroupissement :** stable jusqu'à `h = 0,30 m` (`z` pelvis ≈ `0,31 m`), chute observée à `0,25 m` ; conserver la limite opérationnelle `min_cmd_height: 0.40`.