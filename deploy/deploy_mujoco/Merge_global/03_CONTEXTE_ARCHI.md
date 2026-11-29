# 03 — Contexte Technique & Fondements du Projet (Pour développeurs & IA)

Ce document résume l'état de l'art interne, les contraintes physiques et les choix d'architecture du projet. Il est conçu pour permettre à tout nouveau collaborateur ou assistant IA de comprendre immédiatement les mécanismes critiques sans devoir analyser tout l'historique du dépôt.

---

## 1. Objectif du projet

Développer un environnement de téléopération temps-réel dans **MuJoCo** pour le robot humanoïde **Unitree G1 équipé des mains préhensiles à 3 doigts (Dex3-1 — 43 DDL au total)** évoluant dans une scène réaliste de station de métro (**Métro Rico**, `rico_scene_g1_43dof_static.xml`), avec pour finalité :
1. **La locomotion bipède robuste** (marche omnidirectionnelle, rotation, franchissement de marches/obstacles) pilotée par manette Xbox via une policy d'apprentissage par renforcement (RL).
2. **La manipulation fine bimanuelle** (poignets + pouce, index, majeur de chaque main) pilotée en temps réel par un capteur **Ultraleap Leap Motion** via **ROS 2 Humble**.
3. **Évolutions futures prévues :** ajout d'un nœud ROS 2 de détection 3D d'objets (à partir de la caméra RGB-D du robot) et d'un contrôleur de cinématique inverse (IK) des bras pour l'assistance à la saisie.

---

## 2. Contrats physiques & Décisions d'architecture critiques

Toute modification du code doit impérativement respecter les **5 invariants techniques** suivants :

### A. Discordance de dimensionnalité : Policy RL (29 DDL) vs Modèle MuJoCo (43 DDL)
* La policy de locomotion (`rpl_holosoma_model_19999.onnx`, exécutée via `RplLane`) a été entraînée sur un G1 à **29 degrés de liberté** (12 jambes + 3 buste + 14 bras/poignets).
* Le modèle simulé (`g1_43dof_freebase_local.xml` inclus dans `rico_scene_g1_43dof_static.xml`) possède **43 degrés de liberté** car les **14 articulations des mains (`*_hand_*`) sont intercalées** dans l'arbre cinématique XML après chaque poignet.
* **Solution implémentée :** `run_sim.py` et `rpl_lane.py` n'utilisent jamais de tranches fixes (`qpos[7:36]`), mais effectuent un **remapping explicite par nom de joint** (`BODY_JOINT_NAMES` -> `qpos_adr`, `dof_adr`, `rpl_act`) pour les 29 actionneurs du corps, tout en indexant séparément les 14 actionneurs des doigts (`hand_actuators`).

### B. Boucle 100 % physique (Interdiction de figer `qpos`/`qvel`)
* Lors de la marche ou de la saisie d'objets, le robot doit conserver sa dynamique d'équilibre et ses réactions de contact.
* **Règle :** Aucun contrôleur ne doit écrire directement dans `data.qpos` ou `data.qvel` pendant la simulation (à l'exception unique du mode de test isolé `--only hands` où la policy d'équilibre est désactivée). Toutes les commandes passent par des consignes de position converties en **couples moteurs (`data.ctrl`) à 500 Hz** via `pd_control`.

### C. Arbitrage des bras et poignets (`JointArbiter`)
* La policy RL de locomotion génère des consignes pour les **29 DDL**, y compris les **8 articulations des épaules/coudes** et les **6 articulations des poignets**. Or, même à l'arrêt, la policy balance les bras et les poignets pour stabiliser le buste, ce qui crée des mouvements parasites lors de la manipulation.
* De plus, chaque corps `rubber_hand` au bout du poignet pèse **2,5 kg** (inertie d'entraînement conservée).
* **Solution implémentée :**
  1. `JointArbiter` verrouille par défaut les 8 articulations d'épaules/coudes dans une posture fixe devant le buste (`ARM_MANIP_POSE`) dès que le module `hands` est actif (bascule dynamique possible via la touche **`B`**).
  2. Dès qu'une main est détectée par le Leap Motion (et tant que le toggle **`W`** est actif), `JointArbiter` remplace les 3 axes du poignet concerné dans `body_target` par l'orientation filtrée du Leap Motion, exécutée avec les gains PD natifs de la policy (`kps`/`kds`).

### D. Compensation du facteur temps-réel (RTF) de la scène Métro
* La scène `rico_scene_g1_43dof_static.xml` combinée aux 2 caméras de profondeur de la policy RPL (`cam_front_depth`, `cam_back_depth`) tourne sur CPU à un **RTF d'environ 0,35** (3x plus lent que le temps réel).
* **Solutions implémentées :**
  * Les limiteurs de vitesse angulaire des doigts et poignets dans `HandsLeapController` sont calculés sur **l'horloge murale réelle (`time.monotonic()`)** et non sur le pas de temps simulé (`control_dt = 0.02 s`), garantissant une réactivité immédiate des doigts.
  * Le 3e rendu caméra offscreen (`d435i_rgb` dans `locomotion.py`) est désactivé par défaut (`PAD_HEAD_CAM=0`) pour éviter de pénaliser davantage les FPS.

### E. Cohabitation `venv` Python et ROS 2 Humble
* ROS 2 Humble utilise les paquets système (`/opt/ros/humble/...`), qui peuvent entrer en conflit avec les versions de `numpy` ou `pyyaml` du `venv`.
* **Solution implémentée :** Les chemins ROS 2 sont ajoutés via `sys.path.append()` (en fin de liste et non `insert(0)`) afin que `rclpy` soit importable tout en donnant priorité aux bibliothèques du `venv`.

---

## 3. Guide d'extension pour les prochaines briques

L'architecture modulaire dans `Merge_global/` est prête à accueillir de nouvelles fonctionnalités sans modifier la boucle physique de `run_sim.py` :

1. **Détection 3D d'objets (Nouveau terminal ROS 2) :**
   * Créer un nœud externe `perception/object_detector_3d.py` qui lit l'image RGB-D et publie la pose cible dans le repère robot sur `/perception/target_object_pose` (`geometry_msgs/PoseStamped`).
2. **Cinématique inverse des bras (Nouveau contrôleur 50 Hz) :**
   * Créer `controllers/arms_ik.py` exposant une méthode `step(model, data) -> dict[str, float]` retournant les angles cibles des 8 articulations épaules/coudes.
   * Ajouter une méthode `arbiter.update_arms(arm_targets)` dans `arbiter.py` appelée à 50 Hz dans `run_sim.py` juste après `arbiter.update_locomotion(...)`.