# deploy_mujoco + lane RPL — guide de lancement

> Conteneurs Docker (simulation, reconstruction, téléop web) : voir
> `README_CONTENEURS.md` à la racine du dépôt.

Package autonome : MuJoCo 3.17 + policy RPL (ONNX) sur robot G1 29 dof.
Arborescence à conserver telle quelle (le dossier `unitree_rl_gym/` est utilisé
via `PYTHONPATH=../..` pour résoudre `LEGGED_GYM_ROOT_DIR` dans les configs).

```
├── legged_gym/__init__.py          # fournit LEGGED_GYM_ROOT_DIR (rien d'autre requis)
├── LISEZMOI.md, requirements.txt, LICENSE, README.md
└── deploy/
    ├── deploy_mujoco/              # SIMULATION MuJoCo (le cœur du projet)
    │   ├── run_sim.py              # POINT D'ENTRÉE UNIQUE (--only locomotion|hands|all)
    │   ├── arbiter.py              # JointArbiter : fusion locomotion / verrou bras / mains
    │   ├── controllers/            # locomotion.py (manette+policy), hands_leap.py (Leap/ROS2)
    │   ├── utils/math_tools.py
    │   ├── leap_ros_publisher.py   # publisher ROS 2 /leap_motion/*
    │   ├── rpl_lane.py             # contrat lane RPL (RplLane.step: base_height/waist/stand)
    │   ├── dev/                    # scripts perso de test (pad, headless, zqsd, démo…)
    │   ├── configs/rpl_lane.yaml / rpl_lane_43dof.yaml
    │   ├── policies/*.onnx         # rpl_holosoma_model_19999.onnx (+ variantes)
    │   ├── scene/                  # scènes terrain RPL + métro rico + assets (meshes G1 72 Mo)
    │   └── docs/                   # 01 installation, 02 commandes, 03 architecture
    ├── deploy_real/                # déploiement robot réel (plus tard)
    └── pre_train/                  # policies d'entraînement (motion.pt pour deploy_real)
```

## 1. Installation (Python 3.10 recommandé)

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
# roue CPU de torch (plus légère) :
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## 2. Lancer la lane RPL (scène terrain)

**Avant toute commande, activez un environnement Python** (sinon `python` n'existe
pas dans un shell nu) — au choix :
```bash
source ~/unitree_env/bin/activate        # env conda existant (mujoco 3.17, onnxruntime, torch cpu)
# ou, après le §1 : source venv/bin/activate
```
Puis :
```bash
cd deploy/deploy_mujoco
PYTHONPATH=../.. OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 \
  python run_sim.py configs/rpl_lane.yaml --only locomotion     # 29 dof
PYTHONPATH=../.. OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 \
  python run_sim.py configs/rpl_lane_43dof.yaml --only locomotion  # 43 dof (mains)
```

- Une **manette** (Xbox conseillée) doit être branchée : le script quitte sinon.
  Mapping Xbox vérifié : stick gauche = avancer/strafe, stick droit = yaw,
  L2 ou A = arrêt doux, X = frein anti-dérive, RB = outrepasse gardien, Start = quitter.
- **Mode manipulation** (bras verrouillés, touche `B`, OFF par défaut — activer avec
  `B` ou `PAD_MANIP_LOCK=1`) : locomotion verrouillée — le robot reste en stance
  sur place, seul
  l'accroupissement est actif : **manette `Y` = −5 cm / `LB` = +5 cm** (ou clavier
  `↑`/`↓`, ou **`L`/`M`** qui simulent les boutons Y/LB sans manette avec
  `PAD_ALLOW_NO_PAD=1`). Ignoré quand le robot marche. Voir `deploy/deploy_mujoco/docs/02_COMMANDES.md`.
- Si les axes restent à 0 : ajouter `SDL_VIDEODRIVER=x11` (ou `PAD_NO_SDL_DUMMY=1`).
- Si la manette n'est pas `Joystick(0)` : lancer `python dev/joystick_discover.py`.
- Variante historique téléop seule : `python dev/deploy_mujoco_pad.py` (PAD_CONFIG=...).

## 3. Variante scène métro « rico »

En 43 dof, `run_sim.py` prend la scène métro par défaut. En 29 dof ou surcharge explicite :
```bash
PYTHONPATH=../.. PAD_SCENE=scene/rico_scene_g1_static.xml PAD_SPAWN_XY="32,0" \
  OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 python run_sim.py configs/rpl_lane.yaml --only locomotion
```

## 4. Sans manette

- **Rester debout à l'équilibre sans manette** (le script ne quitte plus) :
```bash
PAD_ALLOW_NO_PAD=1 PYTHONPATH=../.. OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 \
  python run_sim.py configs/rpl_lane_43dof.yaml --only locomotion
```
  → pad factice (cmd=0) : le robot spawn et reste en **stance**, frein de station
  actif (ancrage anti-dérive). En mode `all`, le verrou manip est OFF par défaut
  (touche `B` pour l'activer) : la marche fonctionne normalement.
- Pour forcer le **mode manipulation** (crouch `L`/`M`/`↑`/`↓` actifs) sans manette
  ni Leap : ajouter `PAD_MANIP_LOCK=1` :
```bash
PAD_ALLOW_NO_PAD=1 PAD_MANIP_LOCK=1 PYTHONPATH=../.. OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 \
  python run_sim.py configs/rpl_lane_43dof.yaml --only locomotion
```
- Sans ROS 2 sourcé, le mode `all` bascule automatiquement en `--only locomotion`
  (warning affiché) : `source /opt/ros/humble/setup.bash` pour activer les mains Leap.
- **Test auto headless** (sans écran, EGL) :
```bash
cd deploy/deploy_mujoco
MUJOCO_GL=egl PYTHONPATH=../.. OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 \
  python dev/test_crouch_and_locomotion_headless.py --mode both --config configs/rpl_lane_43dof.yaml
```

## Contrat lane RPL (pour info)

ONNX `rpl_holosoma_model_19999.onnx` : entrées `actor_obs_lower_body` [1,5761] +
`actor_obs_upper_body` [1,575], sortie `actions` [1,29]. Boucle 50 Hz
(500 Hz physique × décimation 10), depth 2 caméras 27×48, spawn z=0.78, vy forcé à 0.
Voir `README.md` et `PORT_CONTRACT.md` dans `deploy_mujoco/` pour le détail.

## 5. Variante 43 DDL (G1 29 dof + 2 mains 7 dof)

```bash
PYTHONPATH=../.. OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 \
  python run_sim.py configs/rpl_lane_43dof.yaml --only locomotion
```

- Scène par défaut : `scene/rico_scene_g1_43dof_static.xml` (métro, spawn 32,0) ;
  terrain RPL via `PAD_SCENE=scene/rpl_terrain_43dof.xml PAD_SPAWN_XY="0,0"`.
- **La policy RPL ne pilote que les 29 DDL du corps** : remapping par nom des 29
  joints du contrat (`BODY_JOINT_NAMES` dans `rpl_lane.py`, `rpl_act` dans `run_sim.py`).
  Les 14 moteurs des mains Dex3-1 restent pilotés à part (`arbiter.hand_targets`,
  `ctrl=0` sans Leap = mains immobiles).
- Mode manipulation complet (mains Leap Motion) : `python run_sim.py configs/rpl_lane_43dof.yaml`
  + `python leap_ros_publisher.py` dans un autre terminal (ROS 2 Humble + SDK Ultraleap requis,
  voir `deploy/deploy_mujoco/docs/01_INSTALLATION.md` §5).

## 6. Correction : scène terrain AVEC sol (obligatoire)

Les scènes `rpl_terrain_29dof.xml` / `rpl_terrain_43dof.xml` (utilisées par
`configs/rpl_lane.yaml` / `configs/rpl_lane_43dof.yaml`) incluent le **floor +
les obstacles du parcours RPL** (escaliers, pierres, plateformes, pente).
Ne PAS utiliser `g1_29dof_freebase_local.xml` / `g1_43dof_freebase_local.xml`
comme scène principale : ce sont des modèles robot seuls, **sans sol** -> le
robot tombe dans le vide. Elles ne servent que via `<include>` par les scènes
terrain.

## 7. Contrôleur alternatif fastsac (29 DDL, sans recul)

`configs/fastsac_43dof.yaml` sélectionne la policy **fastsac**
(`holosoma g1-29dof-loco`) à la place de RPL : `format: "fastsac"`. RPL reste le
défaut et n'est pas modifié. Détails complets : `deploy/deploy_mujoco/docs/FASTSAC_INTEGRATION.md`.

```bash
# terrain (défaut de la config)
docker compose -f deploy/deploy_mujoco/docker/compose.yaml run --rm \
  -e PAD_ALLOW_NO_PAD=1 g1_simulation \
  xvfb-run -a python3 run_sim.py configs/fastsac_43dof.yaml --only all
```

Différences avec RPL :
- **pas de recul** : vx clampé à [0, 0,5] m/s (manette arrière = stance) ;
- **pas d'accroupissement ni de waist** (commandes ignorées, avertissement au
  premier appel) et pas de flag stand ;
- **frein de station OFF par défaut** (le bouton X de la manette le réactive) :
  le frein émet des consignes ±0,15 m/s qui feraient piétiner la policy fastsac ;
- **gains PD lus dans l'ONNX** (kp 14-99, kd 0,9-6,3) et vérifiés contre le YAML
  au démarrage — ne pas copier les gains RPL ;
- mesure RTF : fastsac est légèrement plus rapide que RPL ; la lenteur de simu
  vient du viewer (voir `SIM_VIEWER_SYNC_POLICY=1` dans FASTSAC_INTEGRATION.md).

## 8. Capteurs ROS 2 sim (temps simulé, odom) + caméra virtuelle

`ros2_sensors.py` (D435i + MID-360, activé par `SIM_ROS2_SENSORS=1`) accepte des
variables ADDITIVES, toutes OFF par défaut (comportement inchangé) :

| Variable | Effet |
|---|---|
| `SIM_USE_SIM_TIME=1` | stamps de tous les messages/TF = temps simulé (`d.time`), publication de `/clock` (rosgraph_msgs/Clock), cadences caméra/LiDAR gérées en temps simulé (plus de caméra à ~3 Hz quand RTF < 1) |
| `SIM_PUBLISH_ODOM=1` | TF `odom -> base_link` en vérité terrain (pose monde du body `pelvis`) ; `SIM_ODOM_NOISE=amplitude` (+ `SIM_ODOM_NOISE_SEED`) ajoute du bruit/dérive pour tests futurs |
| `SIM_CAM_TF_AT_RENDER=1` | TF `torso_link -> d435_link` calculé au MÊME état MuJoCo que le rendu de l'image (supprime l'écart image/TF) ; défaut ON quand `SIM_USE_SIM_TIME=1` |

Reconstruction : `reconstruction/config/calibration.yaml` contient les
extrinsèques/intrinsèques de référence (valeurs sim mesurées ; section réel :
INCONNU tant qu'aucune calibration D435i réelle n'est fournie). En sim les TF
viennent de MuJoCo ; le YAML sert au réel (TF statiques). Le launch
`reconstruction_mujoco.launch.py` accepte `use_sim_time` (défaut false).

**Caméra virtuelle** (`deploy/deploy_mujoco/virtual_camera/`) : place le ROBOT
(fastsac, mapping par nom) et déduit la pose caméra de la cinématique MuJoCo ;
refuse une pose impossible (collision, hors capacités, inatteignable sur la
carte LiDAR) avec une raison explicite. Rendu RGB-D identique à la sim
complète (`G1ROS2Sensors.render_rgbd`), bruit de profondeur paramétrable,
keyframes sur disque. CLI :

```bash
python3 virtual_camera/runner.py --scene scene/scenario_carton_degage.xml \
  --controller fastsac --poses "1.0,0,0; 1.5,0.5,1.57" --out reconstruction/exports/keyframes
```

Tests : `cd deploy/deploy_mujoco && python3 -m pytest virtual_camera/tests -q`
(50 tests ; GL/ROS absents -> les tests de rendu sont ignorés).
Scénarios : `scene/scenario_carton_{mur,coin,degage}.xml` (même objet Carton).
Rapport complet : `deploy/deploy_mujoco/docs/CAMERA_VIRTUELLE_RAPPORT.md`.

**LIMITE MESURÉE fastsac** : l'arrêt post-marche n'est fiable qu'à
vx <= 0.2 m/s. À vx = 0.3 il est bistable ; à vx = 0.5 la stance après marche
dérive indéfiniment (~0.18 m/s). Voir `docs/CAMERA_VIRTUELLE_RAPPORT.md` (C.2).
