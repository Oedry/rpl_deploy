# deploy_mujoco + lane RPL — guide de lancement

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
    │   ├── homie_lane.py           # lane « side » : OpenHomie deploy.onnx, pas de côté (vy) uniquement
    │   ├── dev/                    # scripts perso de test (pad, headless, zqsd, démo…)
    │   │   ├── test_side_lane_headless.py  # validation headless lane side OpenHomie
    │   │   └── test_all_moves_headless.py  # TOUS les mouvements en manette virtuelle (pas de chute)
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
La **fenêtre MuJoCo (viewer) s'ouvre par défaut** — c'est la vue live du robot.
`--no-view` = headless sans fenêtre (ex: `python run_sim.py --no-view ...`).
Vidéo de démonstration de tous les déplacements (manette virtuelle, scène 43 dof,
10/10 mouvements OK sans chute) : `integration/results/lateral/all_moves.mp4`.

- Une **manette** (Xbox conseillée) doit être branchée : le script quitte sinon.
  Mapping Xbox vérifié : stick gauche = avancer/strafe, stick droit = yaw,
  L2 ou A = arrêt doux, X = frein anti-dérive, RB = outrepasse gardien, Start = quitter.
- **Pas de côté (strafe)** : stick gauche latéral (lx) ou D-pad gauche/droite
  envoie `vy` (plafond **0.4 m/s**, testé sûr headless ; 0.5 chute). Le modèle RPL
  ne connaît pas vy : la composante latérale est exécutée UNIQUEMENT par la
  **lane side OpenHomie** (`homie_lane.py`, `policies/homie_deploy_g1_27dof.onnx`,
  vy natif dans cmd(3)), active si `|vy| > 0.08` avec hystérésis 0.4 s + blend
  0.4 s des cibles/gains au switch RPL↔Homie. Validé headless scène 43 dof :
  **~1.0 m en 3 s à vy=0.4, 0 chute** (voir `REPORT_LATERAL.md` §6). Watchdog :
  si z < 0.66 ou |roll|/|pitch| > 0.35, vy est coupé et le RPL reprend.
  Test headless : `PYTHONPATH=../.. python deploy/deploy_mujoco/dev/test_side_lane_headless.py`
- **Test de tous les déplacements sans manette** (manette virtuelle injectée dans
  le vrai `LocomotionController` de run_sim : avancer 1 m, reculer, tourner G/D,
  pas de côté G/D, diagonale, rotation+latéral, stance) — vérifie qu'aucun
  mouvement ne fait tomber le robot (résultat 01/12 : **10/10 OK, 0 chute**, log
  `integration/results/lateral/all_moves_headless.csv`) :
  `cd deploy/deploy_mujoco/dev && PYTHONPATH=../.. PAD_ALLOW_NO_PAD=1 SDL_VIDEODRIVER=dummy \
   ~/unitree_env/bin/python test_all_moves_headless.py`
- **Mode manipulation** (bras verrouillés, touche `B`, ON par défaut avec le module
  mains) : locomotion verrouillée — le robot reste en stance sur place, seul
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
  actif (ancrage anti-dérive). En mode `all` (défaut), le verrou manip est en plus
  actif : stance pure, aucun déplacement possible.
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
