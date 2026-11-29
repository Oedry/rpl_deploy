# deploy_mujoco + lane RPL — guide de lancement

Package autonome : MuJoCo 3.17 + policy RPL (ONNX) sur robot G1 29 dof.
Arborescence à conserver telle quelle (le dossier `unitree_rl_gym/` est utilisé
via `PYTHONPATH=../..` pour résoudre `LEGGED_GYM_ROOT_DIR` dans les configs).

```
unitree_rl_gym/
├── legged_gym/__init__.py          # fournit LEGGED_GYM_ROOT_DIR (rien d'autre requis)
└── deploy/deploy_mujoco/
    ├── deploy_mujoco_pad.py        # script principal (téléop manette)
    ├── rpl_lane.py                 # contrat lane RPL
    ├── configs/rpl_lane.yaml       # config lane RPL (format: rpl)
    ├── policies/rpl_holosoma_model_19999.onnx   # policy RPL (5,6 Mo)
    ├── policies/rpl_original_model_19999.onnx    # variante (8,6 Mo)
    ├── scene/g1_29dof_freebase_local.xml         # scène terrain + caméras depth
    ├── scene/assets/g1_meshes/                   # meshes STL du G1 (72 Mo, copiés)
    └── scene/rico_scene_g1_static.xml            # scène métro « rico » (optionnel)
```

## 1. Installation (Python 3.10 recommandé)

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
# roue CPU de torch (plus légère) :
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## 2. Lancer la lane RPL (scène terrain)

```bash
cd unitree_rl_gym/deploy/deploy_mujoco
PYTHONPATH=../.. PAD_CONFIG=configs/rpl_lane.yaml OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 \
  python deploy_mujoco_pad.py
```

- Une **manette** (Xbox conseillée) doit être branchée : le script quitte sinon.
  Mapping Xbox vérifié : stick gauche = avancer/strafe, stick droit = yaw,
  L2 ou A = arrêt doux, X = frein anti-dérive, Start = quitter.
- Si les axes restent à 0 : ajouter `SDL_VIDEODRIVER=x11` (ou `PAD_NO_SDL_DUMMY=1`).
- Si la manette n'est pas `Joystick(0)` : lancer `python joystick_discover.py`.

## 3. Variante scène métro « rico »

```bash
PYTHONPATH=../.. PAD_CONFIG=configs/rpl_lane.yaml \
  PAD_SCENE=scene/rico_scene_g1_static.xml PAD_SPAWN_XY="32,0" \
  OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 python deploy_mujoco_pad.py
```

## 4. Sans manette (test auto)

`PAD_STAIR_TEST=1` pilote en auto (`PAD_TEST_VX=0.6` par défaut) mais une manette
reste nécessaire au démarrage. Sans aucune manette, utiliser `deploy_mujoco.py`
(script officiel, lane `motion`, policy TorchScript — non fournie ici).

## Contrat lane RPL (pour info)

ONNX `rpl_holosoma_model_19999.onnx` : entrées `actor_obs_lower_body` [1,5761] +
`actor_obs_upper_body` [1,575], sortie `actions` [1,29]. Boucle 50 Hz
(500 Hz physique × décimation 10), depth 2 caméras 27×48, spawn z=0.78, vy forcé à 0.
Voir `README.md` et `PORT_CONTRACT.md` dans `deploy_mujoco/` pour le détail.

## 5. Variante 43 DDL (G1 29 dof + 2 mains 7 dof)

Si le robot est un G1 à **43 DDL** (avec mains) :

```bash
PYTHONPATH=../.. PAD_CONFIG=configs/rpl_lane_43dof.yaml OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 \
  python deploy_mujoco_pad.py
```

- Scène : `scene/g1_43dof_freebase_local.xml` (robot 43 dof, 49 moteurs, mêmes
  caméras depth `cam_front_depth`/`cam_back_depth` + `head_camera`).
- **La policy RPL ne pilote que les 29 DDL du corps** : remapping par nom des 29
  joints du contrat (`BODY_JOINT_NAMES` dans `rpl_lane.py`, patch du PD/ctrl dans
  `deploy_mujoco_pad.py`). Les 14 moteurs des mains restent à `ctrl=0` (mains immobiles).
- Le zip contient les meshes des mains (`scene/assets/g1_meshes/*hand*.STL`).

## 6. Correction : scène terrain AVEC sol (obligatoire)

Les scènes `rpl_terrain_29dof.xml` / `rpl_terrain_43dof.xml` (utilisées par
`configs/rpl_lane.yaml` / `configs/rpl_lane_43dof.yaml`) incluent le **floor +
les obstacles du parcours RPL** (escaliers, pierres, plateformes, pente).
Ne PAS utiliser `g1_29dof_freebase_local.xml` / `g1_43dof_freebase_local.xml`
comme scène principale : ce sont des modèles robot seuls, **sans sol** -> le
robot tombe dans le vide. Elles ne servent que via `<include>` par les scènes
terrain.
