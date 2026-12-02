> **Nouvelle configuration G1-D Dex2/5** : [Guide de lancement et validation](../../LISEZMOI_G1D.md). Les instructions ci-dessous concernent le robot original.

# deploy_mujoco — déploiement MuJoCo (G1 / H1) et téléop manette

Jumeaux MuJoCo des policies entraînées avec `unitree_rl_gym`, dont la téléop
manette `deploy_mujoco_pad.py` (pygame/SDL). Environnement : venv `~/unitree_env`,
affichage X (`DISPLAY=:1` ici).

## Quick start

```bash
cd ~/unitree/unitree_rl_gym/deploy/deploy_mujoco

# 1) Lane RPL sur la scène terrain (comportement par défaut)
PYTHONPATH=../.. PAD_CONFIG=/tmp/rpl_lane.yaml OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 \
  ~/unitree_env/bin/python deploy_mujoco_pad.py 2>&1 | tee ~/rpl_pad.log

# 2) Lane RPL dans la scène métro « rico » (variante rapide, recommandée)
PYTHONPATH=../.. PAD_CONFIG=/tmp/rpl_lane.yaml \
  PAD_SCENE=scene/rico_scene_g1_static.xml PAD_SPAWN_XY="32,0" \
  OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 \
  ~/unitree_env/bin/python deploy_mujoco_pad.py 2>&1 | tee ~/rpl_metro.log
```

- Sans `PAD_CONFIG` : défaut `configs/g1_terrain.yaml` (ou argument positionnel).
- `OMP_NUM_THREADS=1` / `ORT_NUM_THREADS=1` : 1 thread, boucle 50 Hz stable
  (inférence ONNX mesurée ~1,5 ms en-loop).
- Si les axes restent figés à 0 (piège SDL « dummy ») : `SDL_VIDEODRIVER=x11 ...`
  ou `PAD_NO_SDL_DUMMY=1 ...`.
- Si `Joystick(0)` n'est pas la bonne manette : `Joystick(1)` (se fier au NOM
  affiché, pas à l'indice `/dev/input/js*`) — voir `joystick_discover.py`.
- Log frais à chaque essai (`tee ~/rpl_pad_vN.log`).

## Mapping manette (Xbox Series X vérifié — `/dev/input/js1` = `Joystick(0)`)

| Entrée | Axe / bouton SDL | Effet |
|---|---|---|
| Stick gauche haut/bas | axe 1 (haut = −1) | avance / recule, `vx` ∈ ±max_cmd[0], rampe 3 m/s² |
| Stick gauche gauche/droite | axe 0 | strafe `vy` (coupé si `max_cmd[1]=0`, ex. lane rpl) |
| Stick droit gauche/droite | axe 3 (gauche = −1) | yaw : gauche → `wz>0`, droite → `wz<0` |
| **L2** (gâchette) | axe 2 > 0,5 | **arrêt doux** : cible → 0, la rampe décélère (log `[PAD] A/L2`) |
| **A** | bouton 0 | idem, prioritaire sur tout |
| X | bouton 2 | toggle frein de station anti-dérive (ON par défaut) |
| RB | bouton 5 | toggle outrepasse du gardien escalier (plafond `vx`) |
| Start | bouton 7 | quitte proprement |
| D-pad (hat) | croix | cibles fixes : haut +0,5 m/s, bas −0,4, côtés ±0,4 latéral (prioritaire sur les sticks) |

Zone morte des sticks : 0,15. Convention SDL : stick HAUT = axe Y **négatif** → avant.

## Variables d'environnement

| Variable | Rôle |
|---|---|
| `PAD_CONFIG=<yaml>` | fichier de config (absolu ou dans `configs/`) |
| `PAD_SCENE=<xml>` | **surcharge la scène** (`xml_path` du yaml) ; relatif = dossier du script. La scène doit avoir le robot **en premier body** (freebase `qpos[0:7]`, joints `qpos[7:7+NDOF]`) + les caméras de la lane |
| `PAD_SPAWN_XY="x,y"` | point de spawn (lane rpl ; sinon `spawn_xy` du yaml, défaut `0,0`) |
| `PAD_CAM_VIEW=0` | désactive la fenêtre stream caméra G1-CAM |
| `PAD_STAIR_TEST=1` | pilotage auto `[PAD_TEST_VX, PAD_TEST_VY, PAD_TEST_YAW]`, gardien outrepassé |
| `PAD_STAIR_SCENE=flat` | force la scène normale en mode test (lane mjlab_stair) |
| `SDL_VIDEODRIVER=x11` / `PAD_NO_SDL_DUMMY=1` | axes figés à 0 sous driver SDL « dummy » |
| `OMP_NUM_THREADS=1`, `ORT_NUM_THREADS=1` | threads limités (boucle 50 Hz) |

## Lanes (champ `format` du yaml)

| `format` | Config | Description |
|---|---|---|
| `motion` (défaut) | `g1.yaml`, `g1_terrain.yaml`, `h1.yaml`, `h1_2.yaml` | obs avec phase gait, policy TorchScript |
| `isaac` | `g1_14250.yaml` | obs 48 brutes Isaac Lab + permutation joints (candidat A) |
| `mjlab_stair` | `g1_mjstairs.yaml` | policy ONNX parkour mjlab + depth `front_depth` (`mjlab_stair_policy.py`) |
| `rpl` | `/tmp/rpl_lane.yaml` (externe) ou `configs/rpl_lane.yaml` | lane RPL amazon-far : ONNX `rpl_holosoma_model_19999.onnx`, obs `[1,5761]+[1,575]`, depth 2 caméras 27×48, spawn au sol `z=0,78`, `vy` forcé à 0 (`rpl_lane.py`). Scène : `scene/rpl_terrain_29dof.xml` (floor + obstacles du parcours RPL, include `g1_29dof_freebase_local.xml`) |
| `rpl` (43 dof) | `configs/rpl_lane_43dof.yaml` | idem, scène `scene/rpl_terrain_43dof.xml` (include `g1_43dof_freebase_local.xml` = G1 29 dof + 2 mains 7 dof, 43 moteurs). La policy ne pilote que les 29 joints du contrat (remapping par nom `BODY_JOINT_NAMES` dans `rpl_lane.py`/`deploy_mujoco_pad.py`) ; les 14 moteurs des mains restent à `ctrl=0`. **Ne pas utiliser `g1_*_freebase_local.xml` directement comme scène : pas de sol, le robot tombe** |

## Logs / événements

- `[SCRIPT] t=… cmd=[vx,vy,wz] target=… pos=[x,y,z] v=… wz=… esc: H=… cam: d_min=…` : 1 Hz
- `[RPL] …` (10 Hz) / `[MJSTAIR] …` : état policy (z, cmd, stand, max|act|)
- `[PAD] …` : appuis manette (edge-triggered) · `[CHUTE] z<0.40` · `[FREIN]` ·
  `[GARDIEN]`/`[ESCALIER]` (plafond `vx` devant un obstacle ; RB outrepasse) ·
  `[CAM]` · `[DÉRIVE]` · `[ATTENTION]`

## Scène métro « rico » (`scene/`)

Scène exportée d'Isaac Sim (gare « Bureau des objets trouvés »), déplacée depuis le
Bureau. Fichiers :

```
scene/
├── rico_scene.xml                  # scène complète (props libres + cloth, nq≈2101)
├── rico_scene_sac_rigide.xml       # variante sacs rigides
├── rico_scene_static.xml           # props soudés (générée, voir ci-dessous)
├── rico_scene_g1.xml               # G1 + scène complète  (nq=2101, RTF≈0,025 -> trop lent)
├── rico_scene_g1_static.xml        # G1 + scène static   (nq=36,  RTF≈0,35 -> teleop OK)
├── rico_scene_g1_43dof_static.xml  # G1 43 dof (2 mains 3 doigts) + scène static (nq=50) — avec configs/rpl_lane_43dof.yaml
├── g1_29dof_freebase_local.xml     # G1 freebase, meshdir=assets, meshes via assets/g1_meshes
├── assets/g1_meshes -> symlink     # vers thirdparty holosoma (RPL), 72 Mo non copiés
└── make_static_scene.py            # régénère rico_scene_static.xml depuis rico_scene.xml
```

Points clés :

- Le G1 est inclus **en premier** dans `rico_scene_g1*.xml` : freebase en `qpos[0:7]`,
  29 joints en `qpos[7:36]`, 35 actuateurs en `ctrl[0:35]` (6 factices en tête, comme
  la scène RPL d'origine). Les slices du harness sont bornées (`qpos[7:7+NDOF]`).
- Spawn : `PAD_SPAWN_XY="32,0"` = centre du hall (sol `Sol_c3` : x∈[25,39], y∈[-2,2], z=0).
- **Pourquoi la scène complète « ne bouge pas »** : 80 ms de physique par pas de 2 ms
  (RTF ≈ 0,025) → le robot avance de ~2 cm/s en temps wall. Utilise la variante
  `rico_scene_g1_static.xml` pour piloter (testé : spawn 32,0 → x=38,3 au stick haut,
  z stable 0,76, pas de chute).
- Régénérer la variante static : `~/unitree_env/bin/python scene/make_static_scene.py scene/rico_scene.xml scene/rico_scene_static.xml`
- Viewer de la scène seule : `DISPLAY=:1 ~/unitree_env/bin/python -m mujoco.viewer scene/rico_scene.xml`

## Vérifications effectuées (run automatisé, log `/tmp/rpl_pad_test2.log`)

- Spawn au sol z=0,78 → stable 0,74–0,76, pas de chute ; boucle **50 Hz exact**
  (500 Hz physique × décimation 10) ; inférence ONNX **moy ≈ 1,45 ms** (p95 ≈ 2,7 ms).
- Stick haut (ly brut −1) → `vx=+1,00`, avance ; stick bas (ly +0,9) → `vx=−0,88`,
  recule (dx −10,5 m) ; neutre → arrêt.
- rx gauche → `wz ≈ +0,81 rad/s`, rx droite → `wz ≈ −0,71`, robot debout au relâché.
- **L2** enfoncé pendant la marche → `[PAD] A/L2 → arrêt doux`, cible → 0 en ~0,3 s,
  robot immobilisé sans bascule (bind L2 = axe 2 ajouté dans `deploy_mujoco_pad.py`).

## Crouch + SCAN sans manette (headless / viewer)

```bash
cd ~/unitree/unitree_rl_gym
# test automatisé headless (dry-run tenseurs + sim 4 phases, crouch jusqu'à 0,45 m par défaut)
MUJOCO_GL=egl OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 \
  ~/unitree_env/bin/python deploy/deploy_mujoco/test_crouch_and_locomotion_headless.py --mode both
# démo visuelle interactive dans le viewer MuJoCo (sans manette)
DISPLAY=:1 PYTHONPATH=deploy/deploy_mujoco OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 \
  ~/unitree_env/bin/python deploy/deploy_mujoco/demo_crouch_scan_viewer.py --config configs/rpl_lane_43dof.yaml --auto
```

- `RplLane.step` accepte `base_height` / `waist_dofs` / `stand` optionnels (défauts =
  prod inchangée) ; bornes dans `configs/rpl_lane_43dof.yaml` (`min_cmd_height: 0.40`,
  `max_waist_yaw: 0.50`, …). Verrou crouch ≠ walk : marche refusée tant que `h < 0.70 m`.
- Limites mesurées (43 dof) : crouch stable jusqu'à h=0,30 m, chute à 0,25 ;
  **0,40 m recommandé** en opération. SCAN = `command_waist_dofs[0]` ±0,5 rad
  (pas de moteur de cou ; caméras fixées sur `torso_link`).
- Touches démo viewer : `1` stance · `2` walk · `3` crouch · `4` SCAN · `5` remontée ·
  `6` test verrou · `r` auto · `l` boucle · `q` quitte. Détails : `docs/02_COMMANDES.md`.

## Autres fichiers du dossier

- `deploy_mujoco.py` : script officiel (sans manette) · `deploy_mujoco_zqsd.py` : clavier ZQSD
- `joystick_discover.py` : découverte axes/boutons manette
- `rpl_lane.py` / `mjlab_stair_policy.py` : contrats des lanes rpl / mjlab_stair
- `demo_crouch_scan_viewer.py` : démo viewer crouch+SCAN sans manette
- `test_crouch_and_locomotion_headless.py` : test headless (dry-run + sim, phases P1-P4)
- `export_14250.py` : export JIT mean de l'acteur (lane isaac) · `PORT_CONTRACT.md` : contrat des lanes
- `configs/` : yaml des lanes · `resources/`, `policies/` : modèles
