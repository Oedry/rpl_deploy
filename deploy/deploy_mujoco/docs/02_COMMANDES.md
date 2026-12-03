# 02 — Commandes de lancement et options

Toujours se lancer depuis `deploy/deploy_mujoco` (les chemins `configs/`, `scene/`,
`policies/` sont relatifs à ce dossier, ou résolus via `LEGGED_GYM_ROOT_DIR`), avec
un environnement Python actif (`source venv/bin/activate` ou `source ~/unitree_env/bin/activate`) :

```bash
cd ~/unitree/unitree_rl_gym/deploy/deploy_mujoco
```

## Point d'entrée principal : `run_sim.py`

```bash
# locomotion manette seule (équivalent de l'ancien deploy_mujoco_pad.py)
PYTHONPATH=../.. OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 \
  python run_sim.py configs/rpl_lane_43dof.yaml --only locomotion
# mode complet : locomotion + mains Leap Motion (ROS 2 requis)
PYTHONPATH=../.. python run_sim.py configs/rpl_lane_43dof.yaml            # = --only all
# scène métro rico 43 dof (spawn auto 32,0) : défaut quand la config est 43dof
PYTHONPATH=../.. python run_sim.py configs/rpl_lane_43dof.yaml --only all
# variante explicite :
PAD_SCENE=scene/rico_scene_g1_43dof_static.xml PAD_SPAWN_XY="32,0" \
  PYTHONPATH=../.. python run_sim.py configs/rpl_lane_43dof.yaml
```

### Clavier (fenêtre 3D MuJoCo active)

| Touche | Action |
|---|---|
| **`B`** | Verrouille/libère les **bras** (épaules+coudes, posture `ARM_MANIP_POSE`). Quand verrouillés → **mode manipulation** : locomotion verrouillée (voir ci-dessous) |
| **Flèche `↑` / `↓`** | Hauteur cible du bassin (accroupissement), ±0,02 m par appui, bornes `min_cmd_height`/`max_cmd_height` (0,40–0,80 m) |
| **`L` / `M`** | Simulent les **boutons manette Y / LB** (crouch −5 cm / +5 cm) — pour tester sans manette (`PAD_ALLOW_NO_PAD=1`). Non réservées par le viewer MuJoCo |
| **`W`** | Active/coupe le pilotage Leap des **poignets** (3 doigts restent actifs) |
| **`O` / `F` / `N`** | Calibration Leap : mains ouvertes / poings fermés / poignets neutres |

### Mode manipulation stabilisé (verrou locomotion)

Quand les bras sont verrouillés (`B`, OFF par défaut — `B` pour verrouiller,
`PAD_MANIP_LOCK=1` pour forcer dès le lancement) :
`LocomotionController.manip_lock=True` → `target_cmd` forcé à 0 (la manette est
ignorée pour le déplacement) et la policy appelée avec `stand=0` (`RplLane.step`) :
le robot reste en **stance** sur place, aucune bascule arrière pendant la
manipulation fine. Seul l'**accroupissement** reste commandable : manette
**`Y` = −5 cm / `LB` = +5 cm** (edge-triggered, ignorés hors mode manip) ou
flèches `↑`/`↓` au clavier. Le verrou crouch≠walk de `RplLane.step` s'applique aussi :
sous 0,70 m, stand forcé à 0 et `vx/wz` annulés. `B` à nouveau libère bras **et**
locomotion.

> Note penché arrière : en mode manipulation (`B`), les **14 DDL des bras sont masqués
> dans l'obs de la policy** (`RplLane.mask_arms_obs=True`) : la policy les croit en pose
> nominale et ne réagit plus à leurs mouvements → le **bassin reste droit même quand les
> bras/poignets bougent** (mesuré : poignets à −0,6 rad → pitch +0,019 rad stable, vs
> −0,050 sans masque). Les vrais bras continuent de bouger librement (Leap via l'arbiter).
> Limite : la policy ne compense pas le vrai couple des bras — mouvements très amples/
> rapides des bras → résiduel ; s'accroupir (`L`/`M`) élargit alors la base d'appui.
> Le log `[LOCO]` affiche `pitch=` en direct. Hors mode manip, aucun masque (prod inchangé).

## Variante historique : téléop manette seule (`dev/deploy_mujoco_pad.py`)
Les scripts de test/démo personnels vivent dans `dev/` :

## Choisir le robot (mains) et l'environnement

| Robot | Config | Scène par défaut (dans le yaml) | Métro « rico » |
|---|---|---|---|
| G1 **29 dof** (gant, masse contrat) | `configs/rpl_lane.yaml` | `scene/rpl_terrain_29dof.xml` | `PAD_SCENE=scene/rico_scene_g1_static.xml` |
| G1 **43 dof** (2 mains **3 doigts**, 7 dof/main) | `configs/rpl_lane_43dof.yaml` | `scene/rpl_terrain_43dof.xml` | `PAD_SCENE=scene/rico_scene_g1_43dof_static.xml` |

### Terrain RPL (défaut, sol + obstacles : escaliers, pierres, pente) — via `dev/deploy_mujoco_pad.py`
```bash
# 43 dof (mains 3 doigts)
PYTHONPATH=../.. PAD_CONFIG=configs/rpl_lane_43dof.yaml OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 \
  python dev/deploy_mujoco_pad.py
# 29 dof
PYTHONPATH=../.. PAD_CONFIG=configs/rpl_lane.yaml OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 \
  python dev/deploy_mujoco_pad.py
```

### Métro « rico » (spawn au centre du hall : PAD_SPAWN_XY="32,0")
```bash
# 43 dof + métro
PYTHONPATH=../.. PAD_CONFIG=configs/rpl_lane_43dof.yaml \
  PAD_SCENE=scene/rico_scene_g1_43dof_static.xml PAD_SPAWN_XY="32,0" \
  OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 python dev/deploy_mujoco_pad.py
# 29 dof + métro
PYTHONPATH=../.. PAD_CONFIG=configs/rpl_lane.yaml \
  PAD_SCENE=scene/rico_scene_g1_static.xml PAD_SPAWN_XY="32,0" \
  OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 python dev/deploy_mujoco_pad.py
```
> Toujours utiliser la variante `*_static` (RTF≈0,35). La scène complète
> `rico_scene_g1.xml` est ~40× trop lente (RTF≈0,025).

## Variables d'environnement utiles

| Variable | Effet |
|---|---|
| `PAD_CONFIG=<yaml>` | fichier de config (relatif à `configs/` ou absolu) |
| `PAD_SCENE=<xml>` | surcharge la scène du yaml (relatif au dossier du script) |
| `PAD_SPAWN_XY="x,y"` | point de spawn (lane rpl ; défaut `spawn_xy` du yaml) |
| `PAD_CAM_VIEW=0` | désactive la fenêtre stream caméra tête |
| `PAD_STAIR_TEST=1` + `PAD_TEST_VX=0.6` | pilotage auto constant (test sans toucher la manette) |
| `SDL_VIDEODRIVER=x11` / `PAD_NO_SDL_DUMMY=1` | si les axes restent figés à 0 (piège SDL « dummy ») |
| `PAD_ALLOW_NO_PAD=1` | aucune manette requise : pad factice (cmd=0), le robot reste en **stance debout** (frein de station actif) |
| `PAD_MANIP_LOCK=1` | force le **mode manipulation** (bras verrouillés + `manip_lock`) même sans module mains : stance seule + crouch `L`/`M`/`↑`/`↓` actifs — pour tester sans manette ni Leap |
| `OMP_NUM_THREADS=1`, `ORT_NUM_THREADS=1` | 1 thread CPU : boucle policy 50 Hz stable |

## Mapping manette (Xbox Series X vérifié)
- Stick gauche haut/bas : avancer/reculer (`vx` ∈ ±1.0 m/s, rampe 3 m/s²)
- Stick gauche gauche/droite : strafe `vy` (coupé en lane rpl, `max_cmd[1]=0`)
- Stick droit gauche/droite : yaw `wz` (±1.0 rad/s)
- **L2** ou **A** : arrêt doux · **X** : frein de station anti-dérive (ON par défaut)
- **RB** : outrepasse le gardien d'obstacles · **Start** : quitter
- **Y (bouton 3) = s'accroupir −5 cm · LB (bouton 4) = remonter +5 cm** — uniquement
  en **mode manipulation** (bras verrouillés, touche `B`) ; ignorés quand le robot marche
- D-pad : cibles fixes (+0.5 / −0.4 m/s, ±0.4 latéral)

## Crouch + SCAN sans manette (headless et viewer interactif)

La lane RPL accepte désormais des commandes optionnelles de **hauteur**
(`command_base_height`, échelle 2.0) et de **taille** (`command_waist_dofs`,
[yaw, roll, pitch]) via `RplLane.step(d, cmd, base_height=..., waist_dofs=...,
stand=...)` — sans ces arguments, le comportement est strictement celui de la
téléop manette (hauteur figée 0,75 m, waist 0, auto-walk one-way).
Bornes dans `configs/rpl_lane_43dof.yaml` : `default_cmd_height: 0.75`,
`min_cmd_height: 0.40`, `max_cmd_height: 0.80`, `max_waist_yaw: 0.50`
(repli sûr `config.get` si absentes). **Verrou crouch ≠ walk** intégré à
`RplLane.step` : tant que `h < 0.70 m` ou `|waist_yaw| > 0.10 rad`, `stand=0`
forcé et `vx/wz` annulés.

### Test automatisé headless (sans écran, EGL) — `dev/test_crouch_and_locomotion_headless.py`
```bash
cd ~/unitree/unitree_rl_gym/deploy/deploy_mujoco
MUJOCO_GL=egl OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 \
  ~/unitree_env/bin/python dev/test_crouch_and_locomotion_headless.py \
  --mode both --config configs/rpl_lane_43dof.yaml --crouch-min 0.45 --log /tmp/log_crouch045.csv
# --mode dry-run (tenseurs/sensibilité ONNX seul) | --mode sim | --crouch-min 0.40/0.35/0.30
```
Séquence : P1 stance → P2 walk fwd/back/yaw → P3 crouch par paliers + SCAN
(waist ±0,5 rad) + remontée → P4 test du verrou (marche refusée tant que h<0,70).
Log CSV : consigne, actions (min/max/sat/NaN), x/y/z, roll/pitch/yaw, contacts
pieds, auto-collisions mains, `waist_yaw_q`.

### Démo visuelle interactive (viewer MuJoCo, sans manette) — `dev/demo_crouch_scan_viewer.py`
```bash
cd ~/unitree/unitree_rl_gym/deploy/deploy_mujoco
DISPLAY=:1 OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 \
  ~/unitree_env/bin/python dev/demo_crouch_scan_viewer.py \
  --config configs/rpl_lane_43dof.yaml --auto
# options : --crouch-min 0.45 | --loop | --headless (sans écran) | --log /tmp/demo.csv
# touches (sans --auto) : 1=stance 2=walk 3=crouch 4=SCAN 5=remontée 6=test verrou
#                         r=séquence auto  l=boucle  q=quitte
```
> Piège : `import mujoco` seul ne charge pas `mujoco.viewer` → le script fait
> `import mujoco.viewer` explicitement. Si le viewer échoue au lancement GL :
> `MUJOCO_GL=glfw` (ou `egl`) avec `DISPLAY=:1`.

### Limites mesurées (sim MuJoCo 43 dof, paliers de 0,05 m, maintien 3 s)
| `h_cmd` | z pelvis min | chute | |action|max | verdict |
|---|---|---|---|---|---|
| 0,50 | 0,494 m | non | 5,6 | stable |
| 0,45 | 0,441 m | non | 6,2 | stable |
| 0,40 | 0,391 m | non | 6,9 | **recommandé** |
| 0,35 | 0,348 m | non | 7,4 | OK |
| 0,30 | 0,313 m | non | 7,9 | plancher physique |
| 0,25 | ~0,30 m | **oui** | 8,1 | chute + auto-collision main |

SCAN validé en crouch : `waist_yaw_q` suit ±0,50 rad, z/pitch stables, pieds au
sol (≥2 contacts), dérive < 1 cm, 0 auto-collision main. La tête n'a **pas de
moteur de cou** : les 3 caméras sont fixées sur `torso_link` → le balayage passe
par `command_waist_dofs[0]` (yaw de taille), pas par un joint de cou.

## Dépannage rapide
- `[PAD] ERREUR : aucune manette détectée` malgré `/dev/input/js0` → `sudo usermod -aG input $USER` + reconnexion.
- Axes à 0 → `SDL_VIDEODRIVER=x11` (ou `PAD_NO_SDL_DUMMY=1`).
- `The camera "d435i_rgb" does not exist` → normal hors scène caméra ; les yaml rpl
  mettent déjà `camera_name: head_camera` (sinon le gardien d'escalier est off).
- Robot qui tombe dans le vide → mauvaise scène : ne jamais utiliser
  `g1_29dof_freebase_local.xml` / `g1_43dof_freebase_local.xml` directement
  (pas de sol) ; passer par `rpl_terrain_*.xml` ou `PAD_SCENE=rico_scene_g1_*_static.xml`.
- Robot instable en 43 dof → vérifier que `scene/g1_43dof_freebase_local.xml` est
  bien la version patchée (doigts 0,01 kg, gant `rubber_hand` sans geom, masse 2,5 kg).

## Contrôleur fastsac (format: "fastsac", 29 DDL)

```bash
python3 run_sim.py configs/fastsac_43dof.yaml --only all          # terrain
PAD_SCENE=scene/rpl_terrain_43dof.xml PAD_SPAWN_XY="0,0" python3 run_sim.py configs/fastsac_43dof.yaml
PAD_SPAWN_XY="32,0" python3 run_sim.py configs/fastsac_43dof.yaml  # métro rico
```

Différences avec RPL (détail + mesures : `docs/FASTSAC_INTEGRATION.md`) :
- **pas de recul** : vx clampé à [0, 0,5] m/s ; vy ±0,4 ; wz ±0,8 ;
- **pas de crouch / waist / stand** : les flèches `↑/↓` et `Y/LB` n'ont aucun
  effet (avertissement unique `[FASTSAC]`) ; en mode manip (`B`), cmd=0 = stance ;
- **frein de station OFF par défaut** (bouton X pour le réactiver) ;
- **gains PD depuis l'ONNX** (`kp/kd` en métadonnées, vérifiés vs YAML) ;
- limite connue : dérive latérale ~0,2-0,3 m/s à pleine vitesse sur terrain.

## Capteurs sim + caméra virtuelle (additif, tout OFF par défaut)

Variables d'environnement de `ros2_sensors.py` (activé par `SIM_ROS2_SENSORS=1`) :

| Variable | Effet |
|---|---|
| `SIM_USE_SIM_TIME=1` | stamps messages/TF en temps simulé + publication `/clock`, cadences capteurs en temps simulé |
| `SIM_PUBLISH_ODOM=1` | TF vérité terrain `odom -> base_link` ; `SIM_ODOM_NOISE` / `SIM_ODOM_NOISE_SEED` pour bruiter |
| `SIM_CAM_TF_AT_RENDER=1` | TF caméra au stamp exact de l'image (défaut ON si `SIM_USE_SIM_TIME=1`) |

Caméra virtuelle (place le robot, pose caméra par cinématique, refuse les
poses impossibles) :

```bash
# hors ligne (fichiers keyframes), sans ROS
python3 virtual_camera/runner.py --scene scene/scenario_carton_degage.xml \
  --controller fastsac --poses "1.0,0,0; 1.5,0.5,1.57" \
  --out reconstruction/exports/keyframes

# tests
python3 -m pytest virtual_camera/tests -q

# benchmarks C.1/C.3 (rendu GL : conteneur g1_simulation)
docker compose -f deploy/deploy_mujoco/docker/compose.yaml run --rm g1_simulation \
  python3 deploy/deploy_mujoco/virtual_camera/benchmarks/c1_equivalence_rendu.py
docker compose -f deploy/deploy_mujoco/docker/compose.yaml run --rm g1_simulation \
  python3 deploy/deploy_mujoco/virtual_camera/benchmarks/c3_nettete_marche.py

# benchmark C.2 (marche fastsac headless, sans GL)
python3 virtual_camera/benchmarks/mesure_marche_fastsac.py --cibles 1.0,1.5,2.0 \
  --reps 5 --vx 0.2 --out reconstruction/exports/mesures/c2_marche_vx02.json
```

Attention : **arrêt post-marche fastsac non fiable à vx >= 0.3** (dérive
résiduelle, voire non-arrêt à 0.5) — cf. `docs/CAMERA_VIRTUELLE_RAPPORT.md`.
