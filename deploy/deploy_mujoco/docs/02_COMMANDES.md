# 02 — Exécution et comportements du système

Ce document décrit les procédures de lancement, les commandes interactives et les comportements dynamiques du simulateur.

## 1. Lancement complet en 4 terminaux (scène métro avec objets mobiles)

Ouvrir 4 terminaux distincts :

**Terminal 1 — Service Ultraleap et visualiseur (réveil des LEDs infrarouges) :**
```zsh
sudo systemctl restart ultraleap-hand-tracking-service
source ~/unitree/unitree_rl_gym/deploy/deploy_mujoco/venv/bin/activate
python ~/leapc-python-bindings/examples/visualiser.py
```
*(Les LEDs infrarouges du Leap Motion restent éteintes tant qu'un client n'ouvre pas le flux ; vérifier que les mains apparaissent dans le visualiseur.)*

**Terminal 2 — Publisher ROS 2 Leap Motion (poignets et 3 doigts) :**
```zsh
cd ~/unitree/unitree_rl_gym/deploy/deploy_mujoco
source venv/bin/activate
source /opt/ros/humble/setup.zsh
python leap_ros_publisher.py
```

**Terminal 3 — Publisher ROS 2 Webcam MediaPipe (épaules et coudes) :**
```zsh
cd ~/unitree/unitree_rl_gym/deploy/deploy_mujoco
source venv/bin/activate
source /opt/ros/humble/setup.zsh
python arm_ros_publisher.py
```

**Terminal 4 — Simulation MuJoCo :**
```zsh
cd ~/unitree/unitree_rl_gym/deploy/deploy_mujoco
source venv/bin/activate
source /opt/ros/humble/setup.zsh
PAD_SCENE=scene/rico_scene_g1_43dof_canette_mobile.xml PAD_SPAWN_XY="32,0" python run_sim.py
```

## 2. Variantes de lancement de `run_sim.py`

Toujours exécuter depuis `~/unitree/unitree_rl_gym/deploy/deploy_mujoco` avec `venv` activé :

```zsh
# Mode complet : locomotion RL + bras webcam + mains Leap Motion (--only all par défaut)
PAD_SCENE=scene/rico_scene_g1_43dof_canette_mobile.xml PAD_SPAWN_XY="32,0" \
  python run_sim.py

# Locomotion manette seule (aucune dépendance ROS 2)
python run_sim.py configs/rpl_lane_43dof.yaml --only locomotion

# Scène métro statique (sans objets mobiles)
PAD_SCENE=scene/rico_scene_g1_43dof_static.xml PAD_SPAWN_XY="32,0" \
  python run_sim.py configs/rpl_lane_43dof.yaml

# Bras seuls ou mains seules (racine du robot figée en l'air à PAD_SPAWN_XY)
PAD_SCENE=scene/rico_scene_g1_43dof_canette_mobile.xml PAD_SPAWN_XY="35.15,1.42" \
  python run_sim.py --only arms
```

### Choix des scènes et repères de spawn
| Scène / Repère | Valeur | Description |
|---|---|---|
| Scène objets mobiles | `PAD_SCENE=scene/rico_scene_g1_43dof_canette_mobile.xml` | Métro Rico 43 DDL avec objets manipulables (`<freejoint>`). |
| Scène statique | `PAD_SCENE=scene/rico_scene_g1_43dof_static.xml` | Métro Rico 43 DDL sans objets mobiles. |
| Terrain RPL | `configs/rpl_lane_43dof.yaml` (sans `PAD_SCENE`) | Sol plat + escaliers, pierres et pente (`scene/rpl_terrain_43dof.xml`). |
| Centre du hall | `PAD_SPAWN_XY="32,0"` | Spawn par défaut dès que `"rico_scene"` est dans le nom du XML. |
| Poste sac rigide | `PAD_SPAWN_XY="35.15,1.42"` | Repère `Poste_manipulation` devant le banc du sac rigide. |
| Départ quai | `PAD_SPAWN_XY="-12.5,5.6"` | Repère `Depart_facile` sur le quai. |

*(Ne jamais utiliser `rico_scene_g1.xml` complet, ~40× trop lent avec un RTF ≈ 0,025, ni charger `g1_43dof_freebase_local.xml` seul qui ne contient pas de sol.)*

## 3. Comportements du système en exécution

### A. Bascule temporisée de 3 secondes (`B`) et transition sans à-coup
- L'appui sur **`B`** (fenêtre MuJoCo active) déclenche un **compte à rebours de 3 secondes** affiché dans le terminal (`[MODE] Passage en ... dans 3s — mets-toi en place...`, puis `3... 2... 1...`).
- Un second appui sur **`B`** pendant le décompte annule le changement de mode.
- À la fin des 3 secondes lors du passage en **Mode Manipulation (`B ON`)**, `arbiter.arm_targets` et `ManipBrasController.sync_from_qpos()` s'initialisent sur les angles réels actuels du robot (`d.qpos`), puis convergent vers la consigne webcam via un filtre EMA (`alpha = 0.45`) et un limiteur de vitesse (`1,8 rad/s`) afin d'éviter tout mouvement brusque.

### B. Suivi direct des bras parallèle au buste (sans calibration)
- **Aucune calibration (`Q` / `A`) n'est nécessaire :** dès le démarrage de `arm_ros_publisher.py`, les angles sont calculés en continu et publiés sur `/arm_pose/{left,right}/joints`.
- **Planarité stricte :** seuls `shoulder_pitch` (élévation avant/arrière) et `elbow_joint` (flexion du coude) suivent l'opérateur. `shoulder_roll` (`+0,08 rad` à gauche, `-0,08 rad` à droite) et `shoulder_yaw` (`0,0 rad`) restent figés pour maintenir les bras parallèles au torse et éliminer les croisements de bras.
- **Positionnement recommandé :** se placer globalement face à la webcam avec les deux épaules visibles dans le cadre.

### C. Mode Manipulation (`B ON`) vs Mode Mobile (`B OFF`)
- **Mode Manipulation (`B ON`, actif par défaut si `--only all` / `arms` / `hands`) :**
  - `LocomotionController.manip_lock = True` force les vitesses de déplacement à zéro (`target_cmd = 0`, `stand = 0`) : le robot reste en équilibre stationnaire sur place avec frein de station.
  - `RplLane.mask_arms_obs = True` masque les 14 DDL des bras dans l'observation envoyée à la policy ONNX : la policy ne réagit pas aux mouvements des bras et maintient le bassin droit.
  - Seul l'**accroupissement** (`Y` / `LB` sur manette ou flèches `↑` / `↓` au clavier) reste actif.
- **Mode Mobile (`B OFF`) :**
  - La manette pilote la marche (`vx`, `wz`), la policy RL gère l'équilibre et le balancier naturel des bras/poignets, et les consignes webcam/Leap sont ignorées.

### D. Verrou d'accroupissement (`crouch ≠ walk`)
- Tant que la hauteur cible du bassin est inférieure à `0,70 m` ou que `|waist_yaw| > 0,10 rad`, `RplLane.step()` force `stand = 0` et annule les commandes de déplacement `vx` et `wz`.

## 4. Contrôles clavier et mapping manette

### Clavier (fenêtre 3D MuJoCo active)
| Touche | Action |
|---|---|
| **`B`** | Déclenche le compte à rebours de **3 secondes** avant bascule entre Mode Manipulation (`B ON`) et Mode Mobile (`B OFF`), ou annule le décompte en cours. |
| **Flèche `↑` / `↓`** | Ajuste la hauteur cible du bassin (`±0,02 m`, bornes `0,40–0,80 m`). |
| **`L` / `M`** | Simule les boutons manette `Y` (−5 cm) / `LB` (+5 cm) en mode manipulation (utile avec `PAD_ALLOW_NO_PAD=1`). |
| **`W`** | Active ou désactive le suivi Leap Motion des **poignets** (les 3 doigts restent actifs). |
| **`O` / `F` / `N`** | Calibration Leap Motion : mains ouvertes (`O`) / poings fermés (`F`) / poignets neutres (`N`). |

### Manette Xbox Series X
- **Stick gauche haut/bas :** avancer/reculer (`vx ∈ [-1.0, +1.0] m/s`, rampe `3 m/s²`).
- **Stick droit gauche/droite :** rotation sur place (`wz ∈ [-1.0, +1.0] rad/s`).
- **D-pad :** consignes fixes (`+0,5 / -0,4 m/s`, `±0,4` latéral).
- **`L2` ou `A` :** arrêt doux · **`X` :** frein de station anti-dérive (actif par défaut).
- **`Y` (bouton 3) / `LB` (bouton 4) :** accroupissement `−5 cm` / remontée `+5 cm` (actifs uniquement en mode manipulation `B ON`).
- **`RB` :** outrepasse le gardien d'obstacles · **`Start` :** quitte la simulation.

## 5. Variables d'environnement

| Variable | Rôle |
|---|---|
| `PAD_CONFIG=<yaml>` | Fichier YAML de configuration (défaut : `configs/rpl_lane_43dof.yaml`). |
| `PAD_SCENE=<xml>` | Chemin vers le fichier XML de scène MuJoCo (relatif à `deploy_mujoco/` ou absolu). |
| `PAD_SPAWN_XY="x,y"` | Coordonnées de spawn au sol (défaut `32,0` sur `rico_scene`, sinon `spawn_xy` du YAML). |
| `ARM_CAM_INDEX=<int>` | Index de la caméra OpenCV utilisée par `arm_ros_publisher.py` (défaut `0`). |
| `POSE_MODEL_PATH=<path>` | Chemin explicite vers `pose_landmarker_lite.task`. |
| `PAD_HEAD_CAM=1` | Active le rendu de la caméra tête et le gardien d'escaliers (désactivé par défaut pour préserver les FPS). |
| `PAD_ALLOW_NO_PAD=1` | Autorise le lancement sans manette physique (`cmd = 0`, robot en stance debout). |
| `PAD_MANIP_LOCK=1` | Force le verrou manipulation (stance + crouch) même sans module bras/mains. |
| `SDL_VIDEODRIVER=x11` / `PAD_NO_SDL_DUMMY=1` | À utiliser si les axes de la manette restent bloqués à `0`. |
| `OMP_NUM_THREADS=1`, `ORT_NUM_THREADS=1` | Limite le nombre de threads CPU pour stabiliser la boucle 50 Hz. |

## 6. Tests automatisés crouch/SCAN et dépannage rapide

### Scripts de validation sans manette (`dev/`)
```zsh
# Test headless EGL (paliers de hauteur + balayage waist_yaw)
MUJOCO_GL=egl OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 \
  ./venv/bin/python dev/test_crouch_and_locomotion_headless.py \
  --mode both --config configs/rpl_lane_43dof.yaml --crouch-min 0.45 --log /tmp/log_crouch045.csv

# Démo visuelle interactive
DISPLAY=:1 OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 \
  ./venv/bin/python dev/demo_crouch_scan_viewer.py \
  --config configs/rpl_lane_43dof.yaml --auto
```

| `h_cmd` | `z` pelvis min | Chute | Verdict |
|---|---|---|---|
| `0,50 m` | `0,494 m` | Non | Stable |
| `0,40 m` | `0,391 m` | Non | Plancher opérationnel recommandé |
| `0,30 m` | `0,313 m` | Non | Plancher physique limite |
| `0,25 m` | `~0,30 m` | **Oui** | Chute + auto-collision main |

### Dépannage rapide
- **LEDs infrarouges du Leap Motion éteintes / visualiseur vide :** redémarrer `ultraleap-hand-tracking-service` puis relancer `visualiser.py` pour ouvrir le flux USB.
- **Objets mobiles téléportés en `(0, 0, 0)` :** vérifier que `RplLane.spawn()` dans `rpl_lane.py` exécute `d.qpos[7:] = self.m.qpos0[7:]` (et non `= 0.0`).
- **Le robot ne suit pas les bras :** vérifier dans le terminal de `run_sim.py` que les logs affichent `[BRAS] G[ACT]` (et non `G[FIG]`, qui indique qu'aucun message ROS n'est reçu) et que le mode manipulation (`B ON`) est actif.