# 03 — Contexte, architecture et choix de conception

Document de référence pour reprendre le projet dans une autre discussion.

## 1. Qu'est-ce que c'est

Déploiement **sim2sim MuJoCo** de la policy RPL ([amazon-far/RPL](https://github.com/amazon-far/RPL))
sur le robot Unitree **G1**, via le harness de téléop manette
`deploy_mujoco_pad.py` (pygame/SDL) du repo `unitree_rl_gym`. La policy est un
**student ONNX** distillé depuis le teacher Holosoma, avec perception depth
(2 caméras tête) — contrat répliqué à l'identique depuis `RPL/rpl_sim2sim`.

## 2. Contrat de la policy (ne pas casser)

- ONNX `policies/rpl_holosoma_model_19999.onnx` : entrées `actor_obs_lower_body`
  `[1,5761]` + `actor_obs_upper_body` `[1,575]`, sortie `actions` `[1,29]`.
- Obs acteur = 115 termes (ordre `inference_presets.py`) × historique 5 → 575 ;
  perception = 2 caméras depth 240×135 → redimensionnées 48×27, clip [0.1, 2.0] m,
  normalisées, delay 1 frame, push tous les 5 ticks → 2×2592×2 = 5184 ;
  commande lin vel 2 → total lower = 575+5184+2 = **5761**.
- Boucle **50 Hz** = 500 Hz physique (`simulation_dt: 0.002`) × `control_decimation: 10`.
- Action : `q_target = STAND + 0.25 * action`, clip ±100, PD avec `RPL_KP`/`RPL_KD`
  (29 valeurs, ordre XML), `vy` forcé à 0, spawn au sol `z=0.78`, policy active dès t=0.
- **La policy ne pilote que 29 DDL** (sortie [1,29]) — les degrés de liberté des
  mains ne sont jamais vus ni commandés.
- **Extensions optionnelles de `RplLane.step`** (rétrocompatibles, défauts = prod) :
  `base_height` (m, clampé `[min_cmd_height, max_cmd_height]`, obs = h×2.0),
  `waist_dofs` (3, [yaw, roll, pitch], yaw clampé ±`max_waist_yaw`), `stand`
  (0/1 forcé ; `None` = auto-walk one-way historique). **Verrou crouch ≠ walk** :
  si `h < default_cmd_height − 0.05` ou `|waist_yaw| > 0.10` → `stand=0` forcé et
  `vx/wz` annulés. Bornes dans `configs/rpl_lane_43dof.yaml`
  (`default_cmd_height: 0.75`, `min_cmd_height: 0.40`, `max_cmd_height: 0.80`,
  `max_waist_yaw: 0.50` ; repli sûr si absentes). Validé headless : crouch
  stable jusqu'à h=0,30 m (z≈0,31), chute à 0,25 ; SCAN waist ±0,5 rad stable
  accroupi (caméras fixées sur `torso_link`, aucun DOF de cou). Voir
  `docs/02_COMMANDES.md` pour les commandes des scripts de test/démo.

## 3. Architecture du package

```
unitree_rl_gym/
├── legged_gym/__init__.py        # fournit LEGGED_GYM_ROOT_DIR (PYTHONPATH=../..)
└── deploy/deploy_mujoco/
    ├── run_sim.py                # POINT D'ENTRÉE UNIQUE (--only locomotion|hands|all)
    ├── arbiter.py                # JointArbiter : fusion locomotion / verrou bras / mains
    ├── controllers/
    │   ├── locomotion.py         # manette + frein + gardien + policy RPL (manip_lock)
    │   └── hands_leap.py         # Leap Motion (ROS 2) : 14 doigts + 6 poignets
    ├── utils/math_tools.py       # pd_control, quat, slew...
    ├── leap_ros_publisher.py     # publisher ROS 2 /leap_motion/* (terminal 1)
    ├── rpl_lane.py               # classe RplLane : contrat ONNX + obs + depth
    │                             #   + step(base_height, waist_dofs, stand) optionnels
    ├── dev/                      # scripts perso de test/démo (pad, headless, zqsd, export...)
    ├── configs/rpl_lane.yaml         # robot 29 dof, scène rpl_terrain_29dof.xml
    ├── configs/rpl_lane_43dof.yaml   # robot 43 dof, scène rpl_terrain_43dof.xml
    ├── policies/*.onnx           # rpl_holosoma_model_19999.onnx (+ variante original)
    ├── scene/
    │   ├── g1_29dof_freebase_local.xml   # robot 29 dof SEUL (pas de sol) — include only
    │   ├── g1_43dof_freebase_local.xml   # robot 43 dof SEUL (mains 3 doigts) — include only
    │   ├── rpl_terrain_29dof.xml / rpl_terrain_43dof.xml   # floor + obstacles RPL (scènes principales)
    │   ├── rico_scene_g1_static.xml / rico_scene_g1_43dof_static.xml  # métro « rico » (variantes rapides)
    │   ├── assets/ (visuel, collision, g1_meshes 72 Mo + mains), textures/
    │   └── make_static_scene.py
    └── docs/ (01 installation, 02 commandes, 03 ce document), README.md, PORT_CONTRACT.md
```

Flux : `PAD_CONFIG` → yaml → `xml_path` (scène) + `policy_path` (ONNX) → harness
charge le modèle MuJoCo, spawn au sol, boucle 50 Hz : manette → cmd →
`rpl_lane.step()` (obs + inférence ONNX 1 thread) → `target_dof_pos` → PD → `mj_step`.

## 4. Invariants techniques (manipulation mains + locomotion)

1. **Discordance 29 vs 43 DDL** : la policy RPL pilote 29 DDL ; le modèle 43 dof
   intercale les 14 joints des mains dans l'arbre XML → jamais de slices fixes
   (`qpos[7:36]`) : remapping **par nom** (`BODY_JOINT_NAMES` → `qposadr`/`dofadr`/`rpl_act`).
2. **Boucle 100 % physique** : aucun contrôleur n'écrit dans `qpos`/`qvel` pendant
   la sim (seule exception : `--only hands` fige la racine). Toutes les commandes
   passent par `data.ctrl` (PD 500 Hz).
3. **Arbitrage bras/poignets (`JointArbiter`)** : épaules/coudes verrouillés en
   `ARM_MANIP_POSE` quand le module mains est actif (touche `B`) ; poignets overridés
   par Leap si `wrist_enabled` (`W`) et main détectée ; doigts (14) 100 % Leap.
4. **Verrou manipulation** : bras verrouillés → `manip_lock` → `target_cmd=0` et
   `stand=0` : le robot reste en stance (pas de déplacement, pas de bascule), seul
   l'accroupissement (flèches ↑/↓, manette Y/LB, `base_height`) est actif. **Plus
   `mask_arms_obs`** : les 14 DDL des bras (UPPER_IDX) sont masqués dans l'obs ONNX
   (dof_pos + last_action à 0) → la policy ne réagit plus aux mouvements de bras et
   le bassin reste droit pendant la manipulation (mesuré : pitch +0,02 rad stable
   avec poignets à −0,6 rad).
5. **RTF scène métro ≈ 0,35** : limiteurs de vitesse des doigts calculés sur
   l'horloge murale (`time.monotonic()`), caméra tête `PAD_HEAD_CAM=0` par défaut.

## 5. Choix de conception importants (et pourquoi)

1. **Scènes en "wrapper" avec `<include>`** : le robot (`g1_*_freebase_local.xml`)
   est inclus EN PREMIER dans une scène qui apporte le sol/obstacles
   (`rpl_terrain_*.xml`, `rico_scene_g1_*_static.xml`). Leçon apprise : le modèle
   robot seul n'a **pas de floor** → chute dans le vide si utilisé directement.
2. **43 DDL via remapping PAR NOM** : dans le XML 43 dof, les 7 joints de chaque
   main sont intercalés dans l'ordre XML (main gauche entre bras gauche et droit),
   donc les slices `qpos[7:36]` tombent sur les mauvais joints. Solution :
   `BODY_JOINT_NAMES` (29 noms, ordre contrat RPL) dans `rpl_lane.py` +
   `QPOSADR`/`DOFADR`/`RPL_ACT` dans `deploy_mujoco_pad.py` (PD et ctrl par nom
   d'actuator via `actuator_trnid`). Rétrocompatible 29 dof (fallback slices quand
   `m.njnt == 30`, ctrl identique à l'ancien `[0]*6 + tau`).
3. **Masse des mains = contrat d'entraînement** : le modèle Holosoma/RPL
   d'origine n'a que `rubber_hand` (2,5 kg/main). Dans le XML 43 dof, les 14 doigts
   gardent leurs joints/moteurs mais à **0,01 kg** (geoms `density="0"`), le gant
   `rubber_hand` garde son `<inertial mass="2.5">` mais **plus de geom** (une seule
   main visible = les 3 doigts : thumb/middle/index, 7 dof/main). Ne pas cumuler
   les deux masses (~2,8 kg/main) → instable.
4. **`camera_name: head_camera` dans les yaml rpl** : la scène RPL n'a pas
   `d435i_rgb` (défaut du code) → sans ça, le stream [CAM] et le **gardien
   d'escalier** sont désactivés et le robot fonce dans les obstacles.
5. **Package autonome** : meshes copiés en vrais fichiers (l'ancien
   `deploy_mujoco.zip` contenait un symlink cassé), `legged_gym/__init__.py`
   embarqué pour `LEGGED_GYM_ROOT_DIR`, `requirements.txt` + roue CPU torch.
6. **1 thread CPU** (`OMP_NUM_THREADS=1 ORT_NUM_THREADS=1`) : inférence ONNX
   mesurée ~1,5 ms, boucle 50 Hz stable.
7. **Manette requise au démarrage** (le script quitte sinon) + groupe `input`
   (`sudo usermod -aG input <user>`), sinon SDL voit 0 joystick malgré `/dev/input/js0`.

## 6. Fichiers modifiés par rapport à l'upstream (merge Merge_global → racine)
- `run_sim.py` (ex `Merge_global/run_sim.py`) : point d'entrée unique, chemins adaptés.
- `arbiter.py`, `controllers/`, `utils/`, `leap_ros_publisher.py` : remontés de `Merge_global/`.
- `rpl_lane.py` : version unique (racine) — `step(base_height, waist_dofs, stand)`
  optionnels + verrou crouch ≠ walk ; `Merge_global/rpl_lane.py` supprimé (son
  `force_stance` est couvert par `stand=0`).
- `controllers/locomotion.py` : `manip_lock` + `cmd_height`/`nudge_height()` (verrou
  manipulation : stance seule + accroupissement via flèches ↑/↓).
- `dev/` : scripts perso (pad, zqsd, test headless, démo viewer, export, joystick).
- nouveaux : `configs/rpl_lane*.yaml`, `scene/`, `policies/rpl_*.onnx`, `docs/`.

## 7. Limites connues
- Policy figée à 29 actions : mains non pilotées (ctrl=0) en sim comme sur le robot réel.
- Variantes de mains du robot physique (3 ou 5 doigts) sans impact en sim (seule la masse compte).
- Accroupissement (`command_base_height`) : testé stable jusqu'à h=0,30 m
  (z pelvis ≈ 0,31 m) ; chute à 0,25 m. Utiliser `min_cmd_height: 0.40` en
  opération (marge), jamais sous 0,35. Aucun DOF de cou : le SCAN passe par
  `command_waist_dofs[0]` (caméras fixées sur `torso_link`).
- Validation faite en statique (xmllint, py_compile, cohérence noms/meshes) ; les runs
  de référence sont les logs `~/rpl_pad.log` / `~/rpl_metro.log` (robot 29 dof, stable)
  et `/tmp/test_crouch_headless_log.csv` / `/tmp/demo_crouch_scan_log.csv` (43 dof,
  crouch+SCAN headless).
