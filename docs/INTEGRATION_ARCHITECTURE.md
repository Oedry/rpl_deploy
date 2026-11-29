# INTEGRATION_ARCHITECTURE — Intégration de G1 Scanner dans rpl_deploy

> Mission 1 (V6) — analyse architecturale uniquement. Aucun fichier
> fonctionnel modifié, aucun composant copié, branche finale
> `dev/3d_reconstruction` pas encore créée.
>
> Niveaux de preuve utilisés dans ce document :
> **[confirmé]** = lu dans le code, citation fichier:ligne ;
> **[supposé]** = déduction documentée, à valider ;
> **[inconnu]** = non vérifiable en l'état.

---

## 0. Résumé exécutif

`rpl_deploy` et `G1 Scanner` sont deux projets MuJoCo/Unitree G1
complémentaires mais **mutuellement incompatibles en l'état** :

| | rpl_deploy | G1 Scanner |
|---|---|---|
| Rôle | Robot : modèle, physique, locomotion RPL, mains | Scanner : perception RGB-D, carto, planification, reconstruction |
| Modèle G1 | 29/43 dof, meshes Holosoma, base libre `pelvis` [confirmé] | 23 dof Unitree (`unitree_mujoco/g1_23dof.xml` inclus dans les scènes) [confirmé] |
| Pilote | policy ONNX → positions articulaires → PD couple → `d.ctrl` [confirmé] | `SimulatedWalker` cinématique → **écriture directe de qpos** [confirmé] |
| ROS | Aucun package ; rclpy uniquement pour les mains Leap [confirmé] | ROS 2 Humble complet (topics caméra/TF/cmd_vel, UI HTTP) [confirmé] |
| Caméras | `head_camera` (fovy 58), `cam_front/back_depth` (fovy 69), rendu interne, **aucun topic** [confirmé] | `d435i_rgb_camera` sur `torso_link`, publiée sur `/camera/*` à 10 Hz [confirmé] |

**Conflit central** : le scanner G1 écrit directement `qpos[base]` pour
déplacer le robot (pipeline_backend.py:384,519 côté G1 Scanner), ce qui
**détruirait la physique** de rpl_deploy (contrat documenté :
« aucun contrôleur n'écrit dans qpos/qvel pendant la sim »,
deploy_mujoco/docs/03_CONTEXTE_ARCHITECTURE.md:117-119). L'intégration
doit donc inverser le sens de commande : **rpl_deploy exécute la
simulation et possède le robot ; G1 Scanner devient un consommateur
(capteurs) et un prescripteur (vitesse désirée) branché sur ses
interfaces.**

L'architecture proposée (§6) ajoute **une seule couture** :
un éditeur d'état optionnel (`--ros-state-publisher`) dans le processus
sim de rpl_deploy, qui publie /clock, /tf, la pose de base et le flux
RGB-D ; et **une seule injection** : /cmd_vel → `target_cmd`
(locomotion.py:112,413-418). Tout le reste du scanner (cartographie,
planification, TSDF, UI) est conservé sans changement fonctionnel.

---

## 1. Architectures initiales

### 1.1 rpl_deploy [confirmé]

```
utilisateur
 ├─ manette (pygame, Joystick(0)) ─┐
 ├─ clavier viewer GLFW ───────────┤
 │   B=verrou bras, ↑↓=hauteur,    │
 │   W/O/F/N=mains                 │
 └─ Leap Motion (optionnel)        │
      leap_ros_publisher.py ──ROS2──▶ controllers/hands_leap.py
                                     (topics /leap_motion/{left,right}/...)
                                     ▼
 run_sim.py (processus unique)
   ├─ JointArbiter (arbiter.py) ── fusion locomotion + bras + mains @50 Hz
   ├─ LocomotionController (locomotion.py)
   │    manette/d-pad ─▶ target_cmd ─▶ lane RPL
   ├─ RplLane (rpl_lane.py)
   │    policy ONNX rpl_holosoma_model_19999.onnx
   │    obs [1,5761] (5×115 + depth 2×27×48×2) ─▶ actions [1,29]
   │    q_target = STAND + 0.25×action                    (rpl_lane.py:228-232)
   ├─ PD 500 Hz : tau = kp(q_target−qpos) − kd·qvel       (run_sim.py:229)
   ├─ d.ctrl (29 actionneurs + 6 moteurs base factices)   (run_sim.py:233-238)
   └─ mujoco.viewer.launch_passive                        (run_sim.py:214)
```

- Modèles : `scene/g1_29dof_freebase_local.xml` (595 l.) et
  `g1_43dof_freebase_local.xml` (711 l., + 14 joints de mains) ;
  base libre body `pelvis`, joint `floating_base_joint` (free)
  (g1_29dof_freebase_local.xml:64,68).
- Qpos : 29 dof → base `qpos[0:7]`, joints `qpos[7:36]` ;
  43 dof → remapping **par nom** obligatoire (rpl_lane.py:104-109,
  run_sim.py:127-141).
- Scènes : `rpl_terrain_29/43dof.xml` (marches, stones, pente),
  `rico_scene_*` (métro Isaac Sim, statique recommandée), jamais les
  `g1_*_freebase_local.xml` seuls (pas de sol — LISEZMOI.md:110-116).
- Physique : 500 Hz (`simulation_dt: 0.002`), policy 50 Hz
  (decimation 10) (configs/rpl_lane_43dof.yaml:18-19).
- Depth policy : 240×135 → resize 48×27, clip [0.1, 2.0] m — **usage
  interne à la policy**, non métrique pour l'extérieur (rpl_lane.py:11-13).
- Head cam RGB+depth 640×480 @10 Hz opt-in `PAD_HEAD_CAM=1`
  (locomotion.py:22,177-181).
- `deploy_real/` : robot réel via `unitree_sdk2py` (DDS Unitree, topics
  `rt/lowcmd`/`rt/lowstate`), policy TorchScript 12 dof — **aucun lien
  de code avec deploy_mujoco** [confirmé].
- `legged_gym/` : réduit à `__init__.py`, requis sur PYTHONPATH
  (run_sim.py:32, LISEZMOI.md:9-10) [confirmé].

### 1.2 G1 Scanner [confirmé]

```
docker g1_scan (Ubuntu 22.04, ROS 2 Humble, network host, mem 6g)
 │
 pipeline_backend (nœud ROS, propriétaire de la sim MuJoCo)
   ├─ charge le XML de scène (registre data/session/scene_selection.json)
   ├─ publie /clock, /camera/{color,depth}/*, /tf, à 10 Hz (timer 0.1 s,
   │    pipeline_backend.py:93-114,135)
   ├─ depth : raycast CPU mj_multiRay (anti z-buffer EGL figé)
   │    (pipeline_backend.py:310-347)
   ├─ SimulatedWalker : /cmd_vel → pose cinématique → qpos[base] ÉCRIT
   │    (pipeline_backend.py:384,519) ; timeout/force_stop
   ├─ souscrit /g1_pipeline/base_pose (positionnement direct),
   │    /g1_pipeline/freeze_motion
   └─ services changement de scène
 │
 scan_manager + zone_runner : pré-carte → plan d'allées (zone_route.py,
   marge 0,42 m + rayon robot 0,35 m) → exécution /cmd_vel → bag2
 │
 operator_ui (HTTP :8090, console_page.py) : 4 étapes
   Environment → Target → Review → Results ; preview ; lancement
 │
 zone_reconstruct : TSDF Open3D (context 10 mm + détail 3 mm POI),
   exports PLY/OBJ/ZIP, recon_quality.py (statut GT-free)
```

Hypothèses d'environnement propres au scanner (toutes [confirmées]) :
- caméra MJCF nommée `d435i_rgb_camera` (pipeline_backend.py:153-156,
  RuntimeError sinon), montée sur `torso_link` via body `d435i_mount`
  (config/g1_scan.xml:5-16) ; fovy 43 (scènes f*) / 69 (config défaut) ;
- joint base nommé `floating_base_joint` (pipeline_backend.py:158-162) ;
- topics `/camera/color/image_raw`, `/camera/depth/image_rect_raw`,
  `/camera/{color,depth}/camera_info`, `/tf` (pipeline_backend.py:94-114) ;
- TF `map → camera_color_optical_frame` publiée par le backend lui-même
  (pipeline_backend.py:556,571) ;
- robot = rayon 0,35 m (`zone_route.py:19`), marge 0,42 m
  (`zone_route.py:15`), dégagement cercle = r_obs + 0,77 ;
- obstacles = cercles capteurs (estimation RGB-D), jamais GT ;
- profondeur = z-depth métrique optique (convention raycast validée) ;
- robot modèle **23 dof** (`config/g1_scan.xml:2` inclut
  `unitree_mujoco/unitree_robots/g1/g1_23dof.xml`) — le scanner
  n'utilise que la base libre, les articulations restent figées ;
- versions conteneur : MuJoCo 3.3.6, Open3D 0.17.0, Python 3.10.12,
  ROS 2 Humble, `mem_limit: 6g`, `network_mode: host`, X11
  (docker/compose.yaml:6-32).

Composants du scanner **conservables sans modification** (aucune
dépendance au modèle/sim) :
- `zone_route.py`, `zone_traj_opt.py`, `zone_adaptive.py` (planification,
  sécurité, marge) ;
- `zone_reconstruct.py`, `recon_quality.py`, `reconstruct.py`,
  `v2_exports.py` (reconstruction + exports) ;
- `operator_ui.py` / `console_page.py` (UI HTTP) ;
- `scan_manager.py`, `zone_runner.py` (orchestration, bags) — sous
  réserve que les topics d'entrée restent identiques ;
- tests HTTP/E2E de l'UI.

Composants à **adapter** (couplés à la sim) :
- `pipeline_backend.py` (devenu consommateur de l'état au lieu de
  propriétaire) ;
- `perception.py`, `environment_map.py` (inchangés si les topics caméra
  sont répliqués à l'identique — c'est la stratégie retenue) ;
- `simulated_walker.py` (remplacé par l'injection dans rpl_deploy en
  mode intégré ; conservé en mode standalone).

---

## 2. Flux de données cibles

```
manette/clavier (rpl_deploy) ─▶ target_cmd ─▶ RplLane/ONNX ─▶ PD ─▶ d.ctrl ─▶ mj_step
                                                    │
/ cmd_vel (planificateur G1) ─▶ injection ──────────┘   (une seule source à la fois,
                                                         arbitrage : §6.3)
run_sim.py (+ros-state-publisher, option --ros-state-publisher)
 ├─▶ /clock, /tf (map→base, map→camera_color_optical_frame)
 ├─▶ /camera/color/image_raw + camera_info (head_camera → repère optique ROS)
 ├─▶ /camera/depth/image_rect_raw (métrique, même convention z-depth)
 └─▶ /g1_pipeline/robot_state (joints, base)
          │
          ▼
 G1 Scanner : perception → carto obstacles (cercles) → preview UI
          → plan allées (zone_route) → /cmd_vel → injection
          → bag → TSDF → exports → UI Results
```

**Règle de propriété** : le processus sim (rpl_deploy) publie /clock et
/tf. Le scanner ne publie AUCUNE TF de robot ; il publie uniquement ce
qu'il calcule (carte, obstacles). Fin de la double publication
`map→camera` actuelle du backend [adaptation requise, confirmé par
pipeline_backend.py:556-571].

---

## 3. Matrice de compatibilité

### A. Compatibilité ROS

| Fonction | rpl_deploy | G1 Scanner | Adaptation nécessaire |
|---|---|---|---|
| Package ROS | aucun (scripts rclpy volants) | `g1_recon` (ament_python) | rpl_deploy reste hors workspace ROS ; l'intégration passe par un éditeur d'état importé par run_sim.py, pas par un package [confirmé/choix] |
| Caméra RGB-D | inexistante en ROS (rendu interne, opt-in cv2) | `/camera/*` publiés @10 Hz | Nouveau publisher dans le processus sim, répliquant exactement les topics/types du scanner [confirmé] |
| TF | aucune | `/tf` map→camera par le backend | Le sim devient l'unique source /tf ; le backend n'y touche plus |
| /clock | absente | `/clock` (sim_ns) | Publier depuis le sim (même horloge que la policy) |
| /cmd_vel | absente | souscrite par le backend | Injecter dans `target_cmd` (locomotion.py:112,413-418) ; arbitrage avec la manette (§6.3) |
| Mains Leap | `/leap_motion/{left,right}/wrist_pose` + `/fingers` (rclpy, 100 Hz) | n'existe pas | inchangé, processus séparé, optionnel |
| Robot réel | DDS Unitree `rt/lowcmd` (unitree_sdk2py), PAS ROS | n'existe pas | hors périmètre (pas de contrôleur locomoteur réel validé) |
| Types messages | geometry_msgs uniquement | sensor_msgs, tf2, std_srvs, nav_msgs | compatibles Humble des deux côtés [confirmé] |

### B. Compatibilité robot et simulation

| Élément | Ancien projet (G1 Scanner) | rpl_deploy | Décision |
|---|---|---|---|
| Modèle robot | G1 23 dof Unitree (config/g1_scan.xml:2) | G1 29/43 dof Holosoma | **rpl_deploy gagne** (29 dof pour le scan ; 43 si manipulation) — le scanner doit revalider rayon 0,35 m sur la géométrie rpl [adaptation] |
| Base libre | `floating_base_joint` (pipeline_backend.py:158) | `floating_base_joint` sur `pelvis` (même nom) [confirmé] | compatible, mais qpos layout différent (23 vs 29/43 dof) — le scanner ne touche plus aux joints |
| Caméra MJCF | `d435i_rgb_camera`, torso, fovy 43/69 | `head_camera` fovy 58, `cam_front/back_depth` | Scènes composées : ajouter un body `d435i_mount` + caméra `d435i_rgb_camera` **en surcouche XML** (include, sans modifier le fichier rpl) OU paramétrer le nom de caméra dans le backend — décision M3 |
| Profondeur | z-depth métrique (raycast mj_multiRay) | depth normalisée 48×27 (policy) + head cam 640×480 | Le publisher d'état rend la depth **métrique** via le même chemin raycast/GL que le scanner [adaptation] |
| Conduite du robot | qpos écrit directement (cinématique) | interdit (contrat docs/03:117-119), PD torque | Le walker du scanner est **désactivé** en mode intégré ; /cmd_vel → target_cmd |
| Locomotion | vitesse max 1,0 m/s, latéral possible (SimulatedWalker) | vy forcé à 0 (rpl_lane.py:202), crouch < 0,70 m annule la marche (rpl_lane.py:177-183) | **Limite forte** : la planification zone doit s'adapter à des déplacements avant/rotation uniquement — impact allées/retours (§5-E) |
| Poses de départ | registre de scènes g1_scan (spawn muet) | spawn_z 0,78 + STAND (rpl_lane.py:121-131) | Le scanner lit le spawn réel du sim (topic robot_state), plus d'hypothèse de pose initiale [adaptation] |
| Scènes | 14 scènes registre g1_scan (objets/socles) | rpl_terrain + métro rico | Registre du scanner étendu aux scènes rpl ; la GT de diagnostic n'existe que pour les scènes g1_scan [inconnu pour rico] |
| MuJoCo | 3.3.6 (conteneur) | 3.17.0 (requirements.txt:1) | Aligner sur 3.17 ; revalider mj_multiRay/Renderer (API stable entre 3.3 et 3.17 — à confirmer par test) [supposé] |

### C. Dépendances

| Dépendance | Version requise | Projet concerné | Compatibilité |
|---|---|---|---|
| Python | 3.10 (Humble) | les deux | OK — Ubuntu 22.04 [confirmé] |
| ROS 2 Humble | desktop + tf2, cv_bridge, rosbag2 | G1 Scanner ; rpl_deploy (mains Leap seulement) | OK [confirmé] |
| MuJoCo | 3.3.6 (scanner) vs **3.17.0** (rpl) | les deux | Conflit de version — retest du raycast scanner sous 3.17 requis [à valider] |
| Open3D | 0.17.0 | scanner | roues cp310 existent ; cohabite avec torch (à surveiller en RAM) [confirmé] |
| torch | ≥ 2.0 (roue CPU) | rpl (import inconditionnel locomotion.py:6) | lourd (~2 Go disque, +RAM) ; prévoir build CPU-only [confirmé] |
| onnxruntime | 1.23.2 | rpl (policy RPL) | OK cp310 [confirmé] |
| pygame | 2.6.1 | rpl (manette) | nécessite SDL ; piège `SDL_VIDEODRIVER` headless (LISEZMOI.md:57) [confirmé] |
| opencv | 5.1.0.95 | rpl (resize depth) ; scanner via cv_bridge | versions apt vs pip à harmoniser [à valider] |
| Ultraleap SDK | leapd + libLeapC.so.6 | rpl (publisher Leap uniquement) | optionnel — l'absence ne doit pas empêcher le démarrage (déjà géré par `PAD_ALLOW_NO_PAD`, `--only locomotion`) [confirmé] |
| unitree_sdk2py | non versionné | rpl deploy_real | hors périmètre sim [confirmé] |
| NumPy | 2.2.6 (rpl) | les deux | scanner à retester sous numpy 2.x (np.float32/reshape : compatible a priori) [supposé] |

### D. Contrôleurs (état cible)

| Fonction | Implémentation retenue | Interface | Dépendances |
|---|---|---|---|
| Locomotion (priorité 1) | policy RPL ONNX + PD 500 Hz de rpl_deploy (`run_sim.py`) | injection `/cmd_vel` → `target_cmd` | torch, onnxruntime, scène rpl |
| Locomotion (secours debug) | manette pygame directe (inchangée) | SDL device | pygame + /dev/input |
| Hauteur/accroupi | `nudge_height` clavier ou cmd hauteur [à arbitrer] | viewer GLFW | rien |
| Mains | `hands_leap.py` + `leap_ros_publisher.py` (inchangés) | topics `/leap_motion/*` | ROS 2 + SDK Ultraleap (optionnel) |
| Arrêt d'urgence logiciel | arrêt doux manette (A/L2) **+** `/cmd_vel` nul + freeze scanner | topic + clavier | rien |
| Planification de déplacement (scan) | G1 Scanner `zone_route/zone_traj_opt` | publie /cmd_vel | ROS 2 |
| NBV / adaptatif | G1 Scanner (offline aujourd'hui) | interne | rien |

### E. Risques

| # | Risque | Effet | Origine | Mitigation |
|---|---|---|---|---|
| R1 | Écriture qpos par le scanner alors que le sim rpl tourne | **robot immobile ou physique détruite / instabilité MuJoCo** | pipeline_backend.py:384,519 vs contrat rpl docs/03:117-119 | désactiver le walker scanner en mode intégré ; flag `G1_INTEGRATED=1` |
| R2 | Double commande (manette + /cmd_vel simultanés) | **commandes contradictoires**, robot tiraillé | locomotion.py:413-418 (pad = source unique) | arbitre explicite : mode `manual`/`scan` exclusif, publié à l'UI ; dernier écrivain interdit |
| R3 | vy = 0 dans la policy RPL | **trajectoires latérales impossibles** → allées/retours du scanner à re-penser ; détour possiblement plus long | rpl_lane.py:202 | adapter le générateur d'allées (axes avant/arrière + rotations) ; ne jamais contourner en écrivant qpos |
| R4 | Verrou crouch≠walk silencieux | robot immobile si la cible a une hauteur < 0,70 m | rpl_lane.py:177-183 | consigner la hauteur ; jamais de commande hauteur pendant un scan |
| R5 | Caméra absente/renommée sur le robot rpl | **caméra RGB-D incorrecte ou crash backend** (RuntimeError caméra manquante, pipeline_backend.py:156) | XML rpl sans `d435i_rgb_camera` | surcouche XML (include) ou nom paramétré ; test d'existence au boot avec message explicite |
| R6 | TF incohérentes (double éditeur map→camera) | **reconstruction géométriquement fausse** | backend scanner publie déjà map→camera (pipeline_backend.py:556-571) | unicité de l'éditeur TF (le sim) ; test d'intégrité TF |
| R7 | Depth non métrique ou mal repérée (head cam vs policy depth, quaternion de caméra rpl) | **reconstruction fausse** | rpl_lane.py:11-13 (normalisation) ; conventions caméra différentes | publier la depth métrique du chemin scanner (raycast) ; revalider la convention pixel (test depth_raycast contre 1er rendu GL) |
| R8 | Modèle robot différent → rayon 0,35 m / marge 0,42 m faux | parcours dangereux ou trop restrictifs | g1_29dof vs g1_23dof | re-mesurer l'enveloppe du 29 dof ; conserver la distinction rayon physique / marge ; benchmark avant activation |
| R9 | MuJoCo 3.3.6 → 3.17 | régression silencieuse du raycast/rendu scanner | requirements.txt:1 | suite test_depth_raycast + test_scene_backend sous 3.17 avant toute autre étape |
| R10 | torch + onnxruntime + Open3D dans un conteneur | **incompatibilité Docker / OOM** (limite 6 Go) | locomotion.py:6 ; scanner recon ~3 Go mesuré | image CPU-only, profil mémoire mesuré, un job TSDF à la fois (règle existante) |
| R11 | pygame headless dans Docker | sim ne démarre pas (SDL) | LISEZMOI.md:57 | `PAD_ALLOW_NO_PAD=1` + `SDL_VIDEODRIVER=dummy` documentés ; test smoke |
| R12 | Temps réel 500 Hz + ONNX sous Docker/X11 partagés | RTF dégradé, scan ralenti | configs/rpl_lane_43dof.yaml:18 ; RTF≈0,35 métro (docs/03:120-122) | scaler les topics (10 Hz suffisent au scanner) ; budget CPU documenté |
| R13 | Absence de GT sur les scènes rpl | métriques qualité scanner non calculables | rico scenes | statuts recon_quality GT-free (déjà implémentés) ; GT g1_scan conservée pour régression |

---

## 4. Adaptations nécessaires (liste complète)

Côté **rpl_deploy** (minimal, additive, derrière options désactivées par
défaut) :
1. `run_sim.py --ros-state-publisher` : publie /clock, /tf
   (map→base, map→camera_color_optical_frame), état joints, et le flux
   RGB-D (métrique) de la caméra d435 à 10 Hz. Une classe optionnelle
   importée, zéro changement du contrat de contrôle.
2. Souscription `/cmd_vel` (option) : écrit `loco.target_cmd` avec
   clamping vers les limites de la lane ; le pad reste prioritaire
   (arbitrage §6.3).
3. Surcouche XML de scène (nouveau fichier, include du robot rpl +
   body `d435i_mount`) — ne modifie aucun fichier existant.

Côté **G1 Scanner** :
4. `pipeline_backend.py` : mode `G1_INTEGRATED=1` — ne charge plus la
   sim, ne publie plus /tf ni /clock, consomme les topics d'état ;
   garde la publication /camera/* en mode standalone (régression sûre).
5. `simulated_walker.py` : bypass en mode intégré (le sim intègre la
   dynamique) ; le suivi de commande /cmd_vel devient le rôle du sim.
6. `zone_route.py` / paramètres : rayon robot à re-mesurer sur le 29 dof
   (0,35 m = valeur scanner actuelle à revalider), marge 0,42 inchangée.
7. `scene_registry.py` : nouvelles scènes rpl (id `rpl_*`), spawn lu
   depuis le sim, GT absente → métriques GT-free uniquement.
8. `zone_traj_opt.py` / `zone_adaptive.py` : prise en compte vy = 0
   (allées exploitables en aller simple + rotations, retour).
9. Configuration Docker : fusion des dépendances (§5).

**Explicitement inchangés** : operator_ui/console_page (sauf sélecteur
de scènes étendu), TSDF/exports, bags, statuts qualité, règles de
sécurité (jamais de contact, inconnu reste inconnu, jamais de réduction
silencieuse des marges).

---

## 5. Architecture cible

### 5.1 Répartition des responsabilités (demandée et confirmée)

| Sous-système | Propriétaire |
|---|---|
| Robot et modèle physique | rpl_deploy |
| Environnements MuJoCo | rpl_deploy |
| Déplacement clavier/manette | rpl_deploy |
| Contrôle des mains | rpl_deploy |
| Reconstruction 3D | G1 Scanner |
| Cartographie RGB-D | G1 Scanner |
| Planification de scan | G1 Scanner |
| Interface opérateur principale | G1 Scanner |

### 5.2 Topologie des processus

```
conteneur unique g1_scan (Ubuntu 22.04 + Humble)
 ├─ run_sim.py (rpl_deploy, option --ros-state-publisher --cmd-vel)
 ├─ leap_ros_publisher.py (optionnel, si Leap branché)
 ├─ pipeline_backend (G1 Scanner, mode G1_INTEGRATED)
 ├─ scan_manager / zone_runner (G1 Scanner)
 └─ operator_ui :8090 (G1 Scanner)
```

Un seul conteneur : les deux projets partagent MuJoCo, DDS et X11 ;
deux conteneurs ajouteraient un partage /tmp/.X11-unix + DDS multi-hôte
sans bénéfice. `network_mode: host` conservé (DDS + MJPEG).

### 5.3 Arbitrage de commande (point le plus sensible)

États de mission exclusifs, publiés sur `/g1_pipeline/mission_mode` :
- `manual` : la manette/clavier est la seule source ; /cmd_vel ignoré ;
- `scan` : le planificateur publie /cmd_vel ; le pad est ignoré (mais
  reste capable de forcer l'arrêt, A/L2 = e-stop logiciel) ;
- transitions explicites demandées par l'UI ; défaut = `manual`.
Aucun mélange implicite. Un seul éditeur de `target_cmd` actif à la
fois [règle retenue ; implémentation M4].

### 5.4 Dégradation gracieuse

- Leap absent → mains fixes `ARM_MANIP_POSE`, pas d'erreur bloquante
  (déjà le cas : `--only locomotion`, arbiter.py:64-69) [confirmé] ;
- webcam absente → sans effet (jamais requise) ;
- manette absente → `PAD_ALLOW_NO_PAD=1` (stance debout) [confirmé] ;
- ROS/UI absent → le sim rpl_deploy tourne seul comme aujourd'hui.

---

## 6. Docker

Base proposée : **une seule image** dérivée de l'actuelle
`docker/Dockerfile` (Ubuntu 22.04 + ROS 2 Humble, déjà validée) :

- ajouter : `mujoco==3.17.0` (pip, remplace 3.3.6), `onnxruntime==1.23.2`,
  `torch` roue CPU, `pygame==2.6.1`, `opencv-python` (harmoniser avec
  cv_bridge : installer cv2 via pip et désactiver le cv_bridge apt ou
  l'inverse — à trancher au build) ;
- `network_mode: host`, `DISPLAY`, `/tmp/.X11-unix`, `/dev/dri`
  (inchangés) ;
- ajouter `/dev/input` (optionnel, manette) et `/dev/bus/usb` (optionnel,
  Leap) en `devices` — **optionnels** : leur absence ne doit pas
  empêcher `docker compose up` ;
- `mem_limit: 6g` conservé ; objectif de travail projet ≤ 5 Go mesuré
  (pic TSDF actuel 3,06 Go) ; la RAM de la policy (torch+onnxruntime,
  ~1 Go estimé [supposé]) sera mesurée en M2 ;
- `shm_size: 512m` suffisant (pas de partage d'images inter-process,
  tout passe par DDS) ;
- volumes : `../:/workspace` conservé ; le clone rpl_deploy monté
  read-only ou copié dans l'image (décision M2, recommandé : copié pour
  reproductibilité).

Vérifiés avant proposition : ROS 2 Humble ⇔ Ubuntu 22.04 [confirmé],
roues cp310 de torch/onnxruntime/Open3D 0.17 [confirmé], MuJoCo pip
3.17 fonctionne en EGL headless (déjà le cas du conteneur pour 3.3.6
[confirmé]) ; incompatibilité connue : **cv_bridge Humble est lié à la
version apt d'OpenCV** — ne pas mélanger pip/apt sans test [confirmé
comme piège classique, à valider au build].

---

## 7. Ordre de réalisation recommandé + critères de validation

| Étape | Contenu | Critères de validation |
|---|---|---|
| **M2 — Soubassement versions** | image Docker fusionnée ; scanner sous MuJoCo 3.17/numpy 2.x | suite complète g1_recon verte (baseline 345 tests) ; test_depth_raycast pixel-exact sous 3.17 ; pic mémoire mesuré < 5 Go |
| **M3 — Éditeur d'état** | `--ros-state-publisher` dans run_sim.py : /clock, /tf, robot_state, RGB-D métrique | en session réelle : /camera/* 10 Hz, TF continue et unique, /clock monotone ; consommé par perception.py sans modification de topic |
| **M4 — Injection /cmd_vel** | souscription optionnelle + arbitre `mission_mode` | mode manual : pad = seule source ; mode scan : /cmd_vel suivi, pad peut forcer l'arrêt ; test « commandes contradictoires » impossible par construction |
| **M5 — Sécurité & enveloppe** | re-mesure enveloppe 29 dof, benchmark marges inchangées (0,42 défaut) | aucun waypoint dans le cercle de dégagement ; benchmark marges rejoué sur scènes rpl ; aucune réduction silencieuse |
| **M6 — Scènes & registre** | surcouche XML rpl + d435 ; registre étendu ; spawn lu du sim | changement de scène UI opérationnel sur scènes rpl ; preview cohérente avec l'exécution ; scan partiel auto sur une scène métro |
| **M7 — Reconstruction E2E** | bag + TSDF + exports + statuts qualité sur scène rpl | recon success + quality PARTIAL/COMPLETE_ENOUGH explicite ; bag conservé en cas d'échec ; mémoire < 5 Go |
| **M8 — Mains optionnelles** | Leap en option, dégradation gracieuse | sans Leap : scan complet possible ; avec Leap : bras teleop sans conflit avec le scan (modes exclusifs) |
| **M9 — E2E + branche finale** | tests navigateur, docs, création `dev/3d_reconstruction` | critères d'acceptation UI (carte, caméra, scènes, workflow 4 étapes) ; capture E2E ; rapport |

Chaque étape est un commit (ou une série) isolé et réversible ; aucune
étape ne contourne un contrôle de sécurité pour se valider.

---

## 8. Éléments inconnus à lever avant M3

- Comportement du depth raycast scanner sous MuJoCo 3.17 (API
  mj_multiRay stable ?) [inconnu → test M2] ;
- RAM réelle du policy runner torch+onnxruntime dans le conteneur
  [inconnu → mesure M2] ;
- Convention exacte des quaternions de caméra rpl (`head_camera`,
  euler « 0 -0.8 -1.57 ») face à la convention ROS optique attendue par
  le scanner [inconnu → validation M3, même méthode que le test
  depth_raycast actuel] ;
- Compatibilité exacte `head_camera`/`cam_front_depth` vs besoin de
  couverture du scan (fovy 58 regard à ~45° vers le bas vs fovy 43/69
  du d435) [inconnu → étude de couverture M6] ;
- Performance RTF de la métro rpl sous Docker + UI (0,35 mesuré hors
  conteneur, docs/03:120-122) [inconnu → mesure M3].
