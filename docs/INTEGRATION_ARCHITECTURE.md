# INTEGRATION_ARCHITECTURE — Intégration de G1 Scanner dans rpl_deploy

> **RÉVISION 2** (mission corrective) — remplace la version initiale.
> Trois décisions structurantes ont changé :
> 1. **Planification native de la locomotion** : interdiction de planifier
>    une trajectoire holonome puis de la traduire ; le planificateur doit
>    produire directement une trajectoire réalisable par la politique
>    locomotrice du G1 (§2.1, §4.1).
> 2. **Vérification des capteurs physiques du G1** : la configuration de
>    référence documentée = caméra Intel RealSense **D435i** + LiDAR
>    Livox **MID-360** sur la tête. `head_camera` du simulateur RPL n'est
>    PAS supposée reproduire la D435i (§3).
> 3. **Séparation stricte de la manipulation** : bras/mains → branche
>    `dev/manipulation` ; `dev/3d_reconstruction` sans aucune dépendance
>    obligatoire à Leap Motion, webcam, casque XR ou téléopération (§5.4).
>
> Mission d'analyse uniquement : aucun code fonctionnel modifié, aucune
> branche créée, aucun push.
>
> Niveaux de preuve : **[confirmé]** lu dans le code (fichier:ligne) ;
> **[doc-publique]** vérifié sur documentation officielle Unitree/driver
> (URL citée) ; **[supposé]** déduction à valider ; **[inconnu]** à
> déterminer ; **[physique à confirmer]** nécessite l'exemplaire réel du
> hackathon.

---

## 0. Résumé exécutif

| | rpl_deploy | G1 Scanner |
|---|---|---|
| Rôle | Robot : modèle, physique, locomotion RPL, (mains → dev/manipulation) | Scanner : perception, carto, planification de scan, reconstruction |
| Modèle G1 | 29/43 dof, meshes Holosoma, base libre `pelvis` [confirmé] | 23 dof Unitree (`unitree_mujoco/g1_23dof.xml`) [confirmé] |
| Pilote | policy ONNX → positions articulaires → PD couple → `d.ctrl` [confirmé] | `SimulatedWalker` cinématique → écriture directe qpos [confirmé] |
| ROS | Aucun package ; rclpy uniquement mains Leap (→ dev/manipulation) [confirmé] | ROS 2 Humble complet [confirmé] |
| Capteurs sim | `head_camera` fovy 58, `cam_front/back_depth`, IMU site, forces de pied ; **pas de D435i ni MID-360 modélisés** [confirmé] | `d435i_rgb_camera` torso, publiée `/camera/*` @10 Hz [confirmé] |
| Capteurs physiques (référence) | — | D435i + Livox MID-360 sur la tête, driver ROS 2 officiel Unitree [doc-publique] |

**Conflit central inchangé** : le scanner écrit `qpos[base]`
(pipeline_backend.py:384,519) — interdit par le contrat rpl
(deploy_mujoco/docs/03_CONTEXTE_ARCHITECTURE.md:117-119). La couture
reste : éditeur d'état optionnel dans le sim + injection /cmd_vel, mais
**le planificateur devient natif non-holonomique** (§2.1) et **la
référence capteur devient le matériel documenté du G1** (§3), pas les
caméras historiques d'aucun des deux projets.

---

## 1. Architectures initiales (inchangé, synthèse)

### 1.1 rpl_deploy [confirmé]
- `run_sim.py` : processus unique ; physique 500 Hz, policy 50 Hz
  (configs/rpl_lane_43dof.yaml:18-19) ; `JointArbiter` fusionne
  locomotion + bras + mains (arbiter.py:64-87).
- Locomotion : manette pygame (`target_cmd`, locomotion.py:112,413-418),
  slew rates [3, 1.5, 4] (locomotion.py:23), frein P, gardien escaliers.
- Policy RPL : obs [1,5761] (5×115 + depth 48×27), actions [1,29],
  `q_target = STAND + 0.25×action` (rpl_lane.py:228-232) ;
  **vy forcé à 0** (rpl_lane.py:202, max_cmd [1.0, 0.0, 1.0]
  rpl_lane.yaml:39) ; **verrou crouch** : hauteur < 0,70 m ou
  |waist_yaw| > 0,10 rad annule la marche (rpl_lane.py:177-183) ;
  auto-walk one-way (`stand` 0→1).
- Scènes : `rpl_terrain_29/43dof.xml`, `rico_scene_*` (métro statique
  recommandée) ; jamais les `g1_*_freebase_local.xml` seuls
  (LISEZMOI.md:110-116).
- Capteurs MJCF : site `imu` sur `torso_link` (framequat/gyro/
  accelerometer/framepos/framelinvel, g1_29dof_freebase_local.xml:577-582),
  forces de contact pied (:585-588) ; caméras `head_camera` (torso,
  pos 0.06 0 0.45, euler 0 -0.8 -1.57, fovy 58, :242) et
  `cam_front/back_depth` fovy 69 ; **aucun** Livox/D435 nommé, **aucun
  URDF** dans le dépôt [confirmé par grep exhaustif].
- Mains Leap : `leap_ros_publisher.py` → `/leap_motion/{left,right}/
  {wrist_pose,fingers}` (rclpy, 100 Hz) → `controllers/hands_leap.py`
  (spin thread daemon) — **passe en branche dev/manipulation** (§5.4).

### 1.2 G1 Scanner [confirmé]
- `pipeline_backend` propriétaire de la sim : publie /clock,
  `/camera/{color,depth}/*`, `/tf` @10 Hz (pipeline_backend.py:93-114),
  depth raycast mj_multiRay (:310-347) ; **écrit qpos** (:384,519).
- Planification zone : allées + transitions, marge 0,42 m +
  rayon robot 0,35 m (zone_route.py:15,19) — **hypothèse holonomique à
  remplacer** (§2.1).
- Reconstruction TSDF Open3D (context 10 mm + détail 3 mm POI),
  statuts qualité GT-free (recon_quality.py), exports PLY/OBJ/ZIP.
- UI HTTP :8090, workflow Environment → Target → Review → Results.

---

## 2. DÉCISION 1 — Planification native de la locomotion

### 2.1 Ce qui change
L'approche précédente (planifier un chemin en (x, y) avec vitesses
latérales possibles puis « adapter » à vy=0) est **rejetée**. Le
planificateur de scan doit opérer directement dans l'espace de commande
réalisable de la politique RPL :

**Modèle de commande réalisable [confirmé dans le code]** :
- commande = (vx, vy, wz) avec **vy ≡ 0** (rpl_lane.py:202) → modèle
  effectif **non-holonomique type unicycle** (vx, wz) ;
- bornes : |vx| ≤ 1,0 m/s, |wz| ≤ 1,0 rad/s (max_cmd, rpl_lane.yaml:39) ;
  rampes ~ (3 m/s², 4 rad/s²) (locomotion.py:23) ;
- transitions marche↔arrêt avec un état `stand` one-way (retard
  au redémarrage à modéliser) ;
- interdits pendant le scan : commande de hauteur < 0,70 m,
  |waist_yaw| > 0,10 rad (verrou silencieux, rpl_lane.py:177-183) ;
- temps réel dégradé : RTF ≈ 0,35 sur la scène métro
  (docs/03:120-122) → la géométrie du parcours est inchangée mais les
  durées doivent être estimées en temps sim.

**Familles de planification à étudier (choix en M5, comparées)** :
1. **Réseau de routes de Dubins/arcs** : chemins minimaux à virage borné
   dans SE(2) entre postes d'acquisition, primitives (droite, arc au
   rayon minimal réalisable) — nativement compatible (vx, wz) ;
2. **State lattice** (grille (x, y, θ) + primitives de mouvement
   pré-calculées réalisables, coût = distance + rotations + marge) ;
3. **Allées orientées selon la direction de traversal** : le
   générateur multi-angles existant du scanner produit déjà des allées
   selon plusieurs θ candidats [confirmé, zone_adaptive.py] — extension :
   imposer que chaque allée soit parcourue en marche avant continue
   (demi-tour = rotation sur place wz pur, réalisable car vx=0, wz≠0 est
   une commande valide), regrouper/ordonnancer pour minimiser les
   demi-tours et transitions ;
4. **Recherche de graphe** sur les postes d'acquisition avec
   « connecteur » = planificateur local Dubins/lattice vérifié contre la
   carte d'obstacles (cercles de dégagement r_obs + 0,77) et le
   **volume balayé** du robot (capsule rayon à re-mesurer sur le 29 dof).

**Volume balayé** : le rayon 0,35 m du scanner a été calé sur le G1 23
dof [confirmé zone_route.py:19] ; le 29 dof rpl a une géométrie
différente → **re-mesurer** l'enveloppe (capsule) sur
`g1_29dof_freebase_local.xml` en pose STAND, puis en pose en mouvement.
La distinction rayon physique / marge de sécurité 0,42 m reste
intangible.

**Exécution avec retour d'état** : le plan est une suite de postes
(pose cible) + primitives ; l'exécuteur suit chaque segment par un
suiveur de cap (P sur l'écart de cap + vitesse consigne), lit la pose
réelle (éditeur d'état, §3), et :
- replanifie le connecteur local si l'écart dépasse un seuil
  (dérapage de la policy, glissement) ;
- **s'arrête en sécurité** (cmd nulle + freeze) si l'écart est trop
  grand ou si la carte a changé (obstacle observé sur le segment) ;
- journalise chaque décision (trace V4.9 déjà en place côté scanner).

**Non-négociable** : aucun contournement de sécurité pour rendre un
chemin possible ; si la politique ne peut pas réaliser un déplacement
sûr (ex. déplacement latéral exigé par un couloir étroit), le
planificateur doit **abandonner ce segment** et le signaler, jamais
simuler une capacité latérale.

### 2.2 Composants concernés
- G1 Scanner : `zone_traj_opt.py`, `zone_adaptive.py`, `zone_route.py`
  (générateur allées + ordonnancement), `zone_runner.py` (exécuteur →
  remplace l'hypothèse cinématique), nouveau module « connecteur
  non-holonomique » ;
- rpl_deploy : rien à modifier côté policy — l'injection /cmd_vel
  (§4, M4) expose exactement (vx, wz) ;
- tests : lattice/Dubins vérifiés contre les cercles de dégagement ;
  execution-in-the-loop sur les scènes rpl.

---

## 3. DÉCISION 2 — Vérification des capteurs physiques du G1

### 3.1 Référence matérielle documentée

| Source | Ce qu'elle établit | Niveau |
|---|---|---|
| docs.quadruped.de g1_overview | G1 équipé de la **LiDAR LIVOX MID-360 intégrée à la tête** (FOV horizontal 360°) + **D435i depth camera** ; FOV combiné documenté ; bras 5 dof (version de base) ; G1 version de base = 23 dof | **[doc-publique]** |
| docs.quadruped.de g1_ros2_driver | Driver ROS 2 : `g1_depth_camera realsense_d435i.launch.py` (**lancé par défaut au bringup**), `g1_lidar livox_mid360.launch.py`, package `g1_description` (URDF + meshes), `state_publisher.launch.py` (TF), `domain_bridge.launch.py` (DDS Unitree `rt/lowstate` ↔ ROS), `ROS_DOMAIN_ID=10`, namespace `g1_unit_001`, exemple depth `1280x720x30` + pointcloud | **[doc-publique]** |
| Community/FAST-LIO (mcmrobotics) | MID-360 monté **inversé** sur le G1 (extrinsèque roll 180°) | [supposé] à recouper |
| Unitree support G1 developer | doc développeur officielle (non chargée : page JS) | [inconnu] à consulter |
| Hackathon Agorize (page matériel) | page non scrapable (JS) — contenu non vérifié | [inconnu] à lire manuellement par l'opérateur |

Specs intrinsèques connues des fiches constructeurs (à reprendre telles
quelles, pas à réinventer) :
- **D435i** [doc-publique Intel] : RGB 1920×1080 @30 ; depth 1280×720
  (jusqu'à 90 fps) ; FOV depth ~87°×58° ; portée utile ~0,3–3 m
  (plus courte que le far_plane 2,0 m du scanner — compatible) ;
  IMU intégré (BMI055).
- **Livox MID-360** [doc-publique Livox] : FOV 360°×59° (−52°…+7°) ;
  portée 0,1–40 m ; ~200 000 pts/s.

### 3.2 État des modèles de simulation vs référence

| Capteur | Référence physique | G1 Scanner (sim) | rpl_deploy (sim) | Écart / action |
|---|---|---|---|---|
| Caméra RGB-D | D435i **sur la tête**, FOV 87°×58°, depth 1280×720 | `d435i_rgb_camera` montée **sur `torso_link`** (body `d435i_mount`, config/g1_scan.xml:5-16), fovy 43 (scènes f*) / 69 (défaut), 640×480 | `head_camera` torso, fovy 58, regard ~45° avant-bas (g1_29dof...xml:242) ; `cam_front_depth` fovy 69 | **Ni l'une ni l'autre ne reproduit la D435i** : position (tête vs torse), FOV, résolution, extrinsèques. Action M3 : body `d435i` sur la tête (surcouche XML incluant le robot rpl), intrinsics D435i, conventions repère optique ROS ; TF depuis le `g1_description` URDF [physique à confirmer] |
| LiDAR | MID-360 tête, 360°×59°, monté inversé [supposé] | absent | absent | M3 : simuler un anneau de rayons tête (mj_multiRay déjà disponible côté scanner) OU publier un nuage synthétique capteur ; usage scan : complément de carto, jamais un remplacement du RGB-D sans validation |
| IMU | tête/pelvis (unitree) | absent du backend | site `imu` torso + framequat/gyro/accelerometer (xml:577-582) | publier `sensor_msgs/Imu` + TF `imu_link` depuis le sim ; convention d'axes à comparer à l'URDF réel |
| TF robot | `g1_description` URDF (driver officiel) | publiée à la main map→camera (pipeline_backend.py:556-571) | aucune | unicité éditeur TF = sim intégré ; les extrinsèques tête/capteurs viennent de l'URDF officiel, pas réinventées |

### 3.3 Publication ROS 2 cible (éditeur d'état du sim, M3)
- `/camera/color/image_raw` + `/camera/color/camera_info` (intrinsics
  D435i simulés, repère `camera_color_optical_frame`) ;
- `/camera/depth/image_rect_raw` (+ info) — **métrique z-depth**, même
  convention que le pipeline scanner actuel ;
- `/livox/lidar` (`sensor_msgs/PointCloud2`) si le profil LiDAR est
  retenu ;
- `/imu/data` (`sensor_msgs/Imu`) ;
- `/tf` : map→`pelvis`/`base_link` + arbre capteurs issu de l'URDF ;
  `/clock` (le sim est l'unique horloge).
- Compatible avec le driver réel [doc-publique : mêmes noms de
  launch/frames quand possible] — objectif : le scanner consomme la
  même interface en sim et (plus tard) sur le robot réel.

### 3.4 Ce qui reste à confirmer sur l'exemplaire physique [physique à confirmer]
- variante exacte (EDU ? 23/29/43 dof ? bras 5 ou 7 dof ? mains
  optionnelles ?) ;
- pose réelle (extrinsèques) D435i et MID-360 sur la tête (mesure ou
  URDF embarqué du robot) ;
- montée inversée du MID-360 (roll 180°) ;
- version du driver ROS 2 embarquée, profils réels (848×480 ?
  1280×720 ?), fréquences effectives ;
- disponibilité/autorisation du LiDAR pendant le hackathon ;
- qualité/latence réelles du depth (le scanner devra re-calibrer ses
  seuils de validité — jamais de valeurs inventées).

---

## 4. Matrices de compatibilité (mises à jour)

### A. ROS (différences vs révision 1 en gras)

| Fonction | rpl_deploy | G1 Scanner | Adaptation nécessaire |
|---|---|---|---|
| Package ROS | aucun | `g1_recon` (ament_python) | inchangé : intégration par éditeur d'état importé par run_sim.py |
| Capteurs | caméras internes non publiées ; IMU MJCF non publiée | `/camera/*`, `/tf` | **éditeur d'état conforme à la référence D435i/MID-360/IMU (§3.3), pas aux caméras historiques** |
| TF | aucune | map→camera par le backend | unicité éditeur = sim ; arbre capteurs = URDF officiel |
| /cmd_vel | absente | souscrite | injection `target_cmd` ; **commandes limitées à (vx, wz)** |
| Planification | — | allées holonomiques | **réécriture native non-holonomique (§2.1)** |
| Mains Leap | `/leap_motion/*` | — | **déplacé en branche dev/manipulation ; optionnel, jamais requis** |
| Robot réel | DDS Unitree (rt/lowcmd) | — | hors périmètre ; l'éditeur d'état prépare la transition via le driver ROS 2 officiel |

### B. Robot et simulation

| Élément | Ancien scanner | rpl_deploy / référence physique | Décision |
|---|---|---|---|
| Modèle | 23 dof | 29/43 dof rpl ; **variante réelle à confirmer** | rpl_deploy gagne (29 dof scan) ; variante [physique à confirmer] avant M6 |
| Caméra | torso fovy 43/69 | `head_camera` fovy 58 ; **référence = D435i tête** | surcouche XML : body tête `d435i` + intrinsics réels ; ni `head_camera` ni l'ancienne `d435i_rgb_camera` ne font foi |
| LiDAR | absent | absent | prototype anneau rayons tête (M3, optionnel, feature flag) |
| Locomotion | cinématique qpos | policy RPL (vx, wz), vy=0 | **planificateur natif non-holonomique** ; walker scanner bypassé |
| Enveloppe | rayon 0,35 m | géométrie 29 dof différente | re-mesure capsule en pose STAND + en marche (M5) ; marge 0,42 intangible |
| Scènes | 14 scènes objets (GT dispo) | rpl_terrain + métro (GT absente) | registre étendu ; statuts qualité GT-free sur scènes rpl |
| IMU | absente | site `imu` MJCF | publier sensor_msgs/Imu (M3) |
| MuJoCo | 3.3.6 | 3.17.0 | aligner 3.17 ; retest raycast (M2) |

### C. Dépendances (inchangées sauf manipulation)

| Dépendance | Version | Projet | Compatibilité |
|---|---|---|---|
| Python 3.10 / ROS 2 Humble / Ubuntu 22.04 | — | les deux | OK [confirmé] |
| MuJoCo | 3.17.0 | les deux | retest scanner (M2) |
| Open3D | 0.17.0 | scanner | OK, RAM à surveiller avec torch |
| torch ≥ 2.0 (import inconditionnel locomotion.py:6) | — | rpl | CPU-only ; **nécessaire même sans manipulation** (locomotion) — pas déplaçable en dev/manipulation |
| onnxruntime 1.23.2 / pygame 2.6.1 / opencv | — | rpl | OK ; pièges SDL + cv_bridge apt/pip |
| rclpy (mains Leap) + SDK Ultraleap | — | rpl | **dev/manipulation uniquement** ; absence = démarrage normal |
| unitree_sdk2py | — | rpl deploy_real | hors périmètre |

### D. Contrôleurs (état cible)

| Fonction | Implémentation | Interface | Dépendances | Branche |
|---|---|---|---|---|
| Locomotion | policy RPL ONNX + PD 500 Hz | /cmd_vel (vx, wz) → target_cmd ; manette en manual | torch, onnxruntime | dev/3d_reconstruction |
| Hauteur/accroupi | clavier viewer (nudge) | GLFW | — | dev/3d_reconstruction |
| Plan de scan | G1 Scanner natif non-holonomique (§2.1) | publie /cmd_vel + trace | ROS 2 | dev/3d_reconstruction |
| Mains Leap / teleop | hands_leap + leap_ros_publisher | /leap_motion/* | Ultraleap, ROS 2 | **dev/manipulation** |
| Manipulation XR | xr_teleoperate / televuer / unitree_IL_lerobot (références futures) | à étudier en dev/manipulation | à étudier | **dev/manipulation** |

### E. Risques (ajouts et modifications par rapport à la révision 1)

| # | Risque | Effet | Mitigation |
|---|---|---|---|
| R1-R2, R5-R13 | (inchangés : qpos interdit, double commande, caméra absente, TF doubles, depth non métrique, enveloppe, MuJoCo 3.17, Docker/RAM, SDL, RTF, GT absente) | cf. révision 1 | cf. révision 1 |
| **R14** | Planificateur holonomique déguisé : chemins latéraux impossibles détectés trop tard (à l'exécution) | robot bloqué, scan partiel non prévu | génération **nativement non-holonomique** (§2.1) + validation de réalisabilité au moment du plan (connecteur = primitives réalisables), pas après coup |
| **R15** | Dynamique de la policy ignorée (rampes, stand one-way, demi-tours) | dérapage hors allée, approche obstacle trop proche | modèle de commande (bornes + rampes) intégré au coût du lattice ; marges géométriques inchangées ; execution-in-the-loop obligatoire avant validation |
| **R16** | Sim capteurs ≠ matériel réel (position/FOV/extrinsèques) | cartes et reconstructions non transposables au robot | référence = URDF `g1_description` + specs D435i/MID-360 [doc-publique] ; toute divergence simul/réel listée et chiffrée ; **aucune calibration inventée** |
| **R17** | Fuite des dépendances manipulation dans dev/3d_reconstruction | branche scanner non démariable | imports hands/Leap derrière flag optionnel + test « démarre sans » (M8) ; CI simple : import rpl sans Ultraleap |
| **R18** | LiDAR simulé optimiste (parfait) vs réel bruité | fausse confiance carto | LiDAR sim = diagnostic, jamais source unique de vérité opérationnelle ; RGB-D reste le capteur de référence du scan |

---

## 5. Architecture cible (mise à jour)

### 5.1 Répartition des responsabilités

| Sous-système | Propriétaire | Branche |
|---|---|---|
| Robot et modèle physique | rpl_deploy | dev/3d_reconstruction |
| Environnements MuJoCo | rpl_deploy | dev/3d_reconstruction |
| Déplacement clavier/manette | rpl_deploy | dev/3d_reconstruction |
| Contrôle des mains / manipulation | rpl_deploy | **dev/manipulation (séparé)** |
| Reconstruction 3D | G1 Scanner | dev/3d_reconstruction |
| Cartographie RGB-D | G1 Scanner | dev/3d_reconstruction |
| Planification de scan (native non-holonomique) | G1 Scanner | dev/3d_reconstruction |
| Interface opérateur principale | G1 Scanner | dev/3d_reconstruction |

### 5.2 Topologie

```
conteneur unique g1_scan (Ubuntu 22.04 + ROS 2 Humble)
 ├─ run_sim.py (rpl_deploy, --ros-state-publisher --cmd-vel)
 │    publie : /clock, /tf (URDF g1_description), /imu/data,
 │             /camera/* (D435i tête, métrique), /livox/lidar (option)
 │    accepte : /cmd_vel (vx, wz) en mode scan
 ├─ pipeline_backend (G1 Scanner, G1_INTEGRATED=1)
 ├─ scan_manager / zone_runner (plan natif non-holonomique)
 └─ operator_ui :8090
```

### 5.3 Arbitrage de commande (inchangé)
`manual` / `scan` exclusifs sur `/g1_pipeline/mission_mode` ; un seul
éditeur de `target_cmd` actif ; arrêt d'urgence manette toujours actif.

### 5.4 Séparation manipulation (décision 3)
- `controllers/hands_leap.py`, `leap_ros_publisher.py`, le verrou bras
  `ARM_MANIP_POSE` (arbiter.py:6-15) et tout futur XR/teleop →
  **branche `dev/manipulation`** (existante sur origin [confirmé]) ;
- `dev/3d_reconstruction` : `run_sim.py --only locomotion` doit
  fonctionner sans rclpy mains, sans Ultraleap, sans webcam, sans XR
  [confirmé déjà possible : imports optionnels run_sim.py:35-39,168-172] ;
- l'interface entre branches = le contrat d'arbiter existant
  (overrides poignets/doigts) — la manipulation s'intégrera plus tard
  sans bloquer scanner ni locomotion ;
- références futures dev/manipulation : github.com/unitreerobotics/
  xr_teleoperate, televuer, unitree_IL_lerobot.

---

## 6. Docker (inchangé sur le fond)
Une seule image Ubuntu 22.04 + Humble ; ajout mujoco 3.17, onnxruntime,
torch CPU, pygame, opencv (piège cv_bridge) ; `/dev/input` et
`/dev/bus/usb` **optionnels** (manette, Leap) ; mem_limit 6g, objectif
travail ≤ 5 Go mesuré ; network host + X11 + /dev/dri.

---

## 7. Ordre de réalisation et dépendances entre missions (révisé)

| Étape | Contenu | Dépend de | Critères de validation |
|---|---|---|---|
| M2 | Image fusionnée ; scanner sous MuJoCo 3.17/numpy 2.x | — | suite g1_recon verte ; test_depth_raycast pixel-exact 3.17 ; RAM < 5 Go |
| M3 | Éditeur d'état : /clock, /tf (URDF), /imu, RGB-D **D435i tête**, LiDAR option flag | M2 | topics conformes §3.3 ; TF unique ; comparaison intrinsics vs spec D435i [doc-publique] ; d'écart extrinsèque documenté |
| M4 | Injection /cmd_vel (vx, wz) + arbitre manual/scan | M3 | mode exclusif testé ; arrêt manette toujours actif ; aucune commande latérale possible |
| M5 | **Planificateur natif non-holonomique** + enveloppe 29 dof + marges | M4 | chemins = primitives (vx, wz) réalisables vérifiées au plan ; volume balayé re-mesuré ; benchmark marges inchangé ; execution-in-the-loop sur 2 scènes rpl avec correction de trajectoire démontrée |
| M6 | Scènes rpl + registre + preview | M5 | changement de scène UI ; preview cohérente exécution ; scan partiel auto sur métro |
| M7 | Reconstruction E2E + statuts qualité sur scènes rpl | M6 | recon success + quality explicite ; bag conservé si échec ; RAM < 5 Go |
| M8 | Vérification « démarie sans manipulation » | M2 | `--only locomotion` + scanner sans Leap/webcam/XR : import et boot OK, test CI |
| M9 | E2E navigateur, docs, création `dev/3d_reconstruction` | M5-M8 | critères UI ; capture ; rapport |
| — | **dev/manipulation** (hors périmètre) : hands, XR, IL | indépendant | arbitre d'arbiter respecté ; aucune dépendance inverse vers le scanner |

Confirmation matérielle ([physique à confirmer], §3.4) à faire **avant
M6** : variante du robot, extrinsèques capteurs, driver embarqué.

---

## 8. Questions matérielles restant ouvertes

1. Variante exacte du G1 du hackathon (EDU ? dof ? mains ?) — page
   Agorize non scrapable, à lire manuellement ;
2. Extrinsèques réels D435i / MID-360 sur la tête (URDF embarqué ou
   mesure) ; montée inversée du MID-360 [supposé] ;
3. Profils réels du driver embarqué (1280×720×30 ? 848×480 ?), TF publiées ;
4. LiDAR : autorisé/disponible ? profil PointCloud2 réel et bruit ;
5. Latence et qualité du depth réel (seuils de validité du scanner à
   re-calibrer sur mesure, jamais inventés) ;
6. IMU : frame et conventions du driver réel vs site `imu` MJCF ;
7. Comportement de la policy RPL sur les sols/scènes du hackathon
   (entraînée sur rpl_terrain : généralisation métro/objets ?) —
   à tester en sim d'abord (M5), jamais supposé.
