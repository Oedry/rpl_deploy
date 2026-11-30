# M3_VALIDATION — Résultats techniques de l'intégration M3

Branche : `dev/3d_reconstruction` · rpl_deploy · MuJoCo 3.17.0 · ROS 2 Humble ·
image `g1_scan:m2` · G1 29 dof (référence logicielle ; variante physique
hackathon inconnue).

## 1. Périmètre livré

| Sous-phase | Contenu | État |
|---|---|---|
| M3.1 | Scène de référence `rpl_terrain_29dof.xml` chargée sous MuJoCo 3.17 | ✅ validé |
| M3.2 | Rig D435i (`d435_rig.xml`) : mount + 2 caméras + 2 repères optiques + IMU | ✅ validé |
| M3.3 | Pont ROS 2 (`m3_bridge.py`) : /clock, /joint_states, /tf, /imu/data | ✅ validé |
| M3.4 | Flux RGB-D + CameraInfo distincts RGB/depth | ✅ validé (~5.6 Hz) |
| M3.5 | IMU (gravité réinjectée) + TF depuis l'état MuJoCo réel | ✅ validé |
| M3.6 | LiDAR diagnostique optionnel (`/livox/lidar`, OFF par défaut) | ✅ validé |
| M3.7 | Harnais 29 contrôles + sonde + non-régression | ✅ exécuté |
| M3.8 | README_TEST_M3.md + scripts m3_start/stop/status | ✅ commandes testées |

## 2. Scène et modèle

- Scène upstream : `deploy/deploy_mujoco/scene/rpl_terrain_29dof.xml` — jamais
  modifiée. Surcouche générée : `integration/mujoco/generated/rpl_terrain_29dof_m3.xml`
  (générée dans le conteneur par `make_m3_scene.py`, `generated/` non versionné).
- Injection additive du rig dans `torso_link` ; meshdir **absolu** (MuJoCo 3.17
  résout le meshdir relatif par rapport au CWD) ; `offwidth/offheight` 1920×1080
  ajoutés (le `Renderer` MuJoCo exige des offbuffers ≥ résolution caméra).
- 29 joints corps chargés, assets résolus, simulation stable en harnais.

## 3. Rig caméra D435i

- Source : URDF officiel `g1_description` rev_1_0 (29 dof) — `d435_link` parent
  `torso_link`, xyz 0.0576235 0.01753 0.42987, euler 0 0.8308 0 (pitch 47.6°).
- **Offset provisoire +3 cm avant** : à la position URDF exacte, le raycast
  depth mesurait des auto-impacts à 7 mm (coque tête RPL). Offset identifié
  comme PROVISOIRE (`provisional: true` dans la config), à recalibrer sur
  l'exemplaire physique.
- Deux repères optiques distincts : `camera_color_optical_frame` /
  `camera_depth_optical_frame`, quaternions optiques ROS (0.5,0.5,−0.5,−0.5).
- FOV documentaires respectés : RGB fovy 42°, depth fovy 58° (D435 : depth
  87°×58°, RGB 69°×42° — la fovy verticale est la contrainte liante).
- Résolutions : RGB 1280×720, depth 848×480. Fréquence cible 15 Hz :
  **non atteinte** (voir §6).
- Vérification : TF publié `d435_link` == chaîne MuJoCo directe à ±1 mm
  (0.0537, 0.0175, 0.4839 dans `map` au banc).

## 4. Pont ROS 2 (architecture)

- `tick(m, d)` appelé à CHAQUE pas physique (500 Hz) : copie verrouillée des
  champs utiles dans un snapshot (`_snap`). Aucun accès concurrent à MjData.
- Thread état (50 Hz) : /clock (temps sim), /joint_states (29 joints, noms XML
  réels), /tf (map→pelvis→torso_link→d435_link→optiques ; **un seul éditeur TF**),
  /imu/data.
- Thread capture (pool de 3 `MjData` recyclés — `mj_copyData` exige un dest
  préalloué en 3.17) : rendu RGB EGL, depth par **raycast CPU `mj_multiRay`**
  sur copie. File bornée : en surcharge on saute/recycle une frame, la physique
  n'est jamais bloquée.
- Depth : z-depth métrique (dist·zfac), `0.0` = invalide, buffer normal 1D
  aplati 3·nray (spécifique MuJoCo 3.17, repli 3.3.x prévu), `ray_group[0]+[2]`
  (le sol RPL est en geom group 2 — découvert en test).
- IMU : l'accéléromètre MuJoCo **exclut la gravité** ; le pont la réinjecte
  (acc = (0,0,9.81) au repos, |acc| = 9.810 mesuré). Covariances = −1 (inconnu,
  pas de fausse calibration).
- Hook `run_sim.py` : `PAD_ROS2_BRIDGE=1` (défaut OFF), échec = avertissement
  sans crash, close propre en sortie.

## 5. Tests exécutés (tous réels, aucune simulation de test)

### A. Harnais de vérification — `integration/ros2/test_m3_verify.py` : **29/29 PASS**
(harnais headless, banc cloué, 30 s). Contrôles : clock 50 Hz monotone ;
joint_states 29 joints noms XML ; chaîne TF complète + concordance ±1 mm ;
IMU |acc|=9.810, gyro≈0, quaternion normalisé ; RGB 1280×720 rgb8 non vide ;
depth 848×480 32FC1 100 % valide ; **reprojection du sol depuis depth →
z_map ≈ 0 (±3 cm)** ; CameraInfo fx = (h/2)/tan(fovy/2) pour les deux flux ;
frame_id optiques corrects.

### B. LiDAR optionnel
Config `m3_bridge.lidar.enabled: true` (config temporaire via
`PAD_INTEGRATION_CONFIG`) : `/livox/lidar` PointCloud2 **reçu** — 114 points,
frame `mid360_link`, stamps sim, ~5 Hz. Par défaut : OFF (vérifié). Anneau de
raycasts diagnostique, jamais source opérationnelle.

### C. Chemin opérateur — `run_sim.py configs/rpl_lane.yaml` + viewer + pont
- Démarrage OK sans manette (`PAD_ALLOW_NO_PAD=1`), policy ONNX chargée,
  pont actif, viewer X11 affiché.
- 22/29 PASS : les 7 échecs sont cohérents avec un robot **en mouvement
  violent** (IMU acc 42 m/s², gyro non nul, TF mouvants, reprojection TF/image
  désynchronisée pendant l'instabilité).
- **Chutes répétées à partir de ~12 s de sim.** Contrôle sans pont ni surcouche
  (upstream pur) : **trajectoire déterministe identique** (mêmes positions/vitesses
  à chaque t). Conclusion à l'époque de M3 : l'instabilité stance-sans-manette
  était **inhérente à rpl_deploy** sur ce terrain, PAS une régression M3.
- **CORRECTION M4 (investigation + M4.0)** : la cause racine de ces chutes n'est
  PAS une instabilité intrinsèque de la politique, mais le **mapping
  positionnel erroné des actionneurs** (`ctrl[:29]` écrivait les sorties
  articulaires dans les 6 actionneurs de base libre, indices 0–5). Le mapping
  par nom (`rpl_actuators.py`, M4.0) donne 180 s de stance stable + 5×30 s
  sans chute. Voir `REPORT_M4.md` et `docs/M4_ACTUATOR_REFERENCE.md`.
  Le défaut STAND/WALK unidirectionnel secondaire (`rpl_lane.py`) reste,
  lui, reporté à M5a.
- **Anomalie /clock observée** (mode opérateur, RTF ≈ 0.4) : réordonnancement
  transport profond (stamps en avance/retard jusqu'à −1.64 s, ~1 % des msgs)
  sous charge (viewer GLX logiciel + chute). Le stamp reste le temps sim vrai ;
  en harnais (RTF 1.0, sans viewer) l'ordre est monotone (≥99.5 %). Les
  consommateurs `use_sim_time` doivent tolérer un léger réordonnancement.

### D. Stabilité longue durée
- 240 s (m3_test2) et 300 s (m3_stab) : sortie propre (exit 0), RTF 0.9993,
  step 499.6 Hz, pub 50.0 Hz, caméra 5.5-5.6 Hz stable, **RAM plate ≈ 0.81 Go**
  (limite conteneur 5 Go), aucune fuite visible, aucun crash.

## 6. Performances (harnais, machine 14 Go hôte)

| Métrique | Mesuré | Cible | Écart |
|---|---|---|---|
| RTF physique | 1.00 | ≥ 1 | — |
| Boucle physique | 499.6-500 Hz | 500 Hz | — |
| État ROS (clock/joints/TF/IMU) | 50.0 Hz | 50 Hz | — |
| Caméra RGB-D | 5.5-5.7 Hz | 15 Hz | **limite raycast CPU ~175 ms/frame** |
| RAM conteneur | ~0.81 Go | < 5 Go | — |
| CPU conteneur | ~420-460 % (4-5 cœurs) | — | — |

Le goulot est le raycast depth CPU (848×480 = 407k rayons). Options futures
(documentées, non décidées) : réduire la résolution depth, réduire la fréquence
caméra, ou réutiliser le rendu GPU depth si un backend GL fiable est établi.
Décision reportée à M4 selon les besoins réels du scanner.

## 7. Environnement DDS découvert (pièges conteneur)

1. L'entrypoint de l'image `g1_scan:m2` écrase `CYCLONEDDS_URI` (force `lo`) et
   `ROS_DOMAIN_ID=1` → lancer avec `--entrypoint /bin/bash` + `source
   /opt/ros/humble/setup.bash`.
2. Multicast `lo` indisponible en conteneur → `integration/config/cyclonedds.xml`
   force l'interface `eth0` ; chemin NU (sans `file://`) dans `CYCLONEDDS_URI`.
3. `ROS_LOCALHOST_ONLY=1` casse la découverte ici — à ne pas utiliser.
4. Domaines de test : 77 (M3) — le conteneur scanner `g1_scan` (domaine 1) ne
   interfère pas.

## 8. Compatibilité scanner (analyse, pas de portage — réservé à M4+)

- Topics cibles de `integration/config/integrated_session.yaml` (alignés sur
  `pipeline_backend.py:94-114`) : désormais **réellement publiés**.
- Encodages publiés : rgb8 / 32FC1 (mètres). Le scanner consommait du
  `32FC1` métrique : cohérent — à confirmer par replay M4.
- Profondeur `0.0` = invalide : convention standard RealSense, à traiter
  explicitement côté consommateur.
- TF : `map → pelvis → … → d435_link` publiée par le simulateur seul (unicité).
  Le scanner doit consommer ces TF et non les siennes.

## 9. Limitations restantes

1. Fréquence caméra 5.6 Hz < 15 Hz cible (raycast CPU) — décision M4.
2. Défaut STAND/WALK unidirectionnel upstream (M5a) — les chutes elles-mêmes
   sont corrigées par le mapping M4.0.
3. Calibration physique (intrinsics/extrinsiques, montage D435i réel) inconnue
   — `null` dans la config, valeurs provisoires marquées `provisional: true`.
4. LiDAR = diagnostic (anneau de raycasts), pas un modèle fidèle MID-360 ;
   orientation du MID-360 dépendante de la variante (pré-rev droit vs montages
   inversés) — à confirmer sur l'exemplaire.
5. IMU : conventions du driver réel (gravité, repère) à comparer en M5.
6. rqt_image_view non installé dans l'image — visualisation par echo/tf2_echo.
7. RTF ≈ 0.4 en mode opérateur avec viewer (rendu logiciel) — mesuré, cause
   probable rendu GLX logiciel + contacts de chute, non isolée davantage.

## 10. Non-régression

- Trajectoire `run_sim` identique avec et sans pont (contrôle effectué) —
  le pont n'affecte pas la physique.
- Aucune modification upstream (surcouche additive uniquement) ; scènes et
  assets d'origine intacts (`git diff` sur `deploy/` = hook run_sim uniquement).
- Tests M2 : re-exécutés après les changements (voir §5 et rapport M3).
