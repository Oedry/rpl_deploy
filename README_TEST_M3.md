# README_TEST_M3 — Tester l'intégration simulateur RPL ↔ ROS 2

**Dernière validation : commit M3.8 (branche `dev/3d_reconstruction`).** Toutes les
commandes ci-dessous ont été exécutées et leur sortie vérifiée le jour même.

## Ce que fait ce système

Le simulateur RPL (`deploy/deploy_mujoco/run_sim.py`, G1 29 dof, MuJoCo 3.17)
reste la **source unique de vérité** (physique, pose, capteurs). Un pont optionnel
(`integration/ros2/m3_bridge.py`, activé par `PAD_ROS2_BRIDGE=1`) publie son état
réel dans ROS 2 Humble :

| Topic | Type | Fréquence mesurée |
|---|---|---|
| `/clock` | `rosgraph_msgs/Clock` | 50 Hz (temps sim) |
| `/joint_states` | `sensor_msgs/JointState` | 50 Hz, 29 joints |
| `/tf` | `tf2_msgs/TFMessage` | 50 Hz : `map → pelvis → torso_link → d435_link → 2 repères optiques` |
| `/imu/data` | `sensor_msgs/Imu` | 50 Hz |
| `/camera/color/image_raw` | `sensor_msgs/Image` | 1280×720 rgb8, ~5.6 Hz mesuré (cible 15) |
| `/camera/depth/image_rect_raw` | `sensor_msgs/Image` | 848×480 32FC1, ~5.6 Hz mesuré (cible 15) |
| `/camera/color/camera_info`, `/camera/depth/camera_info` | `sensor_msgs/CameraInfo` | idem images |
| `/livox/lidar` (option) | `sensor_msgs/PointCloud2` | OFF par défaut (`m3_bridge.lidar.enabled`) |

**Limitation connue** : la profondeur est calculée par raycast CPU (`mj_multiRay`),
~175 ms/frame → ~5.6 Hz au lieu de 15 Hz. C'est la limite actuelle du chemin CPU ;
résolution/fréquence sont configurables dans `integration/config/integrated_session.yaml`.

## 1. Prérequis

- Hôte Linux avec Docker ; 14 Go RAM hôte (conteneur limité à 5 Go) ;
  un seul job lourd à la fois.
- Image Docker `g1_scan:m2`. Vérifier : `docker image inspect g1_scan:m2 >/dev/null && echo OK`
  - Si absente : l'image est construite depuis le projet G1 Scanner (Ubuntu 22.04 +
    ROS 2 Humble + MuJoCo 3.17 + Open3D 0.17 + NumPy < 2). Voir le dépôt g1_scan,
    branche v4 (Dockerfile + docs M2). Ne pas improviser de rebuild.
- Pour le mode opérateur (viewer) : serveur X11 sur `:0`, `/dev/dri` présent.
- Aucun périphérique obligatoire : **manette, Leap Motion et webcam sont optionnels**.
  Sans manette, le simulateur démarre en stance (`PAD_ALLOW_NO_PAD=1`).

## 2. Démarrage (une commande)

```bash
cd /home/camille/Documents/rpl_deploy
scripts/m3_start.sh          # harnais headless 120 s (reproductible)
# ou : scripts/m3_start.sh 300            # 300 s
# ou : M3_MODE=operator scripts/m3_start.sh   # run_sim.py complet + viewer X11
```

Le script génère d'abord la scène M3 (`integration/mujoco/make_m3_scene.py`,
surcouche additive — upstream jamais modifié), puis démarre le conteneur
`m3_sim` (limité 5 Go). La scène est générée dans le conteneur (chemins `/rpl/...`).

⚠️ **Mode opérateur (constaté en test, RÉINTERPRÉTÉ EN M4)** : sans manette, la
policy RPL sur `rpl_terrain_29dof` finissait par chuter (à partir de ~12 s de
sim). Comportement **identique sans le pont M3** (trajectoires déterministes
identiques) : ce n'est PAS une régression M3. **Cause racine identifiée en
M4.0** : mapping positionnel erroné des actionneurs (`ctrl[:29]` écrivait les
sorties articulaires dans les 6 actionneurs de base libre) — corrigé par le
mapping par nom `rpl_actuators.py` (180 s de stance stable + 5×30 s, voir
`REPORT_M4.md`). Reste un défaut STAND/WALK unidirectionnel mineur, reporté
à M5a.

## 3. Vérification

```bash
# A. Sonde rapide (tous les topics, ~10 s) :
scripts/m3_status.sh
# Attendu : 8 topics listés [OK], pas de [ABSENT].

# B. Vérification exhaustive (29 contrôles : géométrie, TF, IMU, reprojection) :
docker exec m3_sim bash -c "source /opt/ros/humble/setup.bash && \
  export ROS_DOMAIN_ID=77 CYCLONEDDS_URI=/rpl/integration/config/cyclonedds.xml && \
  cd /rpl && python3 integration/ros2/test_m3_verify.py 30"
# Attendu en harnais headless : 29/29 PASS.
```

## 4. Visualisation

```bash
# Images RGB et depth (si rqt est installé dans l'image) :
docker exec -e DISPLAY=:0 m3_sim bash -c "source /opt/ros/humble/setup.bash && \
  export ROS_DOMAIN_ID=77 CYCLONEDDS_URI=/rpl/integration/config/cyclonedds.xml && \
  rqt_image_view"    # puis choisir /camera/color/image_raw ou /camera/depth/image_rect_raw

# En ligne de commande (sans GUI) — toujours disponible :
docker exec m3_sim bash -c "source /opt/ros/humble/setup.bash && \
  export ROS_DOMAIN_ID=77 CYCLONEDDS_URI=/rpl/integration/config/cyclonedds.xml && \
  timeout 5 ros2 topic echo /imu/data --once && \
  timeout 5 ros2 topic echo /camera/color/camera_info --once && \
  timeout 5 ros2 run tf2_ros tf2_echo map d435_link"

# Viewer MuJoCo : en mode opérateur uniquement (M3_MODE=operator), la fenêtre
# s'ouvre directement sur le bureau (DISPLAY :0).
```

Preuves visuelles commitées : `integration/reports/m3_rgb_sample.png` (vue tête :
mains + sol damier) et `m3_depth_sample.png` (mains proches sombres, sol en dégradé).

## 5. Arrêt

```bash
scripts/m3_stop.sh
# N'agit QUE sur les conteneurs préfixés m3_ — jamais les autres (g1_scan, etc.).
docker ps -a | grep m3_    # doit être vide
```

## 6. Dépannage

| Symptôme | Cause / remède |
|---|---|
| Topics absents dans une sonde | `ROS_DOMAIN_ID` différent entre émetteur et récepteur → exporter `ROS_DOMAIN_ID=77` des deux côtés. |
| Rien ne se publie malgré le bon domaine | Le `ENTRYPOINT` de l'image g1_scan écrase `CYCLONEDDS_URI` (force `lo`) → utiliser `--entrypoint /bin/bash` + `source /opt/ros/humble/setup.bash` (les scripts m3_* le font déjà). |
| `ROS_LOCALHOST_ONLY=1` | À NE PAS utiliser ici : casse la découverte CycloneDDS en conteneur. |
| `CYCLONEDDS_URI=file://...` ignoré | Mettre le chemin NU : `CYCLONEDDS_URI=/rpl/integration/config/cyclonedds.xml` (multicast `lo` indisponible en conteneur → config force `eth0`). |
| `FatalError: an OpenGL platform library has not been loaded` | `MUJOCO_GL=egl` absent. Toujours lancer avec `-e MUJOCO_GL=egl --device /dev/dri` (le bug EGL/amdgpu de la machine est contourné par le chemin EGL headless). |
| `cannot open display` (mode opérateur) | `xhost +local:docker` puis `-e DISPLAY=:0 -v /tmp/.X11-unix:/tmp/.X11-unix:rw`. |
| Scène introuvable / meshdir | Générer la scène **dans le conteneur** (`make_m3_scene.py` écrit des chemins `/rpl/...`) ; le meshdir MuJoCo 3.17 est résolu par rapport au CWD → absolu. |
| `Renderer` exception sur la taille | `offwidth/offheight` ≥ résolution caméra (géré par la surcouche : 1920×1080). |
| OOM hôte | Le conteneur est limité à 5 Go (`--memory=5g --memory-swap=5g`). Ne lancer qu'un conteneur lourd à la fois ; vérifier `docker ps` avant toute relance ; `scripts/m3_stop.sh` après usage. |
| Le robot tombe (mode opérateur) | Limite upstream stance-sans-manette (identique sans pont M3) — voir §2. Utiliser une manette pour piloter. |

## 7. Résultats attendus

- `m3_status.sh` : 8 topics `[OK]`, stamps en temps simulation (petits nombres,
  pas de wallclock).
- `test_m3_verify.py` (harnais) : **29/29 PASS**, dont :
  - TF `d435_link` == chaîne MuJoCo directe à ±1 mm ;
  - IMU |acc| = 9.81 m/s² au repos (gravité correctement réinjectée) ;
  - reprojection du sol depuis la depth → z_map ≈ 0 (±3 cm) ;
  - CameraInfo : fx cohérents avec chaque fovy (RGB 42°, depth 58°).
- Harnais 300 s : RTF ≈ 1.00, physique 500 Hz, pub 50 Hz, RAM ~0.8 Go.

## 8. Limitations

- **Fonctionnel (validé)** : /clock, /joint_states, /tf, /imu/data, RGB, depth,
  CameraInfo, LiDAR optionnel — tous reçus et vérifiés sur session réelle.
- **Simulation approximative** : D435i simulée (fovy 42°/58°, repères optiques
  distincts) d'après l'URDF officiel + offset 3 cm anti-auto-occlusion de la
  coque tête RPL ; profondeur par raycast CPU (pas de rendu de profondeur GPU) ;
  LiDAR = anneau de raycasts diagnostique (PAS un modèle fidèle du MID-360).
- **Calibration physique inconnue** : intrinsics/extrinsiques de l'exemplaire
  hackathon non mesurés — `null` dans `integrated_session.yaml`, jamais inventés.
- **Non atteint** : 15 Hz caméra (5.6 Hz mesurés, limite raycast CPU documentée).
- **Non traité ici (M5a)** : instabilité stance-sans-manette (upstream),
  caractérisation locomotion, certification STAND.
- **Non testé** : rqt_image_view (non installé dans l'image) ; consommation
  longue durée > 5 min.
