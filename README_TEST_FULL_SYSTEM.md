# README_TEST_FULL_SYSTEM — Démarrage du système G1 Scanner intégré (M5)

Dernière mise à jour : 30/11/2026, branche `dev/3d_reconstruction`.
Ce document décrit la procédure de démarrage et de test du système
complet : simulateur RPL (MuJoCo + G1 + politique ONNX), ponts ROS 2
M3 (état/caméras) et M4 (commande), scanner G1 (reconstruction TSDF) et
UI opérateur web.

## 1. Prérequis

- Docker (testé avec l'image **g1_scan:m2**, présente localement :
  vérifier avec `docker image inspect g1_scan:m2`).
- Un serveur X local (le viewer MuJoCo) — ou aucun si mode headless.
- RAM : 14 Go conseillé minimum (le conteneur est limité à 6 Go).
- Leap Motion/Ultraleap (et son SDK Python) requis pour piloter les mains ;
  le simulateur et l'UI démarrent aussi sans publisher.
- ROS 2 Humble et CycloneDDS côté hôte requis pour le publisher Leap.
  Le conteneur utilise le réseau host afin que le publisher hôte et le
  simulateur partagent le même domaine DDS local.
- Une manette reste facultative. Le script fixe ROS_DOMAIN_ID=77,
  ROS_LOCALHOST_ONLY=1 et rmw_cyclonedds_cpp dans le conteneur.

## 2. Démarrage — une commande

```bash
cd /home/camille/Documents/rpl_m4        # worktree dev/3d_reconstruction
./scripts/start_g1_scanner.sh
```

Sans viewer graphique (viewer MuJoCo rendu sous Xvfb dans le conteneur) :

```bash
HEADLESS=1 ./scripts/start_g1_scanner.sh
```

Le script démarre et **vérifie** chaque composant avant de passer au
suivant, notamment `/status` depuis l'hôte (HTTP 200, type JSON valide,
corps JSON parsable), une image RGB-D complète et une frame JPEG émise par
`/stream.mjpeg`. L'UI écoute uniquement sur `127.0.0.1`; Docker utilise
le réseau host pour permettre au publisher Leap hôte de joindre ROS 2.
Le script construit l'overlay `g1_interfaces` sous
`/tmp/g1_scanner_ros_ws` à chaque lancement. Les modules Python `g1_recon`
sont exécutés directement depuis la worktree montée (sans installation
editable, incompatible avec le setuptools présent dans l'image).
Un ancien conteneur sans label n'est arrêté que si son image et son montage
`<worktree> -> /rpl` correspondent exactement à cette worktree.

1. conteneur Docker `g1_scanner` (image g1_scan:m2) ;
2. simulateur G1 43 DoF sur RICO
   (`deploy/deploy_mujoco/scene/rico_scene_g1_43dof_static.xml`) avec
   `configs/rpl_lane_43dof.yaml`, les deux mains, les ponts M3/M4 et la
   boucle physique effectivement en cours ;
3. scan_manager (action `scan_object_exec`) ;
4. orchestrateur de mission M5 (façade `/scan_object`) ;
5. UI opérateur (port 8090) ;
6. réception effective du flux RGB.

À la fin, il affiche l'URL de l'UI. Variables utiles :
`UI_PORT=8090` (défaut), `NAME=g1_scanner` (défaut), `IMAGE=g1_scan:m2`.

### Publisher Leap Motion (terminal séparé)

Lancer le publisher sur l'hôte avec le SDK Ultraleap disponible dans
l'environnement Python actif. Il utilise les topics et types déjà attendus
par le contrôleur des mains (`PoseArray` et `PoseStamped`) :

```bash
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=/home/camille/Documents/rpl_m4/integration/config/cyclonedds.xml
cd /home/camille/Documents/rpl_m4/deploy/deploy_mujoco
python leap_ros_publisher.py
```

Le publisher émet `/leap_motion/left/fingers`, `/leap_motion/right/fingers`,
`/leap_motion/left/wrist_pose` et `/leap_motion/right/wrist_pose`. Le
simulateur attend ces flux sans désactiver la locomotion; le script de
démarrage conserve le verrou d'arbitrage des bras et autorise les commandes
de déplacement.

## 3. Vérification

Depuis le terminal hôte :

```bash
# UI et données live
curl -s http://127.0.0.1:8090/status | python3 -m json.tool
#   -> "camera": {"live": true, ...}, "robot_pose": [...]
#   -> "coverage": {"sectors_covered": N, "sectors_total": 12}

# Dans le conteneur : topics ROS 2
docker exec g1_scanner bash -c '
  source /opt/ros/humble/setup.bash
  export ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
  export CYCLONEDDS_URI=/rpl/integration/config/cyclonedds.xml
  ros2 topic list
  ros2 topic echo --once /joint_states
  timeout 5 ros2 topic echo --once /clock
  timeout 5 ros2 topic hz /camera/color/image_raw'
```

Topics attendus : `/clock`, `/tf`, `/tf_static`, `/joint_states`,
`/imu/data`, `/camera/color/image_raw`, `/camera/depth/image_rect_raw`,
`/camera/color/camera_info`, `/camera/depth/camera_info`, `/cmd_vel`,
`/cmd_vel_manual`, `/estop`, `/g1_pipeline/mission_state` et les quatre
topics Leap ci-dessus. `/joint_states` doit contenir 43 joints non libres,
dont 14 joints de mains.

## 4. UI opérateur

Ouvrir **http://127.0.0.1:8090/** (console G1 Scanner, en anglais).

- Vue RGB et depth live, vue de dessus (environment map), état robot
  (pose réelle issue des TF), diagnostic capteurs.
- La liste « Environnements » ne propose que RICO.
- Définir la zone/mission de scan, démarrer (`Start scan`),
  pause/reprise/annulation, arrêt d'urgence (`Stop` → estop durable).
- Bouton **Precision: off/ON (0.3x)** : téléopération de précision —
  échelle 0.3 appliquée côté serveur sur `/cmd_vel_manual` (PROVISOIRE,
  non caractérisée). Le mode manuel normal reste inchangé. Vérifiable
  par `ros2 topic echo /cmd_vel_manual` : vx=0.09 pour une commande
  clavier vx=0.3.
- Progression de la reconstruction et résultats/exports.

### Pilotage clavier / manette

- **Clavier (UI)** : ZQSD/flèches → POST `/drive` → `/cmd_vel_manual`
  → arbitre M4 → contrôleur RPL. 10 Hz, chemin identique à la
  référence (aucune écriture directe MuJoCo).
- **Manette** : manette Xbox native via pygame dans `locomotion.py`
  (comportement strictement identique à dev/mujoco). Le script passe
  `/dev/input` au conteneur si présent ; sans manette,
  `PAD_ALLOW_NO_PAD=1` garde un démarrage propre (stance seule).
- **Flèches du viewer MuJoCo** (mode non-headless) : avant/arrière,
  `B` = verrou bras (inchangé, comportement dev/mujoco).

## 5. Mission de scan (test rapide en ligne de commande)

```bash
docker exec g1_scanner bash -c '
  source /opt/ros/humble/setup.bash && source /tmp/g1_scanner_ros_ws/install/setup.bash
  export ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
  ros2 topic pub --once /g1_pipeline/mission_cmd std_msgs/msg/String \
    "{data: \"\"{\\\"cmd\\\":\\\"start\\\",\\\"x\\\":0.9,\\\"y\\\":0.0,\\\"z\\\":0.2,\\\"bounding_radius\\\":0.45,\\\"view_count\\\":4}\"\"}"
  # suivi :
  timeout 30 ros2 topic echo /g1_pipeline/mission_state'
```

États observables : IDLE → INITIALIZING → PLANNING → NAVIGATING →
STOPPING → STABILIZING → CAPTURING → INTEGRATING → QUALITY_CHECK →
COMPLETED (ou PAUSED/ERROR/SAFE_STOP avec détail).

## 6. Visualisation du simulateur

Mode non-headless : la fenêtre MuJoCo (viewer run_sim) s'ouvre sur le
display hôte. En headless, seuls les flux ROS/caméras sont disponibles
(rendu EGL CPU).

## 7. Arrêt — une commande

```bash
./scripts/stop_g1_scanner.sh
```

Ordre : arrêt locomoteur sécurisé (mission en cours → safe stop) →
arrêt des composants scanner → arrêt des bridges → arrêt du conteneur.
Le script ne touche QUE le conteneur `g1_scanner` (jamais d'autres
conteneurs ou processus). Le publisher Leap lancé séparément sur l'hôte
n'est pas arrêté par ce script : l'arrêter avec Ctrl+C dans son terminal.
Vérification :

```bash
docker ps --format '{{.Names}}' | grep g1_scanner   # ne doit rien afficher
ss -tlnp | grep 8090                                # port libéré
```

## 8. Dépannage

| Symptôme | Cause / solution |
|---|---|
| `image g1_scan:m2 absente` | reconstruire l'image (voir docs/M2_VALIDATION.md) |
| Aucun topic visible | vérifier `docker exec g1_scanner env | grep ROS_` ; ROS_DOMAIN_ID doit être identique dans le conteneur |
| Viewer MuJoCo absent (mode non-headless) | `xhost +local:docker` sur l'hôte, relancer sans HEADLESS |
| GLFW / X11 error au lancement headless | le script utilise déjà Xvfb ; vérifier `docker exec g1_scanner grep -i glfw /tmp/g1_sim.log` |
| gladLoadGL / EGL error | utiliser `HEADLESS=1` (rendu EGL) — bug amdgpu connu |
| UI injoignable | `docker logs g1_scanner` ; vérifier que le serveur écoute sur `127.0.0.1:${UI_PORT}` |
| Publisher Leap sans messages | vérifier ROS_DOMAIN_ID=77, `CYCLONEDDS_URI`, le SDK Ultraleap et le branchement du capteur |
| Flux RGB absent | `docker exec g1_scanner tail -40 /tmp/g1_sim.log` (backend EGL/CPU) |
| Conteneur `g1_scanner` refusé par le script | le script ne réutilise que le conteneur étiqueté par cette worktree ; un conteneur non étiqueté ou issu d'une autre worktree reste intact |
| RAM saturée | ne lancer qu'une instance ; `docker stats g1_scanner` |
| Mission PAUSED (watchdog) | flux /cmd_vel interrompu > 5 s ; relancer la mission depuis l'UI |

## 9. Résultats attendus

- `/status` : camera live (age < 1 s), robot_pose non nulle, coverage
  qui progresse pendant une mission.
- Le lancement vérifie qu'une image récente est reçue, mais ne garantit
  pas une fréquence cible : mesurer RGB/depth sur la machine et la scène
  réellement utilisées avant d'annoncer un débit.
- Mission test (§5) : passe par CAPTURING à chaque viewpoint, termine
  COMPLETED avec reconstruction exportée, ou PAUSED/ERROR avec détail
  exploitable.

## 10. Limitations connues (voir docs/M5_INTEGRATION_REPORT.md)

- RICO 43 DoF utilise `head_camera` pour les images couleur et profondeur
  simulées ; la résolution vient de `integrated_session.yaml` et la
  calibration est une approximation MuJoCo, pas une calibration matérielle.
- Le rig D435i et son montage provisoire (offset 3 cm) ne s'appliquent qu'aux
  scènes qui contiennent explicitement `d435_color`/`d435_depth`.
- Limites vitesse autonome PROVISOIRES (vx 0.32, wz 0.4, cap virage
  0.25) — enveloppe de sécurité, pas la caractérisation complète.
- Défaut STAND/WALK unidirectionnel du contrôleur natif : contourné par
  le watchdog/stance côté autonome, non corrigé en usage manuel.
- ~14 Go de rosbag par mission complète (8 vues, RGB 1280x720) —
  nettoyer les bags après validation.
- Aucune validation sur robot physique.
