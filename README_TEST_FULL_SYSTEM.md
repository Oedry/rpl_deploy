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
- Aucun périphérique requis : pas de Leap Motion, webcam, manette, XR.
- Variables d'environnement gérées par le script (ROS_DOMAIN_ID=77,
  ROS_LOCALHOST_ONLY=1, rmw_cyclonedds_cpp) — ne pas les définir
  manuellement dans le terminal hôte pour cet usage.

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
suivant :

1. conteneur Docker `g1_scanner` (image g1_scan:m2) ;
2. simulateur RPL (scène `rpl_terrain_29dof_m3`, pont M3, pont M4,
   boucle physique effectivement en cours) ;
3. scan_manager (action `scan_object_exec`) ;
4. orchestrateur de mission M5 (façade `/scan_object`) ;
5. UI opérateur (port 8090) ;
6. réception effective du flux RGB.

À la fin, il affiche l'URL de l'UI. Variables utiles :
`UI_PORT=8090` (défaut), `NAME=g1_scanner` (défaut), `IMAGE=g1_scan:m2`.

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
  ros2 topic list
  timeout 5 ros2 topic echo --once /clock
  timeout 5 ros2 topic hz /camera/color/image_raw'
```

Topics attendus : `/clock`, `/tf`, `/tf_static`, `/joint_states`,
`/imu/data`, `/camera/color/image_raw`, `/camera/depth/image_rect_raw`,
`/camera/color/camera_info`, `/camera/depth/camera_info`, `/cmd_vel`,
`/cmd_vel_manual`, `/estop`, `/g1_pipeline/mission_state`.

## 4. UI opérateur

Ouvrir **http://127.0.0.1:8090/** (console G1 Scanner, en anglais).

- Vue RGB et depth live, vue de dessus (environment map), état robot
  (pose réelle issue des TF), diagnostic capteurs.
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
  source /opt/ros/humble/setup.bash && source /rpl/integration/scanner/ros_ws/install/setup.bash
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
conteneurs ou processus). Vérification :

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
| UI injoignable | `docker logs g1_scanner` ; vérifier le mapping de port `-p 127.0.0.1:8090:8090` |
| Flux RGB absent | `docker exec g1_scanner tail -40 /tmp/g1_sim.log` (backend EGL/CPU) |
| RAM saturée | ne lancer qu'une instance ; `docker stats g1_scanner` |
| Mission PAUSED (watchdog) | flux /cmd_vel interrompu > 5 s ; relancer la mission depuis l'UI |

## 9. Résultats attendus

- `/status` : camera live (age < 1 s), robot_pose non nulle, coverage
  qui progresse pendant une mission.
- Fréquences observées (machine de référence, RTF ~0.3 en charge) :
  RGB ~5.6 Hz, depth ~5.6 Hz, /clock 50 Hz... (voir
  docs/M5_INTEGRATION_REPORT.md pour les mesures exactes).
- Mission test (§5) : passe par CAPTURING à chaque viewpoint, termine
  COMPLETED avec reconstruction exportée, ou PAUSED/ERROR avec détail
  exploitable.

## 10. Limitations connues (voir docs/M5_INTEGRATION_REPORT.md)

- Calibration D435i provisoire (montage hackathon non confirmé, offset
  3 cm) — intrinsics/extrinsics identifiés PROVISOIRES.
- Limites vitesse autonome PROVISOIRES (vx 0.32, wz 0.4, cap virage
  0.25) — enveloppe de sécurité, pas la caractérisation complète.
- Défaut STAND/WALK unidirectionnel du contrôleur natif : contourné par
  le watchdog/stance côté autonome, non corrigé en usage manuel.
- ~14 Go de rosbag par mission complète (8 vues, RGB 1280x720) —
  nettoyer les bags après validation.
- Aucune validation sur robot physique.
