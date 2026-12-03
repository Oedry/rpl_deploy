# Conteneurs Docker — lancement complet du système

Ce dépôt se lance en conteneurs Docker (ROS 2 Humble). Tous les conteneurs sont en
`network_mode: host` et partagent le même `ROS_DOMAIN_ID` (0) et le même profil
Fast DDS **UDP-only** (`deploy/deploy_mujoco/docker/fastdds_udp.xml`) : ils se
découvrent automatiquement, sans réseau bridge.

```
                    navigateur (manette/clavier) ou g1ctl.py
                              │  HTTP 127.0.0.1:8080
                              ▼
  ┌──────────────────┐  /g1/cmd_vel, /g1/teleop/estop  ┌──────────────────────┐
  │  g1_teleop       │ ───────────────────────────────► │  g1_simulation       │
  │  (serveur web    │ ◄─────────────────────────────── │  (MuJoCo + policy    │
  │  de téléop)      │   /g1/mid360/points, /g1/d435i/* │   RPL, bridge ROS 2) │
  └──────────────────┘                                  └──────────────────────┘
                              ▲                                        │
                              │ mêmes topics                           ▼
                    ┌──────────────────────┐
                    │  g1_reconstruction   │   (nuage de points, reconstruction)
                    └──────────────────────┘
```

## Les trois conteneurs

| Conteneur | Compose | Ce qu'il lance | Rôle |
|---|---|---|---|
| `g1_simulation` | `deploy/deploy_mujoco/docker/compose.yaml` | `run_sim.py` (viewer Xvfb) + bridge `ros2_sensors.py` | Simulateur MuJoCo G1 43 DDL, publie caméra/LiDAR, suit `/g1/cmd_vel` (`TELEOP_ROS=1`) |
| `g1_reconstruction` | `reconstruction/docker/compose.yaml` | `ros2 launch g1_reconstruction reconstruction_mujoco.launch.py` | Reconnaissance 3D depuis les flux du simulateur |
| `g1_teleop` | `reconstruction/docker/compose.yaml` (service `teleop`) | `tools/teleop/server.py` | Interface web de téléopération sur `http://127.0.0.1:8080` (serveur lié à 127.0.0.1 uniquement) |

## Prérequis

- Docker + le plugin `docker compose`.
- Pour `g1_reconstruction` uniquement : un serveur X sur le host (`DISPLAY` est
  transmis au conteneur).
- Les images se construisent depuis la racine du dépôt (contexte `../../..` pour la
  simulation) : lancer les commandes `docker compose` **depuis la racine du dépôt**.

## Ordre de lancement

L'ordre n'est pas strict (discovery DDS pair-à-pair), mais l'ordre recommandé est :
**simulation → reconstruction → téléop**, car la simulation est la source des
données capteurs et la téléop doit être lancée avant d'ouvrir le navigateur.

```bash
cd /home/camille/Documents/rpl_deploy   # racine du dépôt
```

### 0. (première fois) Construire les images

```bash
# Image de simulation (~ quelques minutes : torch CPU + mujoco + ROS 2 humble)
docker compose -f deploy/deploy_mujoco/docker/compose.yaml build

# Images reconstruction + téléop (même Dockerfile pour les deux services)
docker compose -f reconstruction/docker/compose.yaml build
```

Le **code n'est pas copié dans les images** : le dépôt est monté en volume
(`/workspace/rpl_deploy` pour la sim, `reconstruction/ros2_ws`, `config`, `tools`,
`exports` pour l'autre). Toute modification de `run_sim.py`, des configs ou des
scènes est prise en compte au **redémarrage** du conteneur, sans rebuild. Un
`build` n'est nécessaire que si `Dockerfile` ou `requirements-docker.txt` changent.

### 1. Lancer la simulation

```bash
docker compose -f deploy/deploy_mujoco/docker/compose.yaml up
```

- Le conteneur affiche la sortie de `run_sim.py configs/rpl_lane_43dof.yaml --only
  locomotion` sous Xvfb (affichage virtuel : rien ne s'ouvre à l'écran, le robot
  spawn et reste en stance).
- `Ctrl+C` pour arrêter. En arrière-plan : ajouter `-d`.

### 2. Lancer la reconstruction (optionnel)

```bash
docker compose -f reconstruction/docker/compose.yaml up reconstruction
```

- Le workspace ROS 2 `reconstruction/ros2_ws` est compilé automatiquement au
  premier démarrage si `install/` est absent (voir `reconstruction/docker/entrypoint.sh`).
- Nécessite `DISPLAY` (rviz / visualisation) : lancer depuis une session graphique.

### 3. Lancer le serveur de téléopération

```bash
docker compose -f reconstruction/docker/compose.yaml up teleop
```

- Les deux services du compose reconstruction peuvent aussi être lancés ensemble :
  `docker compose -f reconstruction/docker/compose.yaml up` (reconstruction + teleop).

### 4. Ouvrir l'interface web

Naviguer vers **http://127.0.0.1:8080** puis appuyer sur un bouton de la manette
pour qu'elle soit détectée (ou utiliser le clavier : W/S/A/D/Q/E, RB = homme mort,
Échap = arrêt d'urgence).

Le robot de la simulation obéit alors aux consignes web via `/g1/cmd_vel`.

## Piloter depuis la ligne de commande (agent / scripts)

```bash
cd reconstruction/tools/teleop
python3 g1ctl.py status                       # état complet (JSON)
python3 g1ctl.py move --vx 0.2 --duration 1.5 # avance 0,2 m/s pendant 1,5 s
python3 g1ctl.py stop                         # arrête le mouvement de l'agent
python3 g1ctl.py estop                        # arrêt d'urgence (levée dans l'UI seulement)
```

Garde-fous côté serveur : plafonds de vitesse, priorité opérateur, jeton obligatoire,
watchdog 0,5 s. Voir `reconstruction/tools/teleop/README.md` et `AGENT_GUIDE.md`.
**Ce n'est pas un arrêt d'urgence matériel** : garder la télécommande Unitree à portée
sur le robot réel.

## Commandes de gestion courantes

```bash
# Journaux
docker compose -f deploy/deploy_mujoco/docker/compose.yaml logs -f g1_simulation
docker compose -f reconstruction/docker/compose.yaml logs -f teleop

# Arrêter / nettoyer
docker compose -f deploy/deploy_mujoco/docker/compose.yaml down
docker compose -f reconstruction/docker/compose.yaml down

# Shell de debug dans la simulation
docker compose -f deploy/deploy_mujoco/docker/compose.yaml run --rm g1_simulation bash

# Vérifier les topics ROS 2 (depuis n'importe quel conteneur lancé)
docker exec -it g1_simulation bash -lc "source /opt/ros/humble/setup.bash && ros2 topic list"
docker exec -it g1_reconstruction bash -lc "ros2 topic hz /g1/mid360/points"
```

## Variables d'environnement utiles

| Variable | Conteneur | Défaut | Effet |
|---|---|---|---|
| `ROS_DOMAIN_ID` | tous | `0` | Doit être **identique** dans tous les conteneurs (et sur le robot réel) |
| `FASTRTPS_DEFAULT_PROFILES_FILE` | tous | profil UDP monté | Force un transport DDS UDPv4 (sans lui, les données SHM sont perdues entre conteneurs) |
| `SIM_ROS2_SENSORS` | g1_simulation | `1` | Active le bridge capteurs `ros2_sensors.py` (LiDAR + TF) |
| `TELEOP_ROS` | g1_simulation | `1` | Le robot suit `/g1/cmd_vel` tant que l'interface publie (watchdog 0,5 s) |
| `PAD_ALLOW_NO_PAD` | g1_simulation | `1` | Stance sans manette dans le conteneur |
| `TELEOP_HOST` / `TELEOP_PORT` | g1_teleop | `127.0.0.1` / `8080` | Adresse d'écoute du serveur web |
| `TELEOP_HUMAN_MAX` | g1_teleop | `0.6,0.4,1.0` | Plafonds humain (vx, vy, wz) |
| `TELEOP_AGENT_MAX` | g1_teleop | `0.3,0.2,0.5` | Plafonds agent (`g1ctl`) |

## Viewer MuJoCo interactif sur le host (optionnel)

Par défaut la simulation tourne sous Xvfb (headless). Pour voir la fenêtre MuJoCo
réelle sur le host, éditer `deploy/deploy_mujoco/docker/compose.yaml` :
retirer `xvfb-run -a` de `command:`, décommenter les variables `DISPLAY` /
`QT_X11_NO_MITSHM` et le volume `/tmp/.X11-unix`.

## Robot réel

Même contrat ROS 2 : lancer `deploy/deploy_real/deploy_real.py` avec `TELEOP_ROS=1`
dans un shell où ROS 2 Humble est sourcé, même `ROS_DOMAIN_ID` (0) et même profil
Fast DDS UDP. Sans rclpy, `deploy_real.py` ignore la téléop et garde la
télécommande.

## Dépannage

- **L'interface web ne commande pas le robot** : vérifier que la simulation est
  lancée avec `TELEOP_ROS=1` (défaut du compose) et que `/g1/cmd_vel` existe :
  `ros2 topic list` (commande ci-dessus). Le watchdog coupe la commande 0,5 s après
  l'arrêt du serveur web.
- **Topics visibles mais données vides** : profil Fast DDS UDP absent ou
  `ROS_DOMAIN_ID` différent entre deux conteneurs.
- **Reconstruction : erreur d'affichage** : `DISPLAY` non défini sur le host.
- Axe/manette : l'interface web détecte la manette au premier appui de bouton.
