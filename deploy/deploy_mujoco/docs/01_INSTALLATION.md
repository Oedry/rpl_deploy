# 01 — Installation et configuration de l'environnement

Ce document couvre uniquement la préparation de la machine, des dossiers, de l'environnement Python et des dépendances matérielles/logicielles (ROS 2, Ultraleap, MediaPipe, manette). Pour le lancement et l'utilisation, voir `02_COMMANDES.md`.

## 1. Prérequis système et matériel
- **Système d'exploitation :** Linux (testé sur Ubuntu 22.04), **Python 3.10**, ~6 Go d'espace disque libre.
- **Matériel requis pour le mode complet :**
  - Une **manette Xbox** en USB.
  - Une **webcam** USB ou intégrée (suivi des bras).
  - Un capteur **Ultraleap / Leap Motion** en USB (suivi des poignets et des doigts).

## 2. Arborescence du dépôt `unitree`
Le projet réside dans `~/unitree/unitree_rl_gym` et le dossier de travail principal est `deploy/deploy_mujoco` :

```text
~/unitree/unitree_rl_gym/
├── legged_gym/__init__.py              # Fournit LEGGED_GYM_ROOT_DIR
└── deploy/deploy_mujoco/               # Dossier de travail principal
    ├── run_sim.py
    ├── arbiter.py
    ├── rpl_lane.py
    ├── arm_ros_publisher.py
    ├── leap_ros_publisher.py
    ├── controllers/
    ├── configs/
    ├── policies/
    ├── scene/
    └── docs/
```

## 3. Environnement virtuel Python (`venv`) et paquets
Créer et activer un environnement virtuel dédié dans `~/unitree/unitree_rl_gym/deploy/deploy_mujoco` :

```zsh
sudo apt update
sudo apt install -y python3-venv python3-pip

cd ~/unitree/unitree_rl_gym/deploy/deploy_mujoco
python3 -m venv venv
source venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
pip install mediapipe
```

Vérifier que toutes les bibliothèques Python s'importent correctement :

```zsh
python -c "import mujoco, onnxruntime, pygame, cv2, yaml, torch, mediapipe; print('Dépendances Python OK — MuJoCo', mujoco.__version__)"
```

## 4. Permissions de la manette Xbox
L'utilisateur Linux doit appartenir au groupe `input` pour que `pygame`/SDL puisse lire `/dev/input/js*` :

```zsh
ls /dev/input/js*                  # Attendu : /dev/input/js0 (ou similaire)
sudo usermod -aG input $USER
```
*(Fermer puis rouvrir la session Linux — ou exécuter `newgrp input` — pour appliquer l'ajout au groupe.)*

Vérification de la détection SDL :

```zsh
python -c "import pygame; pygame.init(); pygame.joystick.init(); print('Manettes détectées :', pygame.joystick.get_count())"
```

## 5. Installation de ROS 2 Humble
Les nœuds de téléopération (`arm_ros_publisher.py`, `leap_ros_publisher.py`, `manip_bras.py`, `hands_leap.py`) requièrent **ROS 2 Humble** (`rclpy`, `std_msgs`, `geometry_msgs`) installé dans `/opt/ros/humble` :

```zsh
sudo apt install -y ros-humble-desktop python3-rclpy python3-std-msgs python3-geometry-msgs
```

Dans chaque terminal utilisant ROS 2, charger l'environnement :
```zsh
source /opt/ros/humble/setup.zsh    # ou setup.bash sous Bash
```

## 6. SDK Ultraleap et bindings Python (`leapc-python-bindings`)
1. **Service système Ultraleap (Gemini v5.x) :**
   - Installer le paquet Ultraleap Gemini (`ultraleap-hand-tracking-service` et `libLeapC.so.6`).
   - Activer le démon :
     ```zsh
     sudo systemctl enable --now ultraleap-hand-tracking-service
     ```
2. **Bindings Python dans le `venv` :**
   - Cloner le dépôt officiel `leapc-python-bindings` dans `~/leapc-python-bindings` et l'installer dans l'environnement virtuel :
     ```zsh
     source ~/unitree/unitree_rl_gym/deploy/deploy_mujoco/venv/bin/activate
     cd ~/leapc-python-bindings
     pip install .
     ```
   - *(Si la compilation échoue sur un compilateur GCC récent à cause d'une redéfinition de `bool` dans `LeapC.h`, appliquer le correctif C standard `<stdbool.h>` avant `pip install .`)*

## 7. Modèle MediaPipe Tasks et mensurations opérateur
- **Modèle de pose :** `arm_ros_publisher.py` utilise l'API `mediapipe.tasks.python.vision.PoseLandmarker` et charge `pose_landmarker_lite.task` depuis `deploy_mujoco/` (téléchargé automatiquement au premier démarrage si absent, ou configurable via `POSE_MODEL_PATH`).
- **Mensurations physiques :** la reconstruction géométrique des bras s'appuie sur les longueurs réelles de l'opérateur (en centimètres, d'axe articulaire à axe articulaire), définies en tête de `arm_ros_publisher.py` :
  ```python
  LARGEUR_EPAULES_CM = 41.0       # Centre épaule gauche <-> centre épaule droite
  LONGUEUR_BRAS_CM = 28.0         # Centre épaule <-> centre coude
  LONGUEUR_AVANT_BRAS_CM = 25.0   # Centre coude <-> pli du poignet
  ```