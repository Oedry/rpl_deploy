# 01 — Installation depuis zéro (package `deploy_mujoco_rpl.zip`)

## Prérequis
- Linux (testé sur Ubuntu), Python **3.10**, ~6 Go de disque libre, une manette Xbox en USB.
- Le package fait ~58 Mo ; une fois dézippé ~118 Mo.

## 1. Dézipper
```bash
unzip deploy_mujoco_rpl.zip -d ~/rpl_deploy
cd ~/rpl_deploy
ls        # attendu : LISEZMOI.md  requirements.txt  docs/  unitree_rl_gym/
```

## 2. Environnement Python
```bash
sudo apt install python3-venv python3-pip     # si "ensurepip is not available"
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu   # roue CPU (plus légère)
```
Vérification :
```bash
python -c "import mujoco, onnxruntime, pygame, cv2, yaml, torch; print('deps OK', mujoco.__version__)"
# attendu : deps OK 3.17.0
```

## 3. Manette (obligatoire)
Le script quitte si aucune manette n'est détectée.
```bash
ls /dev/input/js*                              # ex. /dev/input/js0
sudo usermod -aG input $USER                   # droits de lecture sur /dev/input/*
# puis logout/login (ou "newgrp input" dans le terminal courant)
python -c "import pygame; pygame.init(); pygame.joystick.init(); print(pygame.joystick.get_count())"
# attendu : 1 (ou plus)
```

## 4. Premier lancement (test, scène terrain, robot 43 dof)
Activez d'abord l'environnement Python (`source venv/bin/activate` après le §2,
ou `source ~/unitree_env/bin/activate` si vous utilisez l'env conda) — sinon
`python` n'existe pas dans un shell nu :
```bash
cd ~/unitree/unitree_rl_gym/deploy/deploy_mujoco
PYTHONPATH=../.. OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 \
  python run_sim.py configs/rpl_lane_43dof.yaml --only locomotion
# (lancé depuis deploy_mujoco ; PYTHONPATH=../.. résout legged_gym à la racine du dépôt)
```
`run_sim.py` est le point d'entrée de la simulation : `--only locomotion` (manette seule, défaut).
`--only hands` et `--only all` sont retirés : le seul contrôleur Leap est celui du G1-D, dans
`deploy/g1d_mains` (voir son README).
Signes que ça marche au démarrage :
```
[SCRIPT] Mode   : locomotion
[SCRIPT] Config : .../configs/rpl_lane_43dof.yaml
[SCRIPT] Scène  : .../scene/rpl_terrain_43dof.xml
[SCRIPT] Modèle 43 DDL > 29 : remapping par nom des 29 joints corps.
[PAD] Xbox Series X Controller — 6 axes, 12 boutons
```
Voir `02_COMMANDES.md` pour toutes les variantes, `03_CONTEXTE_ARCHITECTURE.md` pour le pourquoi.

## 5. Leap Motion + ROS 2 (test poignets + pinces du G1-D)
Le seul contrôleur Leap est `deploy/g1d_mains` (voir son README). Prérequis du PC capteur
(`leap_ros_publisher.py`) :
- **ROS 2 Humble** installé dans `/opt/ros/humble` (`source /opt/ros/humble/setup.bash` avant de lancer).
- **SDK Ultraleap** (Gemini v5.x) : service `leapd` démarré (`sudo systemctl start <service-leap>`, vérifier avec `leapctl devices`), bibliothèque `libLeapC.so.6` présente.
- **Binding Python** `leapc-python-bindings` compilé dans le venv (cloner le dépôt officiel Ultraleap, `pip install .` dans le venv ; correctif GCC récent pour `bool` déjà défini dans `LeapC.h` si besoin).
- Terminal 1 : `python leap_ros_publisher.py` (publie `/leap_motion/{left,right}/{fingers,wrist_pose}`).
- Terminal 2 : `cd deploy && python -m g1d_mains --mode sim` (ROS_DOMAIN_ID=42 des deux côtés).
`run_sim.py` ne fait plus que la locomotion : aucune dépendance ROS.
