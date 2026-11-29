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
```bash
cd ~/rpl_deploy/unitree_rl_gym/deploy/deploy_mujoco
PYTHONPATH=../.. PAD_CONFIG=configs/rpl_lane_43dof.yaml OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 \
  ~/rpl_deploy/venv/bin/python deploy_mujoco_pad.py
```
Signes que ça marche au démarrage :
```
[SCRIPT] Config utilisée : configs/rpl_lane_43dof.yaml
[SCRIPT] format d'obs : rpl
[PAD] Xbox Series X Controller — 6 axes, 12 boutons
[SCRIPT] modèle 43 dof > 29 : remapping par nom des 29 joints du contrat RPL
[CAM] Calibration OK : cam_calib.png (..., caméra head_camera)
[GARDIEN] d_flat = {...} — mode NORMAL
[RPL] t=... z≈0.74 stand=1 ...
```
Voir `02_COMMANDES.md` pour toutes les variantes, `03_CONTEXTE_ARCHITECTURE.md` pour le pourquoi.
