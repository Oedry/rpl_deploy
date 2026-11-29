# 01 — Installation & Architecture du Projet (Unitree G1 43 DDL — Métro Rico)

Ce guide permet d'installer l'intégralité de l'environnement de téléopération du robot humanoïde **Unitree G1 (43 degrés de liberté avec mains 3 doigts Dex3-1)** dans **MuJoCo**, piloté par **manette Xbox** (locomotion RL) et **capteur Ultraleap Leap Motion** (manipulation des mains via ROS 2).

---

## 1. Prérequis système

* **OS :** Ubuntu 22.04 LTS (x86_64)
* **ROS 2 :** ROS 2 Humble Hawksbill installé dans `/opt/ros/humble`
* **Python :** Python 3.10 (version native Ubuntu 22.04)
* **SDK Ultraleap :** Ultraleap Hand Tracking Software (Gemini v5.x) installé (`leapd` / `ultraleap-hand-tracking-service` + bibliothèque `libLeapC.so.6`)
* **Matériel :**
  * Capteur Ultraleap (Leap Motion Controller / Stereo IR 170) branché en USB
  * Manette Xbox (filaire ou Bluetooth)

---

## 2. Extraction de l'archive & Structure du dossier

Décompresser l'archive dans le répertoire personnel (`~/`) afin d'obtenir l'arborescence suivante :

```text
~/rpl_deploy/
├── 01_INSTALLATION_ARCHITECTURE.md
├── 02_COMMANDES_EXECUTION.md
├── 03_CONTEXTE_PROJET.md
└── unitree_rl_gym/
    ├── legged_gym/
    └── deploy/
        └── deploy_mujoco/
            ├── venv/                     # À créer à l'étape 3
            ├── configs/                  # Configurations YAML (rpl_lane_43dof.yaml, etc.)
            ├── policies/                 # Modèles ONNX / TorchScript (rpl_holosoma_model_19999.onnx)
            ├── resources/                # Maillages 3D et URDF/XML du G1
            ├── scene/                    # Scènes MuJoCo (rico_scene_g1_43dof_static.xml, etc.)
            └── Merge_global/             # Code actif modulaire
                ├── run_sim.py
                ├── arbiter.py
                ├── rpl_lane.py
                ├── leap_ros_publisher.py
                ├── controllers/
                │   ├── __init__.py
                │   ├── locomotion.py
                │   └── hands_leap.py
                └── utils/
                    ├── __init__.py
                    └── math_tools.py
```

---

## 3. Installation des dépendances Python (`venv`)

L'environnement virtuel doit être créé **directement dans `~/rpl_deploy/unitree_rl_gym/deploy/deploy_mujoco/venv`** :

```bash
# 1. Dépendances système pour OpenGL, SDL (manette) et compilation CFFI
sudo apt update
sudo apt install -y python3.10-venv python3.10-dev build-essential cmake libgl1-mesa-glx libsdl2-dev

# 2. Création et activation du venv
cd ~/rpl_deploy/unitree_rl_gym/deploy/deploy_mujoco
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip wheel setuptools

# 3. Installation des paquets simulation, IA et manette
pip install mujoco numpy scipy pyyaml pygame opencv-python pillow onnxruntime torch

# 4. Paquets requis par rclpy (ROS 2 Humble) à l'intérieur du venv
pip install empy==3.3.4 catkin_pkg lark
```

---

## 4. Installation du binding Python Ultraleap (`leapc-python-bindings`)

Si le module `leap` n'est pas encore installé dans le `venv` :

```bash
# 1. Vérifier que la bibliothèque C Ultraleap est enregistrée dans le système
echo "/usr/lib/ultraleap-hand-tracking-service" | sudo tee /etc/ld.so.conf.d/ultraleap.conf
sudo ldconfig
ldconfig -p | grep LeapC   # Doit afficher libLeapC.so.6

# 2. Cloner et compiler le binding Python dans le venv actif
cd ~
git clone [https://github.com/ultraleap/leapc-python-bindings.git](https://github.com/ultraleap/leapc-python-bindings.git)
cd ~/leapc-python-bindings

# Correctif GCC récent (si erreur 'bool' déjà défini dans LeapC.h)
sed -i 's/typedef bool/\/\/ typedef bool/g' leapc-cffi/src/leapc_cffi/LeapC.h 2>/dev/null || true

source ~/rpl_deploy/unitree_rl_gym/deploy/deploy_mujoco/venv/bin/activate
pip install ./leapc-cffi
pip install ./leapc-python-api
```

---

## 5. Droits manette Xbox sous Linux

Pour que `pygame` puisse lire les axes et boutons de la manette sans `sudo` :

```bash
sudo usermod -aG input $USER
```

*(Déconnecter puis reconnecter la session Ubuntu — ou redémarrer le PC — pour appliquer le groupe `input`.)*

---

## 6. Architecture logicielle globale

Le projet repose sur une **architecture hybride mono-noyau physique + périphériques ROS 2** afin de garantir une simulation déterministe sans latence ni désynchronisation temps-réel :

```text
[Terminal 1 : Nœud Matériel ROS 2]
  Capteur USB Ultraleap ──► leap_ros_publisher.py (100 Hz)
                                │
                                ├─► /leap_motion/{left,right}/wrist_pose (PoseStamped)
                                └─► /leap_motion/{left,right}/fingers    (PoseArray)
                                        │
                                        ▼ (Thread ROS 2 en arrière-plan)
[Terminal 2 : Noyau Simulation MuJoCo — Merge_global/run_sim.py]
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ Boucle de contrôle (50 Hz)                                              │
  │  ├── LocomotionController (controllers/locomotion.py)                   │
  │  │     Manette Xbox + Frein station + Gardien escaliers + Policy ONNX   │
  │  │     ──► Consignes 29 DDL corps & poignets                            │
  │  ├── HandsLeapController (controllers/hands_leap.py)                    │
  │  │     Calibration 3s + Lissage temps-réel + Cinématique mains Dex3-1   │
  │  │     ──► Consignes 6 DDL poignets + 14 DDL doigts                     │
  │  └── JointArbiter (arbiter.py)                                          │
  │        Fusionne corps (29 DDL), verrou bras (8 DDL) et mains (20 DDL)   │
  └─────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ Boucle physique MuJoCo (500 Hz — dt = 2 ms)                             │
  │   Calcul des couples PD (29 actionneurs corps + 14 actionneurs doigts)  │
  │   ──► mujoco.mj_step(m, d) (physique 100 % pure, aucun verrou qpos)     │
  └─────────────────────────────────────────────────────────────────────────┘
```

### Rôle de chaque module dans `Merge_global/`

* **`run_sim.py`** : Point d'entrée unique. Charge la configuration YAML, la scène XML (`rico_scene_g1_43dof_static.xml` par défaut), remappe les 29 joints du contrat RL par nom et cadence les boucles 500 Hz (physique) et 50 Hz (contrôle).
* **`arbiter.py`** : Arbitre central qui résout les conflits articulaires : la locomotion pilote les 29 DDL du corps, les épaules/coudes sont maintenus en posture fixe de manipulation (`ARM_MANIP_POSE`, désactivable via `B`), et le Leap Motion prend la priorité sur les poignets et les 14 articulations des doigts dès qu'une main est détectée.
* **`controllers/locomotion.py`** : Gère la manette Xbox, l'inférence de la policy RPL (`rpl_lane.py`), le frein d'ancrage monde et la détection d'obstacles/escaliers par caméra de profondeur.
* **`controllers/hands_leap.py`** : Écoute ROS 2 dans un thread daemon, gère la calibration différée (`O`/`F`/`N`) et applique un filtrage basé sur l'horloge réelle (`time.monotonic()`).
* **`utils/math_tools.py`** : Fonctions mathématiques pures (régulateur PD, zones mortes, rampes de vitesse, conversions de quaternions Leap Motion vers repère G1).