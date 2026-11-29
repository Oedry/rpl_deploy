# 02 — Commandes d'Exécution & Contrôles

Toutes les commandes ci-dessous s'exécutent depuis le dossier `deploy_mujoco` :

```zsh
cd ~/rpl_deploy/unitree_rl_gym/deploy/deploy_mujoco
```

---

## 1. Mode complet : Déplacement Manette + Mains Leap Motion (Métro Rico)

Ce mode nécessite **2 terminaux** (allumer ou brancher la manette Xbox avant de lancer le Terminal 2).

### Terminal 1 — Démarrage du service Ultraleap & Publisher ROS 2

```zsh
SERVICE_NAME=$(systemctl list-unit-files | grep -i leap | awk '{print $1}' | head -n 1)
sudo systemctl start "$SERVICE_NAME"
leapctl devices

cd ~/rpl_deploy/unitree_rl_gym/deploy/deploy_mujoco
source venv/bin/activate
source /opt/ros/humble/setup.zsh
python Merge_global/leap_ros_publisher.py
```

* **Résultat attendu :** `leapctl devices` affiche le numéro de série du capteur et le script affiche `Flux poignet + 5 doigts actif sur /leap_motion/*` dès qu'une main passe au-dessus du capteur.

### Terminal 2 — Lancement de la simulation MuJoCo

```zsh
cd ~/rpl_deploy/unitree_rl_gym/deploy/deploy_mujoco
source venv/bin/activate
source /opt/ros/humble/setup.zsh
python Merge_global/run_sim.py
```

* **Résultat attendu :** Le robot Unitree G1 (mains 3 doigts Dex3-1) apparaît debout dans le hall de la station de métro Rico (`xy=[32.0, 0.0]`).

---

## 2. Modes d'exécution isolés (tests unitaires)

Le script `run_sim.py` accepte l'option `--only` pour tester chaque brique indépendamment :

* **Déplacement seul (manette Xbox uniquement, sans Leap Motion ni ROS 2 requis) :**
  ```zsh
  cd ~/rpl_deploy/unitree_rl_gym/deploy/deploy_mujoco
  source venv/bin/activate
  python Merge_global/run_sim.py --only locomotion
  ```

* **Manipulation des mains seule (Leap Motion uniquement, sans manette Xbox — bassin maintenu fixe) :**
  ```zsh
  cd ~/rpl_deploy/unitree_rl_gym/deploy/deploy_mujoco
  source venv/bin/activate
  source /opt/ros/humble/setup.zsh
  python Merge_global/run_sim.py --only hands
  ```
  *(Nécessite le Terminal 1 `leap_ros_publisher.py` actif.)*

---

## 3. Variantes de scènes & Variables d'environnement

Il est possible de modifier la scène ou les options d'affichage via des variables d'environnement devant `python Merge_global/run_sim.py` :

* **Lancer sur le terrain d'obstacles RPL (marches, pentes) au lieu du métro :**
  ```zsh
  PAD_SCENE=scene/rpl_terrain_43dof.xml PAD_SPAWN_XY="0,0" python Merge_global/run_sim.py
  ```

* **Activer le rendu de la caméra tête RGB-D et le gardien d'escaliers (désactivé par défaut pour maximiser les FPS) :**
  ```zsh
  PAD_HEAD_CAM=1 python Merge_global/run_sim.py
  ```

* **Débloquer les axes de la manette Xbox si ceux-ci restent figés à 0 sous SDL :**
  ```zsh
  SDL_VIDEODRIVER=x11 python Merge_global/run_sim.py
  ```

* **Terminal 3 (optionnel) — Visualiseur squelette brut Ultraleap :**
  ```zsh
  cd ~/rpl_deploy/unitree_rl_gym/deploy/deploy_mujoco
  source venv/bin/activate
  python ~/leapc-python-bindings/examples/visualiser.py
  ```

---

## 4. Commandes Manette Xbox & Raccourcis Clavier

### Manette Xbox (Locomotion)

| Commande | Action |
| :--- | :--- |
| **Stick gauche (vertical / horizontal)** | Avancer / reculer (`vx`) et déplacement latéral (`vy`) |
| **Stick droit (horizontal)** | Rotation sur place / cap (`wz`) |
| **Croix directionnelle (D-pad)** | Déplacement à vitesse constante calibrée (prioritaire sur les sticks) |
| **Bouton `A` ou Gâchette `L2`** | Arrêt doux immédiat (ramène la vitesse cible à `0`) |
| **Bouton `X`** | Active / désactive le **frein de station** (ancrage GPS anti-dérive à l'arrêt, ON par défaut) |
| **Bouton `RB`** | Outrepasse / réarme le **gardien d'escaliers** (plafonnement de vitesse devant un dénivelé) |
| **Bouton `Start`** | Quitte proprement la simulation |

### Clavier (Fenêtre 3D MuJoCo active)

| Touche | Action |
| :--- | :--- |
| **`O`** | **Calibrer MAINS OUVERTES** (compte à rebours de 3 secondes avant capture) |
| **`F`** | **Calibrer POINGS FERMÉS** (compte à rebours de 3 secondes avant capture) |
| **`N`** | **Calibrer POIGNETS NEUTRES / VERTICAUX** (compte à rebours de 3 secondes avant capture) |
| **`W`** | Active / coupe le pilotage Leap Motion des **poignets** (les 3 doigts restent actifs) |
| **`B`** | Verrouille / libère les **bras (épaules et coudes)** entre la posture fixe de manipulation et le balancement naturel de la policy RL |