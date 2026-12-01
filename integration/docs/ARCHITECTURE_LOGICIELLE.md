# Architecture logicielle

## Vue d’ensemble

```text
run_sim.py (propriétaire MuJoCo + policy)
  ├─ RPL lane / contrôleur natif ────────────────┐
  ├─ M3 : snapshot → ROS /clock, /tf, RGB-D      │
  ├─ M4 : mailbox ROS → LocomotionController.step│
  └─ Leap subscriber → doigts/poignets            │
                                                   │
scan_manager ── /cmd_vel ── M4 ───────────────────┘
  └─ bag MCAP + événements de vues
       └─ M5 FSM → reconstruction Open3D TSDF → mesh

Navigateur hôte ⇄ operator_ui HTTP
  ├─ MJPEG / statut / sélection / commandes
  └─ callbacks ROS → grille RGB-D BEV et carte d’occupation
```

Le simulateur est l’autorité sur l’état physique. Les nœuds de scan et d’UI ne manipulent pas directement `MjData`. Les ponts M3/M4 sont activés explicitement par `PAD_ROS2_BRIDGE=1` et `PAD_CMD_BRIDGE=1` dans le script de démarrage.

## Responsabilités et modules

### Simulation, policy et commande

- [`../../deploy/deploy_mujoco/run_sim.py`](../../deploy/deploy_mujoco/run_sim.py) charge la configuration, sélectionne la scène et pilote la boucle physique. L’exécution intégrée fournit `configs/rpl_lane_43dof.yaml`, puis force la scène RICO avec `PAD_SCENE`.
- [`../../deploy/deploy_mujoco/rpl_lane.py`](../../deploy/deploy_mujoco/rpl_lane.py) adapte l’inférence ONNX RPL : 29 articulations du corps, commandes `vx/wz` et `vy=0`. Pour le modèle plus large, les articulations sont remappées par nom.
- [`../../deploy/deploy_mujoco/controllers/locomotion.py`](../../deploy/deploy_mujoco/controllers/locomotion.py) reste l’unique exécuteur du mouvement. `M4CmdBridge` ne transmet que des consignes via mailbox et watchdog.
- Les 14 articulations des mains Dex3-1 sont indexées séparément dans `run_sim.py`. [`hands_leap.py`](../../deploy/deploy_mujoco/controllers/hands_leap.py) reçoit les curls et poses de poignets Leap et fournit leurs consignes à la boucle du simulateur.
- [`../ros2/m3_bridge.py`](../ros2/m3_bridge.py) publie des snapshots copiés de MuJoCo; son thread de capture produit la caméra sans partager `MjData` live.
- [`../ros2/m4_cmd_bridge.py`](../ros2/m4_cmd_bridge.py) reçoit `/cmd_vel` et `/cmd_vel_manual`, applique mode, limites et watchdog, puis publie `/g1_pipeline/cmd_status`.

### Acquisition, mission et reconstruction

- [`../scanner/ros_ws/src/g1_recon/g1_recon/scan_manager.py`](../scanner/ros_ws/src/g1_recon/g1_recon/scan_manager.py) sert l’action paramétrée par `G1_SCAN_ACTION`, planifie des points de vue, attend une pose stable et l’autorisation `LocoGate`, enregistre le bag et publie les événements.
- [`../ros2/m5_mission_node.py`](../ros2/m5_mission_node.py) prévalide capteurs/M4, possède la FSM, expose la façade `/scan_object`, relaie l’action vers `/scan_object_exec` et lance la reconstruction.
- [`../ros2/m5_mission_fsm.py`](../ros2/m5_mission_fsm.py) définit les états/transitions sans dépendance ROS.
- [`../scanner/ros_ws/src/g1_recon/g1_recon/reconstruct.py`](../scanner/ros_ws/src/g1_recon/g1_recon/reconstruct.py) associe les messages du bag par timestamps, transforme les vues en repère map, intègre Open3D TSDF et exporte/valide le mesh.
- [`../scanner/ros_ws/src/g1_recon/g1_recon/zone_reconstruct.py`](../scanner/ros_ws/src/g1_recon/g1_recon/zone_reconstruct.py) traite les scans de zone en volumes TSDF contexte et détail.

### Console et cartographie opérateur

- [`../scanner/ros_ws/src/g1_recon/g1_recon/operator_ui.py`](../scanner/ros_ws/src/g1_recon/g1_recon/operator_ui.py) est à la fois nœud ROS et serveur HTTP multithread. Il synchronise les images et TF, sert les endpoints, publie zones/POI et transmet les commandes.
- [`../scanner/ros_ws/src/g1_recon/g1_recon/console_page.py`](../scanner/ros_ws/src/g1_recon/g1_recon/console_page.py) contient l’interface navigateur, le rendu des couches de carte, le flux MJPEG et les touches de conduite.
- [`../scanner/ros_ws/src/g1_recon/g1_recon/perception.py`](../scanner/ros_ws/src/g1_recon/g1_recon/perception.py) décode `32FC1`, reprojette le depth en points map et met à jour une grille 2D bornée.
- [`../scanner/ros_ws/src/g1_recon/g1_recon/environment_map.py`](../scanner/ros_ws/src/g1_recon/g1_recon/environment_map.py) fournit les géométries de référence et réutilise le planificateur existant pour valider une zone. Cette géométrie n’est pas la carte capteur opérationnelle.

## Sources de vérité distinctes

1. **Simulation** : état MuJoCo réel, source de M3 et de l’odométrie TF.
2. **Carte BEV/occupation live** : échantillons RGB-D reprojetés par `PerceptionEngine`; inconnues conservées comme inconnues.
3. **Référence de scène** : ground truth/registre de scènes renvoyé par `environment_map.py`, étiqueté comme référence dans la console.
4. **Reconstruction de scan** : TSDF hors ligne produit à partir du bag et des poses TF; ce n’est pas la source actuellement consommée par la grille BEV.

Point d’architecture important : l’implémentation actuelle dérive la BEV des points RGB-D 3D transformés en `map`; elle ne projette pas le mesh TSDF final. Le TSDF reste une reconstruction séparée, déclenchée après le scan. Toute affirmation selon laquelle la grille live serait une projection du mesh TSDF serait inexacte.

## Déploiement et configuration

[`../../scripts/start_g1_scanner.sh`](../../scripts/start_g1_scanner.sh) monte la racine du dépôt en `/rpl` dans un unique conteneur `g1_scanner`, configure ROS domain 77 et expose l’UI via le réseau host, liée par défaut à `127.0.0.1:8090`. Le script utilise `g1_scan:m2`; il ne reconstruit pas l’image. Il bâtit l’overlay `g1_interfaces` et ajoute le chemin source Python `g1_recon` à `PYTHONPATH`.

Les principaux paramètres sont répartis entre :

- [`../config/integrated_session.yaml`](../config/integrated_session.yaml) : paramètres M3/M4, topics, dimensions RGB/depth et conventions de frames;
- [`../scanner/config/operator_ui.yaml`](../scanner/config/operator_ui.yaml) : port HTTP, grille BEV et tolérance TF;
- [`../scanner/config/scan.yaml`](../scanner/config/scan.yaml) : trajectoire/capture, cadence, seuils et gating locomotion;
- [`../scanner/config/recon.yaml`](../scanner/config/recon.yaml) : TSDF objet, seuils de qualité et profondeur de rendu;
- [`../config/mission_m5.yaml`](../config/mission_m5.yaml) : façade, reconstruction et état mission.

La variante effective de démarrage est 43 DoF/RICO, tandis que `integrated_session.yaml` contient encore une scène `29dof` pour sa section `scene`. Le script passe outre cette section avec des arguments explicites; les deux contrats devraient être documentés et réconciliés.

## Garanties de commande

- La commande autonome est rejetée hors mode `autonomous`; le changement de mode vide la mailbox.
- `vy` est rejeté, non converti en mouvement avant/arrière.
- Le watchdog est basé sur le temps mural monotone et mène à une stance forcée dans le contrôleur, plutôt qu’à une simple commande nulle.
- Le clavier UI publie sur `/cmd_vel_manual`; le pad natif garde la priorité lorsqu’il est actif.
- Leap Motion commande doigts et poignets, sans remplacer la policy de locomotion.

