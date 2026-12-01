# État des lieux RPL M4

## Portée et verdict

Ce document décrit le code présent dans la worktree `dev/3d_reconstruction` et les vérifications disponibles dans l’historique de travail. Il ne certifie pas un démarrage complet du simulateur ROS 2. Les documents historiques et les contrôles statiques ne sont pas des preuves d’exécution runtime.

Le système est organisé autour de trois plans distincts :

1. **Simulation et locomotion** : `run_sim.py` possède MuJoCo et la policy RPL. M3 publie des copies de l’état; M4 reçoit des consignes, sans écrire directement les articulations.
2. **Mission et scan** : `m5_mission_node.py` orchestre la FSM, tandis que `scan_manager.py` planifie les vues, commande le déplacement, valide la stabilité et enregistre le bag.
3. **Console et perception** : `operator_ui.py` sert l’interface HTTP, le flux caméra, les commandes clavier et une grille capteurs RGB-D. La reconstruction TSDF s’exécute après l’acquisition, sur le bag.

**État connu :** le code relie ces composants et le correctif de raycast M3 supprime le principal défaut de profondeur diagnostiqué. Une validation ROS/MuJoCo end-to-end après ce correctif n’est pas consignée ici. Ne pas annoncer la BEV ou la mission comme réparée en runtime sans constater `points_camera > 0`, `cells_known > 0` et une reconstruction valide sur la session visée.

## Démarrage intégré

[`../../scripts/start_g1_scanner.sh`](../../scripts/start_g1_scanner.sh) crée le conteneur `g1_scanner` depuis `g1_scan:m2`, monte cette worktree sur `/rpl`, démarre ROS 2 Humble et compile `g1_interfaces`. Il lance ensuite :

1. `deploy/deploy_mujoco/run_sim.py configs/rpl_lane_43dof.yaml --only all`, avec `PAD_SCENE` et `G1_SCENE_XML` explicitement réglés sur `rico_scene_g1_43dof_static.xml`;
2. `g1_recon.scan_manager` (serveur `/scan_object_exec`);
3. `integration/ros2/m5_mission_node.py` (façade `/scan_object`);
4. `g1_recon.operator_ui` (HTTP, par défaut `127.0.0.1:8090`).

Les contrôles `wait_for` sondent les journaux, la découverte ROS et, depuis l’hôte, `/status`, la réception caméra et une image MJPEG. Ce sont des contrôles de démarrage du script, pas la preuve qu’un scan complet ou une reconstruction TSDF a réussi.

Le script utilise `--network host`, `ROS_DOMAIN_ID=77`, `ROS_LOCALHOST_ONLY=1` et Cyclone DDS. L’UI est liée à la boucle locale; aucun `-p` Docker n’est requis en mode réseau host. `HEADLESS=1` utilise Xvfb et EGL.

### Écart de configuration à garder visible

Le lancement intégré choisit la variante 43 DoF par son argument `configs/rpl_lane_43dof.yaml` et par `PAD_SCENE`. En revanche, [`../config/integrated_session.yaml`](../config/integrated_session.yaml) décrit encore une scène et une variante génériques `29dof`. M3 lit ce fichier pour ses paramètres de caméra et M4 pour ses limites. Il ne remplace pas la sélection explicite faite par le script, mais cette divergence documentaire/configuration doit être réconciliée avant de généraliser le lancement.

Le script vérifie la compatibilité `packaging` au démarrage et peut installer `packaging==24.2` dans le conteneur si la signature de `canonicalize_version` est incompatible. Cette installation conditionnelle ne constitue pas un épinglage reproductible dans l’image.

## Interfaces et flux essentiels

| Fonction | Producteur → consommateur | Contrat principal |
|---|---|---|
| État/caméras/TF | M3 → ROS 2 | `/clock`, `/joint_states`, `/tf`, `/imu/data`, RGB-D et `CameraInfo` |
| Commande autonome | scan manager → M4 → contrôleur RPL | `/cmd_vel`, mode `/g1_pipeline/mission_mode`, statut `/g1_pipeline/cmd_status` |
| Conduite UI | page console → UI → M4 | `POST /drive` → `/cmd_vel_manual`; le pad reste prioritaire |
| Mission de scan | UI → action façade M5 → action scan manager | `/scan_object` → `/scan_object_exec`; résultat avec chemin de bag |
| Carte opérateur | M3 → UI | paires RGB-D + `CameraInfo` + TF caméra; statut BEV dans `/environment/map` |
| Reconstruction | bag MCAP → `g1_recon.reconstruct` | images couleur/profondeur, `CameraInfo`, TF et événements de vue → TSDF/mesh |

L’action `g1_interfaces/ScanObject` transporte une pose cible, un rayon et le nombre de vues; son résultat contient succès, chemin du bag et message. Les commandes de mission passent sur `/g1_pipeline/mission_cmd` (`start`, `pause`, `cancel`, `safe_stop`, `resume`).

## Incident depth / BEV

La profondeur de la carte opérationnelle est le topic **aligné couleur** `/camera/depth/image_rect_raw`, encodé `32FC1` en mètres et dans `camera_color_optical_frame`. La reprojection applique le filtre axial-Z configurable (par défaut `0.15–8.0 m`) avant de transformer les points en `map`.

Le diagnostic runtime transmis par l’utilisateur rapportait 921 600 pixels, dont 916 043 finis et positifs, mais aucun dans la plage valide. Le probe MuJoCo antérieur a ensuite montré que le raycast de `head_camera` touchait les géométries robot : 3 600/3 600 rayons s’arrêtaient à environ 1,42–2,11 cm, avant la scène. Dans M3, le masque propre à `head_camera` exclut désormais le groupe robot 0 et inclut les groupes de scène 2 et 3. Un probe de modèle après correction a rapporté 3 394/3 600 profondeurs de scène et 3 448 pixels après alignement.

Ces nombres proviennent d’un probe de modèle, pas d’une session ROS complète. Tant qu’un runtime post-correctif ne montre pas des points de scène puis des cellules connues, le résultat de cartographie reste à confirmer.

## État de validation

- **Historique ciblé** : 32 tests perception réussis; probe MuJoCo du masque de raycast réussi selon les résultats consignés dans le checkpoint de travail.
- **Non démontré ici** : lancement complet post-correctif, mouvement réel via UI, capture de toutes les vues, production d’une carte BEV non vide et création/contrôle d’un mesh final sur ce même run.
- **Commandes de diagnostic** : voir [`TESTS_INCIDENTS_ROADMAP.md`](TESTS_INCIDENTS_ROADMAP.md) et [`HANDOFF_CLAUDE.md`](HANDOFF_CLAUDE.md).

