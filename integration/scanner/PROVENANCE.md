# PROVENANCE — scanner vendoré

Contenu de `integration/scanner/` copié depuis le dépôt historique G1 Scanner :

- Source : `/home/camille/Documents/g1_scan`, branche `v4`, commit `cca0e47`
  (V5.3 — état validé par la suite de tests g1_recon 344/345, échec restant
  environnemental rclpy).
- Date de copie : mission M5 (intégration end-to-end dans rpl_deploy).
- `ros_ws/src/` : packages ROS 2 (`g1_interfaces`, `g1_recon`,
  `g1_state_broadcaster`) — reconstruits par `scripts/start_g1_scanner.sh`
  via colcon (sorties `build/ install/ log/` non versionnées).
- `config/` : configurations du scanner (`recon.yaml` — SEUILS INTACTS,
  `scan.yaml`, `operator_ui.yaml`, `rosbag_topics.txt`, scènes).

Modifications d'intégration apportées à la copie (conservées minimales) :

1. `g1_paths.py` (nouveau) : racine via `G1_SCANNER_ROOT` (défaut `/workspace`,
   compatibilité conteneur historique) — remplacement mécanique des 46 chemins
   absolus `/workspace` dans 15 fichiers.
2. `zone_runner.py` : géométrie caméra de planification configurable par env
   (`G1_CAM_HEIGHT_M`, `G1_CAM_PITCH_RAD`, `G1_CAM_VFOV_DEG`) — défauts = rig
   D435i RPL (PROVISOIRE), fallback documenté = ancien simulateur.
3. Les autres adaptations (contrat TF, depth alignée) sont réalisées CÔTÉ
   rpl_deploy (pont M3), sans modifier les algorithmes du scanner.

Le dépôt g1_scan reste intact (référence historique) et sans remote Git ;
la source de vérité du système intégré est désormais cette copie.
