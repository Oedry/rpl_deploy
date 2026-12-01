# Tests, incidents et suite du travail

## Ce que les tests couvrent

### Tests Python du scanner

Sous `integration/scanner/ros_ws/src/g1_recon/test/` :

- `test_perception.py` : décodage `32FC1`, endian/step, statistiques depth, limites, reprojection et TF, coordonnées/axes, hauteurs, occupation, inconnues, pose robot, grille ancrée et données absentes;
- `test_depth_raycast.py` : raycast/MuJoCo, réaction au mouvement robot/objet, comparaison GL/raycast et retombée au sol;
- `test_operator_ui_http.py` : serveur et endpoints HTTP avec un backend ROS synthétique, MJPEG/status, conduite manuelle, zones, stop, mesh, reset scène et gestion des signaux;
- autres tests `test_scan_*`, `test_zone_*`, `test_mesh_*`, `test_recon_*` : couverture, planification, reconstruction, qualité et export.

Exécution ciblée typique dans l’environnement ROS/scanner :

```bash
cd integration/scanner/ros_ws/src/g1_recon
pytest -q test/test_perception.py test/test_operator_ui_http.py
```

`test_operator_ui_http.py` importe `rclpy` et construit un mini backend ROS; il requiert ROS 2 et les dépendances du conteneur. Les tests purement Python de `perception.py` évitent cette dépendance ROS mais nécessitent NumPy/SciPy/Pytest.

### Tests ROS/MuJoCo

- `integration/ros2/test_m3_verify.py` : horloge, joint states, TF, IMU, RGB-D/CameraInfo, profondeur utile et reprojection sur la géométrie du modèle.
- `integration/ros2/test_m4_cmd.py` : tests unitaires mailbox et scénario simulateur pour mode, marche, virage, clamp, rejet latéral, watchdog, reprise et estop.
- `integration/ros2/test_m5_fsm.py` : transitions nominales/erreur, reprise et thread-safety de la FSM pure.
- `integration/ros2/test_p6_safety.py` : gating capture, contacts, seuils, gardien, validation de scène et branchement du scan manager.
- `integration/ros2/test_dds_discovery.py` : découverte DDS entre processus.
- `integration/ros2/test_m4_mapping.py` : mapping d’actionneurs par nom.

Les `README_TEST_*.md` à la racine décrivent des protocoles et des runs antérieurs; leurs comptes rendus ne prouvent pas que le run courant est fonctionnel.

## Résultats effectivement consignés

1. **Tests perception ciblés** : 32 passés selon le compte rendu du diagnostic précédent.
2. **Probe raycast modèle RICO** : 3 600 rayons testés; le masque historique renvoyait tous les rayons au mesh robot, le masque corrigé en renvoyait 3 394 sur la scène; 3 448 pixels alignés ont été rapportés.
3. **Syntaxe/diff** : la correction M3 précédente a passé la vérification de syntaxe en mémoire et `git diff --check`.
4. **Non exécuté après le correctif** : redémarrage complet ROS/MuJoCo, vérification post-correctif de `/environment/map` en direct, scan complet, évolution de `cells_known`, reconstruction TSDF et validation de livraison mesh.

Ne pas transformer les résultats 1–3 en verdict E2E.

## Incidents et diagnostic causal

### A. Profondeurs positives mais toutes filtrées

**Symptôme rapporté :** 921 600 pixels depth, 916 043 finis/positifs, 0 dans `[0.15, 8.0] m`, donc `points_camera=0`, `points_after_tf=0`, aucune cellule BEV. TF, CameraInfo, timestamps, frame et encoding étaient déclarés cohérents.

**Cause démontrée au niveau modèle :** le raycast depth de `head_camera` intersectait les géométries du robot. Les auto-hits à quelques centimètres étaient des retours positifs, mais physiquement impropres à la carte; le filtre de 15 cm fonctionnait comme prévu. Le correctif sélectionne groupes de géométrie de scène plutôt que le groupe robot.

**État restant :** probe de modèle favorable, runtime ROS post-correctif non confirmé. Il faut relever dans `/environment/map` les percentiles préfiltre, `depth_pixels_in_range`, `points_camera`, `points_after_tf`, XYZ map, bandes de hauteur et `cells_after_frame.known`.

### B. « Failed to initialize wait set » avec `timeout ros2 topic echo/hz`

Ce message peut provenir de la fermeture du contexte ROS par `timeout` pendant que le CLI termine son wait set. Il ne suffit pas à démontrer une panne du producteur. Pour séparer les causes, reproduire par abonnement ROS de durée bornée contrôlée (par ex. `test_m3_verify.py`) et comparer avec l’arrêt induit par `timeout`.

### C. Débit caméra faible

La configuration demande une cible de 15 Hz. Des mesures utilisateur antérieures ont indiqué environ 2,3–2,9 Hz pour `/camera/color/image_raw`. Le code exécute rendu RGB, raycast depth CPU, alignement, puis publication; M3 abandonne les captures si les files bornées sont pleines pour ne pas bloquer la physique. Une nouvelle mesure sur la configuration cible est nécessaire avant d’attribuer le goulot à un composant précis.

### D. Construction overlay Python

Le diagnostic antérieur a identifié le conflit de signature `canonicalize_version(..., strip_trailing_zero=...)`. Le script vérifie puis installe `packaging==24.2` au démarrage si nécessaire, avant de compiler uniquement `g1_interfaces`. C’est un workaround runtime et ne prouve pas qu’un overlay complet `g1_recon` a été compilé ni que tout le système a démarré.

## Plan de validation priorisé

1. **Après relance contrôlée**, confirmer la branche/config effective, les logs de M3/M4 et l’absence d’erreur de démarrage.
2. Lire `GET /status` (HTTP 200, JSON) puis `GET /environment/map`; confirmer `camera.live`, CameraInfo, les compteurs RGB/depth/TF et le pose pelvis.
3. Confirmer l’encodage `32FC1`, les dimensions/step, percentiles depth, `depth_pixels_in_range > 0`, `points_camera > 0` et `points_after_tf > 0`.
4. Vérifier `points_xy_in_bounds`, points dans bandes sol/obstacle et **`cells_known > 0`**. Garder l’inconnu distinct du libre.
5. Confirmer l’évolution de carte après déplacement contrôlé et vérifier que le robot affiché suit `map -> pelvis`.
6. Tester la commande clavier en mode sûr : publications `/cmd_vel_manual`, arrêt au relâchement/perte de focus, arbitrage du pad, arrêt/estop et redémarrage.
7. Tester une mission complète avec gating actif : au moins 11/12 secteurs, bag MCAP terminé, reconstruction TSDF non vide, contrôles qualité et artefacts récents.
8. Lancer les tests unitaires ciblés puis les tests M3/M4/P6 et le protocole de démarrage/arrêt.

## Risques/écarts à traiter

- La carte BEV live vient des points RGB-D, non du mesh TSDF; documenter ce choix ou faire évoluer l’architecture si le mesh doit impérativement être la source de vérité.
- `integrated_session.yaml` mentionne toujours la variante/scène 29 DoF alors que le script fixe RICO 43 DoF.
- Les paramètres `scan.yaml` de caméra sont des paramètres de planification; vérifier leur calibration face au `CameraInfo`/FOV réellement publié par RICO.
- Réconcilier expérimentalement le délai de `safe_stop` (attente par défaut 3 s) avec le watchdog configuré à 5 s.
- Mesurer le débit caméra au runtime et identifier le coût dominant (raycast, alignement, rendu ou transport).
- Remplacer l’installation conditionnelle de `packaging` au lancement par un environnement d’image reproductible, dans une tâche séparée autorisée.

