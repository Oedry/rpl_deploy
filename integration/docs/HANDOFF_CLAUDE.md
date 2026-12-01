# Handoff technique — RPL M4 / G1 Scanner

## Contexte de travail

- Dépôt : `Oedry/rpl_deploy`, racine `/home/camille/Documents/rpl_m4`.
- Branche de travail : `dev/3d_reconstruction` (ne pas changer).
- Le dossier `integration/` est un répertoire, pas une branche.
- Pour la tâche documentaire en cours, les créations sont limitées à `integration/docs/`.
- Le worktree était déjà modifié avant la documentation. Préserver toutes les modifications locales; aucun commit/push/merge.
- Le dépôt externe `g1_scan`, les autres worktrees/branches, l’image Docker partagée, MuJoCo/XML, la policy et le contrôleur ne font pas partie de cette tâche.

## Configuration intégrée

Commande habituelle :

```bash
cd /home/camille/Documents/rpl_m4
./scripts/start_g1_scanner.sh
```

Le script utilise `g1_scan:m2`, conteneur `g1_scanner`, ROS domain 77, Cyclone DDS, scène [`../../deploy/deploy_mujoco/scene/rico_scene_g1_43dof_static.xml`](../../deploy/deploy_mujoco/scene/rico_scene_g1_43dof_static.xml), configuration `configs/rpl_lane_43dof.yaml`, ports HTTP host-local par défaut 8090. L’arrêt est `./scripts/stop_g1_scanner.sh`.

Logs :

```bash
docker exec g1_scanner sh -c 'tail -n 100 /tmp/g1_*.log'
curl -i http://127.0.0.1:8090/status
curl -i http://127.0.0.1:8090/environment/map
```

Ne pas confondre « processus lancé » avec système validé. Le script bâtit l’interface `g1_interfaces`, puis sonde le status et les flux; il ne constitue pas un test complet de scan et de reconstruction.

## Architecture à préserver

- M3 publie des copies d’état MuJoCo, l’horloge, `/tf`, RGB-D et IMU.
- M4 est une mailbox de commandes; le contrôleur RPL reste l’unique exécuteur de locomotion.
- Le corps RPL utilise 29 sorties policy; les 14 articulations de mains Dex3-1 restent à part et Leap Motion pilote curls/poignets.
- Le scan manager possède `/scan_object_exec`; l’orchestrateur M5 expose `/scan_object` à l’UI.
- Les images capturées sont enregistrées en MCAP; le TSDF Open3D reconstruit depuis le bag et les poses TF.
- La grille opérateur est une projection directe des points RGB-D en map. Ce n’est pas le mesh TSDF.
- La GT de scène est une référence de diagnostic, pas la carte capteur opérationnelle.

## Incident depth : éléments établis

- Topic consommé par la carte : `/camera/depth/image_rect_raw`, aligned RGB, `32FC1`, mètres, `camera_color_optical_frame`.
- Bornes configurées UI : Z axial 0,15–8 m; le filtre n’était pas la cause.
- Mesure runtime antérieure fournie : 916 043 valeurs positives sur 921 600 et aucune dans la plage.
- Cause identifiée par probe modèle : rayons `head_camera` interceptés par géométries robot du groupe 0.
- Correctif déjà présent dans M3 pour `head_camera` : groupes scène 2/3 actifs, groupe robot 0 désactivé.
- Probe modèle post-correctif : 3 394/3 600 retours scène et 3 448 pixels alignés.
- **À ne pas déclarer comme résolu en runtime** tant que `points_camera > 0` et `cells_known > 0` n’ont pas été observés dans une session post-correctif.

## Points à confirmer au prochain run

1. `GET /status` répond bien du navigateur/hôte avec JSON et `camera.live=true`.
2. `/environment/map` montre la depth préfiltre et les stamps cohérents.
3. Les nombres `depth_pixels_in_range`, `points_camera`, `points_after_tf`, `points_xy_in_bounds`, `points_obstacle_band_in_bounds` et `cells_known` sont strictement positifs.
4. La pose `robot_pose` suit la TF `map -> pelvis`; la grille est ancrée par `camera_start`.
5. Le stream caméra atteint un débit suffisant. Les mesures utilisateur précédentes de 2,3–2,9 Hz sont un historique, non une nouvelle mesure après le correctif.
6. Une mission complète réalise acquisition, arrêts sûrs, bag lisible, TSDF non vide et artefacts de mesh fraîchement produits.

## Écarts connus

- `integration/config/integrated_session.yaml` décrit encore 29 DoF/scène générée; le script de démarrage impose 43 DoF/RICO. Clarifier ce paramétrage sans casser le lancement courant.
- Aucun `use_sim_time` n’est explicitement activé par le script/nœuds examinés. Les composants consomment les stamps et `/clock` directement; les délais de sécurité utilisent aussi le temps mural.
- `safe_stop` attend par défaut 1+2 s; le script configure le watchdog M4 à 5 s. Vérifier le déroulement exact du stop sur le système.
- Le script peut installer `packaging==24.2` pendant chaque démarrage si l’environnement en a besoin; ce n’est pas une construction d’image déterministe.
- Le flux BEV n’est pas dérivé du mesh TSDF.

## Validation disponible

Tests ciblés : `pytest` pour `test_perception.py`; tests HTTP avec ROS dans `test_operator_ui_http.py`; `integration/ros2/test_m3_verify.py`, `test_m4_cmd.py`, `test_m5_fsm.py`, `test_p6_safety.py` et `test_m4_mapping.py`.

Les résultats historiques consignés : 32 tests perception passés et probe raycast modèle favorable. La validation ROS/MuJoCo end-to-end après le correctif n’est pas attestée. Relancer les tests runtime dans le conteneur et rapporter les sorties réelles, sans extrapolation depuis les tests synthétiques.

