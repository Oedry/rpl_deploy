# ROS 2, MuJoCo et TF

## Propriété de l’état

`run_sim.py` est l’unique propriétaire de `MjModel`, `MjData`, de la physique et de la policy. `M3RosBridge.tick()` prend des copies sous verrou; le thread ROS publie l’état et le thread capture utilise une copie de `MjData`. Les abonnés ROS ne mutent donc pas l’état physique directement.

## Nœuds et topics observés dans le code

| Nœud/composant | Publications | Abonnements / rôle |
|---|---|---|
| `m3_state_publisher` | `/clock`, `/joint_states`, `/tf`, `/imu/data`, `/g1_pipeline/loco_state`, RGB-D/CameraInfo, option `/livox/lidar` | copie l’état MuJoCo |
| `m4_cmd_bridge` | `/g1_pipeline/cmd_status` (JSON) | `/cmd_vel`, `/cmd_vel_manual`, `/g1_pipeline/mission_mode`, `/estop` |
| `mujoco_leap_teleop_controller` | — | `/leap_motion/{left,right}/fingers`, `/leap_motion/{left,right}/wrist_pose` |
| `scan_manager` | `/cmd_vel`, `/scan/view_event` | `/tf`, RGB, `/clock`, `/cmd_vel_manual`, `/estop`, `/g1_pipeline/loco_state`; action `scan_object_exec` |
| `m5_mission_node` | `/g1_pipeline/mission_mode`, `/g1_pipeline/mission_state`, `/estop`; action façade `/scan_object` | `/g1_pipeline/loco_state`, `/g1_pipeline/cmd_status`, `/g1_pipeline/mission_cmd`; client action vers scan manager |
| `operator_ui` | `/cmd_vel_manual`, `/estop`, `/g1_pipeline/freeze_motion`, `/zone_selection`, `/zone_point_of_interest`, `/zone_status` | RGB, depth alignée, `/tf`, couleur CameraInfo, `/scan/view_event`; client `/scan_object` |

`/clock`, `/joint_states`, `/tf`, `/imu/data`, RGB et depth utilisent le temps simulé MuJoCo. La profondeur capteur utilise `32FC1` en mètres; le raycast la convertit en profondeur axiale Z. Le lidar est désactivé par défaut et la source LiDAR de `PerceptionEngine` reste indisponible.

### Appariement des images et poses

- **Console** : RGB/depth sont mis en tampon sous leur stamp exact; une TF caméra dans la fenêtre `camera_tf_tolerance_ns=60 ms` complète la frame. `CameraInfo` couleur la plus récente est requise. Les statistiques de `/environment/map` exposent les stamps et les comptes d’entrées.
- **Mission/scanner** : `RplSensorAdapter` conserve des buffers bornés, préfère les stamps RGB/depth identiques, accepte un skew ≤40 ms et une TF proche ≤60 ms; l’âge des flux est mesuré sur l’horloge murale et le retard de frame comparé à `/clock`.
- **Reconstruction** : `reconstruct.read_messages()` choisit des frames dans les fenêtres de vues, puis associe les depth et TF les plus proches selon les tolérances de `recon.yaml`.

Les échéances de déplacement et watchdog sont basées sur le temps mural monotone; le scan utilise `/clock` pour sa durée simulée. Recherche dans le code courant : aucun paramètre `use_sim_time` n’est explicitement activé par le script ou les nœuds examinés. Les consommateurs traitent donc directement les stamps de messages et utilisent `/clock` explicitement lorsqu’ils en ont besoin; ne pas affirmer que tous les timers ROS sont synchronisés sur le temps simulé.

## Repères TF M3

Transformations publiées dynamiquement à la cadence d’état configurée (50 Hz par défaut) :

```text
map
 └─ pelvis
     ├─ torso_link
     │   └─ imu_link
     └─ d435_link

map ── camera_color_optical_frame
map ── camera_depth_optical_frame
```

`map -> pelvis` provient de la pose monde du corps MuJoCo `pelvis`. Les transformations `pelvis -> torso_link` et `pelvis -> d435_link` sont relatives; si `d435_mount` n’existe pas, `d435_link` est un alias du corps qui porte la caméra. Les frames optiques sont publiées directement en poses complètes dans `map`, après conversion caméra MuJoCo → optique ROS : `x_opt=x_mj`, `y_opt=-y_mj`, `z_opt=-z_mj`.

Pour RICO, faute de caméra distincte `d435_depth`, le nom `camera_depth_optical_frame` est publié sur la même caméra physique sélectionnée pour `head_camera`; les deux flux image ne représentent pas deux capteurs stéréo dans ce cas. L’image depth alignée porte `camera_color_optical_frame`; le flux natif, lorsqu’activé, porte `camera_depth_optical_frame`.

## Contrats de commande et sécurité

- Mode initial : `manual`. `/cmd_vel` autonome n’est accepté qu’en mode `autonomous`.
- `/cmd_vel_manual` est une voie séparée; la page UI la publie pendant la conduite clavier.
- `vy` est refusé hors d’une faible tolérance, car `RplLane.step()` force la vitesse latérale à zéro.
- Les limites, enveloppes combinées et watchdog sont visibles dans `cmd_bridge` et `/g1_pipeline/cmd_status`; distinguer les valeurs validées des limites provisoires du YAML.
- `/estop=True` purge les commandes et force la stance; l’UI publie aussi l’estop pour interrompre durablement une mission de zone ou un scan.
- `scan_manager` ne capture pas tant que stabilité de pose, gate locomotion et, quand configuré, présence du gardien d’escaliers ne sont pas confirmés.

## Vérification ROS

Le script intégré impose le domaine 77, Cyclone DDS, `ROS_LOCALHOST_ONLY=1` et une configuration CycloneDDS dédiée. Le test `integration/ros2/test_m3_verify.py` vérifie clock, joint states, TF, IMU, images, CameraInfo et reprojection sur la géométrie du modèle. La version d’intégration doit être lancée dans le même domaine que `run_sim`; un simple `ros2 topic list` ne prouve ni le contenu valide ni le débit attendu.

