# Algorithmes et perception

## Deux traitements depth différents

Le système emploie la depth MuJoCo de deux façons qu’il ne faut pas confondre :

1. **Policy locomotion RPL** : dans [`../../deploy/deploy_mujoco/rpl_lane.py`](../../deploy/deploy_mujoco/rpl_lane.py), deux caméras policy (`cam_front_depth`, `cam_back_depth`) sont rendues en 240×135, redimensionnées en 48×27, écrêtées à `[0.1, 2.0] m`, normalisées et intégrées aux observations ONNX. Ce flux interne n’est pas le topic caméra opérateur.
2. **Scanner/console** : [`../ros2/m3_bridge.py`](../ros2/m3_bridge.py) publie RGB-D ROS; `perception.py` utilise la depth alignée sur RGB pour la grille live; Open3D utilise les images du bag pour le TSDF après acquisition.

## Production RGB-D M3

Pour la scène RICO, M3 choisit `head_camera` pour la couleur et, en l’absence de `d435_depth`, réutilise la même caméra pour la profondeur. Les dimensions du contrat scanner sont RGB 1280×720, depth native 848×480. La depth publiée sur `/camera/depth/image_rect_raw` est ensuite alignée dans le repère couleur et en 1280×720; le flux natif est publié séparément si `publish_native_depth` est activé.

Les messages depth sont `32FC1`, little-endian, en mètres. Le raycast produit une distance le long du rayon, puis `_depth_zfac` donne la profondeur axiale Z. `_align_depth_to_color` reprojette la depth native à l’aide des intrinsics RGB/depth calculées et d’un z-buffer local. Les `CameraInfo` de l’image alignée utilisent les dimensions et intrinsics RGB. Le modèle MuJoCo reste la source de l’intrinsic/FOV; il s’agit d’une caméra pinhole sans distorsion modélisée.

### Cause racine documentée et correctif

Le masque historique du raycast incluait le groupe de géométries robot (groupe 0), et les rayons de `head_camera` touchaient la géométrie de la tête avant la scène. Le diagnostic utilisateur voyait 916 043 valeurs finies positives sur 921 600 pixels, toutes autour de 1,4–2,1 cm, donc rejetées par le filtre opérateur de 0,15 m.

Le correctif dans `_depth_ray_group_for_camera()` est limité au cas `head_camera` : désactive groupe 0 et active groupe 3, tout en conservant groupe 2. Le probe de modèle consigné a trouvé :

| Mesure de probe | Avant | Après |
|---|---:|---:|
| Rayons testés | 3 600 | 3 600 |
| Retours touchant le robot / scène utile | 3 600 auto-hits à 0,01421–0,02108 m | 3 394 retours scène |
| Plage des retours scène | — | 1,716–6,601 m |
| Pixels après alignement | — | 3 448 |

Ce test prouve la cause au niveau du modèle/raycast, pas la disponibilité de cellules BEV sur une session ROS. Le test end-to-end post-correctif reste requis.

## Ingestion BEV RGB-D

`OperatorUI._feed_perception()` n’ingère une image que lorsque la frame contient RGB, depth et une TF caméra associée; `CameraInfo` couleur doit être disponible. Le code associe les frames par stamp exact; la TF `map -> camera_color_optical_frame` la plus proche doit être à moins de 60 ms. M3 publie RGB et depth alignés au même stamp.

### Décodage et reprojection

Dans `perception.py` :

- `decode_depth_image()` accepte exclusivement `32FC1`, tient compte de l’endianness et du `step` de ligne, retourne du `float32` sans conversion mm↔m.
- `depth_value_statistics()` fournit min/max, percentiles échantillonnés et compteurs de zéros, NaN, Inf et valeurs positives.
- `reproject_depth()` filtre l’axe optique Z en mètres (défaut 0,15–8,0 m), échantillonne à pas 4, puis applique la matrice caméra→map.
- La convention optique ROS est `(x droite, y bas, z avant)`. Les intrinsics proviennent du `CameraInfo` couleur; la depth est alignée sur ce repère.
- Les diagnostics de frame contiennent les unités/encodage, les stamps RGB-depth-info-TF, les bornes de Z, les points caméra/map, les bornes XYZ et les comptes après classification.

### Grille et bandes de hauteur

Valeurs de [`../scanner/config/operator_ui.yaml`](../scanner/config/operator_ui.yaml) :

- résolution : `0.05 m/cellule`;
- étendue : `16 m`;
- origine : `camera_start`; la première TF caméra réelle centre la fenêtre bornée sur la caméra. L’origine fixe `[-8, -8]` n’est donc pas l’origine finale dans ce mode;
- libre au sol mesuré : `z < 0.06 m`;
- bande obstacles : `0.06 ≤ z ≤ 1.35 m`;
- au-dessus de 1,35 m : ignoré pour l’occupation de navigation;
- seuils : au moins 3 hits pour occupé ou 3 observations sol pour libre.

Une cellule non classée reste inconnue. La grille ne marque libre que les cellules où le sol a réellement été observé; elle n’infère pas libre le long d’un rayon 2D, pour éviter de cacher un obstacle bas. Les obstacles extraits pour le planificateur sont issus des composantes occupées du grid.

La couche `RGB-D BEV` de la page affiche les couleurs de points reconstruits projetés sur XY; la couche Occupancy colore libre/occupé/inconnu. La pose robot est tirée de `map -> pelvis`, et le cap du robot de son yaw TF. Le code UI décale les rangées de la grille pour afficher +Y vers le haut.

**Limite d’architecture :** la BEV live est une projection des nuages de points RGB-D, pas une projection du mesh TSDF. Le mesh TSDF est construit séparément après la mission. La ground truth MuJoCo de `/environment/map` reste une référence activable, jamais le contenu opérationnel du grid.

## Reconstruction TSDF après scan

`scan_manager` enregistre MCAP et des événements `/scan/view_event`. `reconstruct.py` associe chaque vue aux images RGB/depth et au TF par timestamps et lit les intrinsics de `/camera/color/camera_info`. Il forme les entrées RGB-D avec `depth_scale=1.0`, puis intègre Open3D `ScalableTSDFVolume` en utilisant `inverse(map_to_camera)`.

Configuration nominale de [`../scanner/config/recon.yaml`](../scanner/config/recon.yaml) :

- voxels 3 mm, troncature TSDF 12 mm;
- profondeur d’intégration tronquée à 2 m (`render.far_plane_m`);
- plancher estimé puis masqué/nettoyé; coupe de sélection opérateur et géométrie support maintenues;
- export du mesh brut/nettoyé, couleur et métriques; échec explicite si le TSDF est vide.

Pour les scans de zone, `zone_reconstruct.py` réutilise l’association TF/RGB-D et le TSDF : contexte 1 cm, détail 3 mm autour d’un POI si fourni. Le sol est conservé dans le contexte.

## Planification et acquisition de vues

`scan_manager` utilise `viewpoint_planner`, `scan_route`, `v3_nav` et les obstacles déclarés. Le mouvement passe par `CmdVelMotionAdapter` vers `/cmd_vel`. À chaque point de vue, les images doivent être stables en position/yaw et satisfaire `LocoGate` : STAND explicite, état récent, attitude/hauteur/gyro dans les seuils configurés et appuis confirmés aux deux pieds.

Le scan vise 11 des 12 secteurs azimutaux au plus tard à 600 s de temps simulé. Il enregistre les poses réelles, événements, secteurs couverts et omissions dans le bag/ground truth. Le goal n’est déclaré succès que si la couverture minimale, la durée et l’arrêt du recorder sont acceptables.

