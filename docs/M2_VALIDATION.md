# M2 — Validation du socle d'intégration

Référence : `docs/INTEGRATION_ARCHITECTURE.md` révision 3 (commit 1abd3a2),
complément certification des appuis (473e799).
Branche : `dev/3d_reconstruction`. Date : 2026-11-29.

## 1. Architecture d'exécution retenue

Un seul environnement conteneurisé, image **`g1_scan:m2`**, construite comme
couche **additive** sur `g1_scan:humble` (Ubuntu 22.04 + ROS 2 Humble +
Open3D 0.17.0 + numpy 1.21.5) :

- MuJoCo Python **3.17.0** (pip, `--no-deps` pour préserver numpy 1.21.5) ;
- onnxruntime 1.23.2, torch 2.14.1+cpu, pygame 2.6.1 (dépendances rpl_deploy) ;
- numpy maintenu **< 2** par construction, avec garde-fou exécuté au build ;
- le lib MuJoCo C 3.3.6 d'unitree_mujoco reste en place (le binding pip
  embarque son propre `libmujoco.so` dans site-packages) ;
- `g1_scan:humble` reste la référence standalone du scanner (aucune
  régression possible).

Justification : éviter deux conteneurs et la duplication d'Open3D/ROS ;
le conflit NumPy/Open3D impose numpy 1.x, ce qui est compatible avec les
dépendances rpl_deploy testées.

## 2. Matrice de compatibilité (versions réellement installées et testées)

| Dépendance | Version installée | Statut | Test |
|---|---|---|---|
| Ubuntu / ROS 2 | 22.04 / Humble | ✅ | `ros2 --help`, readers rosbag2 présents |
| NumPy | 1.21.5 (< 2) | ✅ | import + garde au build |
| MuJoCo Python | 3.17.0 | ✅ | scène rpl chargée, mj_multiRay, suite scanner |
| Open3D | 0.17.0 | ✅ | TSDF smoke + 345 tests scanner |
| OpenCV | 4.5.4 (python3-opencv apt) | ✅ | import cv2 |
| onnxruntime | 1.23.2 | ✅ | coexistence avec torch vérifiée |
| torch | 2.14.1+cpu | ✅ | coexistence avec onnxruntime vérifiée |
| pygame | 2.6.1 | ✅ | import |
| rosbag2 / MCAP | writers: mcap, sqlite3 | ✅ | `ros2 bag list plugins` |

## 3. Résolution du conflit NumPy / Open3D

- Open3D 0.17.0 est incompatible NumPy 2.x (documentation officielle :
  NumPy 2 requiert Open3D > 0.18.0). NumPy est donc maintenu < 2
  (1.21.5) dans l'image commune.
- `mujoco==3.17.0` installé avec `--no-deps` pour ne pas tirer numpy 2.x.
- Toute montée d'Open3D (→ numpy 2) est une décision séparée, à valider
  par les tests de géométrie, couleur et reconstruction du scanner.

## 4. Résultats des tests exécutés

Batterie `scripts/m2_validation_battery.sh` (dans g1_scan), conteneur
`--memory=5g`, volumes : `/workspace` (scanner, rw), `/rpl` (rpl_deploy, ro) :

| # | Test | Résultat |
|---|---|---|
| 1 | Versions installées | ✅ numpy 1.21.5, mujoco 3.17.0, open3d 0.17.0, cv2 4.5.4, onnxruntime 1.23.2, torch 2.14.1+cpu, pygame 2.6.1 |
| 2 | ROS 2 Humble | ✅ |
| 3 | Scène `rpl_terrain_29dof.xml` sous MuJoCo 3.17 | ✅ nq=36, nu=35, ngeom=91 ; sonde mj_multiRay OK |
| 4 | TSDF Open3D smoke | ✅ |
| 5 | `test_depth_raycast.py` sous 3.17 | ✅ **6 passed** |
| 6 | Suite complète g1_recon sous 3.17 | ✅ **345 passed, 43 warnings, 9:26** |
| 7 | rosbag2 / MCAP | ✅ writers mcap + sqlite3 |
| 8 | Coexistence torch + onnxruntime | ✅ (numpy 1.21.5 conservé) |
| 9 | Mémoire pic du conteneur | ✅ **3,93 Go** < 5 Go |

### Découverte API majeure : mj_multiRay 3.17

- 3.17 exige un argument supplémentaire `normal` : tableau 1D aplati de
  longueur `3*nray`, writeable (récepteur des normales d'impact) ;
  `None` et les formes 2D `(nray,3)`/`(nray,1)` sont **rejetées**.
- `pnt` reste de longueur 3.
- `cutoff=mjMAXVAL` obligatoire (un cutoff fini décale les distances).
- Compat : `pipeline_backend.py::_render_depth_raycast` détecte la
  signature au premier appel (3.17 avec `normal`, 3.3.x sans) — commit
  `00c8be1` (dépôt g1_scan, branche v4).

## 5. Tests impossibles à exécuter / non couverts à ce stade

- Rendu GL natif (EGL amdgpu cassé sur ce poste) : le depth raycast CPU
  reste le chemin par défaut du scanner ; rien de régressé.
- Contrôleurs natifs rpl_deploy (policy ONNX, manette pygame) : imports
  et dépendances validés, mais **aucune boucle de contrôle lancée** dans
  la batterie (M3+). Non intégré fonctionnellement.
- Lancement applicatif complet de rpl_deploy : non exercé (M3).
- Pas de périmètre fonctionnel nouveau : M2 = socle uniquement.

## 6. Historique des incidents de la batterie (transparence)

1. Run 1 : SIGKILL pendant test_depth_raycast — cause réelle : **OOM
   global de l'hôte** (14 Go, swap saturé), pas le conteneur : deux
   batteries tournaient en parallèle (conteneurs orphelins après kill du
   client docker). Leçon : toujours lancer les batteries détachées
   (`-d` + `docker logs`) et vérifier `docker ps` avant toute relance.
2. Sonde mj_multiRay : `pnt` tuilé à 75 (bug de sonde, corrigé) puis
   forme de `normal` identifiée expérimentalement (1D, 3*nray).

## 7. Fichiers

- rpl_deploy (branche dev/3d_reconstruction) : `integration/config/integrated_session.yaml`,
  `integration/README.md`, `docs/M2_VALIDATION.md` (ce document).
- g1_scan (branche v4) : `00c8be1` (fix mj_multiRay 3.17), `cca0e47`
  (Dockerfile.m2 + batterie de validation).

## 8. Décisions nécessaires avant M3

- Confirmer l'éditeur d'état M3 : publication /clock, /tf URDF, /imu,
  D435i double repère optique (depth + RGB), LiDAR MID-360 (option).
- Choix de la scène rpl de référence pour l'intégration du scanner.
- Extrinsèques caméra de l'exemplaire hackathon : toujours
  [physique à confirmer], aucune valeur inventée.
