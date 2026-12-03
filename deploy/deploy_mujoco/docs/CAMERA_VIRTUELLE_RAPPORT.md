# Rapport — Caméra virtuelle, temps/calibration ROS, keyframes, scénarios

Branche : `feat/virtual-camera` (créée depuis `feat/fastsac-controller`).
Session de nuit, travail sans supervision : les décisions prises seul sont en
section 8. Les mesures effectuées **en local sans Docker ni GPU** sont
identifiées ; tout ce qui exige GL ou ROS 2 est livré sous forme de scripts
prêts à exécuter en conteneur et marqué **INCONNU**.

---

## 1. Fichiers créés / modifiés (commit pour chacun)

| Commit | Contenu |
|---|---|
| `25d3520` | `ros2_sensors.py` : `SIM_USE_SIM_TIME` (+ `/clock`), `SIM_PUBLISH_ODOM` (+ `SIM_ODOM_NOISE`/`SEED`), `SIM_CAM_TF_AT_RENDER` (TF d435 au stamp de l'image), extraction `_setup_camera_rendering()` + `render_rgbd()` + `init_camera_offline()` (additif, chemin par défaut inchangé) ; `reconstruction_mujoco.launch.py` : arg `use_sim_time` (défaut false) ; `reconstruction/config/calibration.yaml` ; `virtual_camera/tests/test_calibration.py` |
| `87a563d` | `virtual_camera/` : `capabilities.py`, `controller_capabilities.yaml`, `virtual_robot.py`, `occupancy.py`, `reachability.py`, `collision.py`, `perturbation.py`, `noise.py`, `keyframes.py`, `session.py`, `runner.py`, `evaluation/` ; scénarios `scene/scenario_carton_{mur,coin,degage}.xml` |
| `711b2c4` | Fix collision (sphères englobantes en coordonnées **monde** — bug : elles étaient comparées en repère local du body, le préfiltre ratait donc les obstacles) ; suite de tests complète (50) |
| `a06fe5b` | `virtual_camera/benchmarks/mesure_marche_fastsac.py` (C.2) ; `perturbation_tolerances.yaml` remplacé par les valeurs mesurées ; `session.py` `settle_s` 1.0 → 2.0 |
| `194186f` | Tests tolérances alignés sur les mesures C.2 |
| `a45e97a` | `benchmarks/c1_equivalence_rendu.py` (C.1) et `benchmarks/c3_nettete_marche.py` (C.3), à exécuter en conteneur (GL) |
| `5d5d547` | `g1_reconstruction/keyframe_selector.py` (+ section `keyframes` dans `mujoco.yaml`/`real.yaml`, entry point `setup.py`, `test_keyframe_selector.py`) |
| `0b606fa` | Docs : `LISEZMOI.md` (section 8), `docs/02_COMMANDES.md` (variables + commandes caméra virtuelle) |

Non commités (conforme aux consignes) : `0,6`, `actionneurs,`,
`MUJOCO_LOG.TXT` à la racine (parasites, ignorés par git — à nettoyer à la
main) ; `reconstruction/exports/` (données générées, gitignore).

## 2. Tâche A — temps, repères, calibration

Implémenté dans `ros2_sensors.py`, additif, OFF par défaut :

- `SIM_USE_SIM_TIME=1` : `_stamp(sim_t)` retourne le temps simulé `d.time`
  pour tous les messages et TF ; `/clock` publié à 10 Hz en temps simulé ;
  cadences caméra/LiDAR gérées en temps simulé.
- `SIM_PUBLISH_ODOM=1` : TF `odom -> base_link` = pose monde du body
  `pelvis` ; `SIM_ODOM_NOISE` (amplitude, défaut 0) + `SIM_ODOM_NOISE_SEED`.
- `SIM_CAM_TF_AT_RENDER=1` (défaut ON si `SIM_USE_SIM_TIME=1`) : le TF
  `torso_link -> d435_link` est calculé depuis le MÊME état MuJoCo que le
  rendu de l'image et publié au stamp de l'image.
- `use_sim_time` ajouté au launch reconstruction (défaut false).
- `calibration.yaml` : valeurs sim copiées du XML/du code, testées contre
  MuJoCo (`test_calibration.py`, 4 tests OK) ; section `real` = INCONNU avec
  la méthode pour la compléter.

**Validation non exécutable en local (pas de ROS 2)** — commandes conteneur :

```bash
docker compose -f deploy/deploy_mujoco/docker/compose.yaml run --rm \
  -e SIM_ROS2_SENSORS=1 -e SIM_USE_SIM_TIME=1 -e SIM_PUBLISH_ODOM=1 \
  g1_simulation bash -c "source /opt/ros/humble/setup.bash && \
  ros2 topic echo /clock --once && ros2 topic hz /clock"
docker compose -f ... run --rm -e SIM_ROS2_SENSORS=1 -e SIM_USE_SIM_TIME=1 \
  -e SIM_PUBLISH_ODOM=1 -e PAD_STAIR_TEST=1 -e PAD_TEST_VX=0.5 g1_simulation ...
# puis : ros2 run tf2_ros tf2_echo odom base_link  (translation qui évolue)
```

## 3. Tâche B — caméra virtuelle (contraintes a–k)

Modules dans `deploy/deploy_mujoco/virtual_camera/`, 50 tests
(`python3 -m pytest virtual_camera/tests -q` → **50 passed** en local),
chaque contrainte a au moins un test positif et un négatif :

| Contrainte | Implémentation | Tests |
|---|---|---|
| a. cinématique seule | `virtual_robot.py` : placement par NOM (`build_rpl_actuator_mapping`, DEFAULT29), `mj_forward`, settle au sol, pose caméra = `camera_pose_odom()` ; RPL refusé (IK manquante, `NotImplementedError`) | 7 |
| b. capacités | `capabilities.py` : bornes YAML + plafonds `TELEOP_AGENT_MAX` lus du compose ; fastsac effectif vx [0, 0.3], vy ±0.2, wz ±0.5 | 6 |
| c. atteignabilité | `reachability.py` (pivot puis avancer, pas de recul) sur carte `occupancy.py` construite du LiDAR virtuel uniquement (`SIM_MID360_WORKER=0`, chemin synchrone, 180×48 rayons) | 6 |
| d. collision | `collision.py` : préfiltre sphères + `mj_geomDistance`, exclut geoms plan (sol nominal) et visuels contype=conaffinity=0 ; marge paramétrable (défaut 0.02 m) | 6 |
| e. perturbation | `perturbation.py` + `perturbation_tolerances.yaml` : **remplacé par les mesures C.2** (xy ±0.12 m, yaw ±0.20 rad, roll/pitch ±0.08 rad, z ±0.03 m), graine fixée ; la pose perturbée est celle placée/publiée | 4 |
| f. capteur | résolution/intrinsèques/near-far identiques à la sim (rendu via `G1ROS2Sensors.render_rgbd`, aucune duplication) ; écarts D435i seulement rapportés (écart 3) | via C.1 |
| g. bruit profondeur | `noise.py` : σ = k·z² (k = 0.005 1/m, à confirmer sur la fiche Intel), fenêtre [0.30 ; 10] m, dropout, surfaces sombres ; s'applique à la depth uint16 après rendu ; graine fixée, désactivable (défaut OFF) | 7 |
| h. auto-occultation | le robot entier est dans la scène rendue (bras inclus), non masqué | via C.1 |
| i. stabilisation | `settle_s = 2.0` (mesure C.2 : 1.5–1.76 s + marge) ; rafale de N images, netteté = variance du Laplacien (cv2) | session |
| j. LiDAR virtuel | mêmes paramètres que la sim (180×48, -7..+52°, 40 m), sert à la carte d'occupation | test occupation |
| k. vérité terrain | seul `evaluation/` lit les chemins d'objet ; test scanne les sources (FORBIDDEN : "Carton", "scenario_", "assets/visuel", "assets/collision") | 3 |

### Scénarios (tâche E)

Les 3 scénarios se chargent (44 joints, Carton0 + head_camera présents,
ncon = 0 au spawn, meshes `visuel/Carton0.obj` + texture `textures/carton.png`
résolus via `meshdir="assets"`) :

- `scenario_carton_mur.xml` : mur 0.05×3×1.25 à x=2.0, carton à 1.7. Attendu :
  face arrière du carton non observable (mur), borne de profondeur par le mur.
- `scenario_carton_coin.xml` : coin à (2, 2). Attendu : deux faces masquées.
- `scenario_carton_degage.xml` : carton isolé à 2.0 m. Toutes les faces
  atteignables en pivotant.

Résultat observé par scénario (rendu/occupation) : à exécuter en conteneur
(C.1/C.3) ; le chargement et le placement sont testés (tests session +
collision).

## 4. Tâche C — mesures

### C.1 équivalence rendu (INCONNU en local, script prêt)

`benchmarks/c1_equivalence_rendu.py` (à lancer en conteneur, GL requis) :
5 poses, `render_rgbd()` vs séquence inline d'avant refactor (référence
`d1719fc`), tolérances annoncées : images octet/octet (max = 0), pose < 1e-9,
intrinsèques vs `calibration.yaml` < 1e-6.

```bash
docker compose -f deploy/deploy_mujoco/docker/compose.yaml run --rm g1_simulation \
  python3 deploy/deploy_mujoco/virtual_camera/benchmarks/c1_equivalence_rendu.py
```

### C.2 marche fastsac headless (MESURÉ, local, sans GL)

`benchmarks/mesure_marche_fastsac.py` réplique la boucle `run_sim.py` format
fastsac (policy 50 Hz → `pd_control` → mapping par nom `rpl_actuators`), cmd
open-loop jusqu'à la cible puis cmd = 0, critère d'arrêt : |v_bassin| < 0.05
m/s maintenu 1 s (timeout 20 s). Terrain 43 DDL, 3 cibles × 5 répétitions.

**DÉCOUVERTE MAJEURE (jamais testée avant — la doc ne couvrait que la marche
continue ou la stance à froid)** :

| vx | Arrêt post-marche (cmd = 0) |
|---|---|
| 0.5 | **JAMAIS** : dérive résiduelle ~0.18 m/s indéfiniment (surplus +10.9 m en 60 s). La policy affiche `standing=True`, phase [π,π], mais continue d'émettre des actions de gait (|action| ≈ 3) |
| 0.3 | **bistable** : un seul tick de commande de différence (2e-5 m de décalage) change l'issue (arrêt à 6.8 s vs dérive à 40 s) |
| 0.2 | fiable : 15/15 runs stabilisés |

Résultats à vx = 0.2 (cibles 1.0 / 1.5 / 2.0 m, 5 reps chacune, JSON :
`reconstruction/exports/mesures/c2_marche_vx02.json`) :

| Grandeur | 1.0 m | 1.5 m | 2.0 m |
|---|---|---|---|
| surplus x (systématique) | +0.082 m | +0.044 m | +0.100 m |
| yaw à l'arrêt | +0.083 rad | +0.096 rad | +0.168 rad |
| z / roll / pitch | 0.754 / 0.035 / 0.036 | 0.748 / -0.007 / 0.056 | 0.757 / 0.037 / 0.027 |
| t stabilisation (sim) | 1.76 s | 1.50 s | 1.72 s |
| dispersion x, y, yaw | **0** | **0** | **0** |
| RTF headless | ~18-21 | | |

- Dispersion nulle = MuJoCo déterministe à état initial identique : la
  variabilité réelle est **INCONNU** (il faudrait le robot ou une source
  d'aléa). Les tolérances (e) couvrent donc l'erreur systématique + marge.
- `perturbation_tolerances.yaml` mis à jour avec ces mesures ;
  `session.py` `settle_s` = 2.0.
- Aucun NaN/CHUTE sur les 15 runs (le garde-fou NaN de `FastsacLane` ne s'est
  jamais déclenché ; z final ~0.75 m partout).

Conséquence opérateur : pour amener le robot à une pose précise avec fastsac,
viser vx ≤ 0.2 m/s sur la fin d'approche ; l'opérateur freine aujourd'hui à la
manette (aucun mécanisme d'arrêt automatique n'existe).

### C.3 netteté marche vs arrêt (INCONNU en local, script prêt)

`benchmarks/c3_nettete_marche.py` (conteneur) : rendu head_camera toutes les
0.5 s pendant la marche puis après stabilisation (critère C.2), variance du
Laplacien (cv2, fallback numpy documenté), images PNG dans
`reconstruction/exports/mesures/c3_nettete/`.

## 5. Tâche D — keyframes

- Format écrit par `virtual_camera/keyframes.py` :
  `reconstruction/exports/keyframes/<session>/kf_XXXX/{rgb.jpg, depth.png, meta.json}`
  (RGB JPEG q92, depth PNG 16 bits sans perte en mm, meta : id, stamp simulé,
  camera_info, pose caméra odom, netteté, visibilité, frame_id).
- Nœud `g1_reconstruction/keyframe_selector.py` : auto-contenu (aucun import
  deploy_mujoco), lit ses topics dans `mujoco.yaml`/`real.yaml`, garde la
  meilleure image d'une rafale (fin de rafale = silence > `burst_gap_s`), seuil
  `min_sharpness`. 3 tests hors ROS (stubs) passent.
- Pas de paquet d'interfaces ROS supplémentaire : le disque partagé suffit et
  le paquet actuel est ament_python (coût d'un paquet d'interfaces non
  justifié).

## 6. Les 6 écarts demandés

1. **Décalage image/pose caméra** : INCONNU en local (rendu GL requis).
   Implémentation livrée : `SIM_CAM_TF_AT_RENDER=1` calcule le TF depuis
   l'état au rendu. Mesure à faire en conteneur (robot arrêt puis
   `PAD_STAIR_TEST=1 PAD_TEST_VX=0.5`) : comparer la pose caméra au rendu vs
   le TF interpolé au stamp image.
2. **Cadence murale à RTF ~0.3** : INCONNU (mesure en conteneur, cf. §2).
   En `SIM_USE_SIM_TIME=1` la cadence est gérée en temps simulé, ce cas
   disparaît.
3. **FOV vs D435i réelle** : MESURÉ sim : fovy 58° vertical en 640×480 →
   horizontal ≈ 2·atan(4/3·tan(29°)) ≈ **72.9°**. D435i (fiche Intel 337029,
   confirmée sur realsenseai.com, à reconfirmer sur la fiche à jour) :
   profondeur ≈ 87°×58° (±3°), RGB ≈ 69°×42°, profondeur min ≈ 0.28-0.3 m.
   ÉCART : le champ horizontal sim (72.9°) est entre les deux ; le vertical
   (58°) correspond au mode profondeur ; pas de distorsion en sim ; near
   effectif sim (0.020 m) < near réel (~0.3 m) → la depth sim voit « trop »
   près. **XML non modifié** (consigne) : signalé seulement.
4. **Profondeur** : MESURÉ par scène (`m.vis.map.znear × m.stat.extent`) :
   terrain 43dof 0.020 / 100 m (extent 2.0), rico 0.020 / 200 m (extent 4.0),
   freebase seul 0.0148 / 73.97 (extent 1.479). La sim n'a aucun pixel
   invalide (0) ; comportement de `render()` au-delà du far : INCONNU (GL),
   à mesurer en conteneur.
5. **RGB inutilisé par fusion** : vérifié — `fusion_node` apparie
   depth+LiDAR (xyz), le RGB n'entre pas dans le nuage (`rgbd_node` produit
   xyz only) ; le RGB sert désormais aux keyframes.
6. **Calibration caméra réelle** : INCONNU (rien dans le dépôt). Où trouver :
   `realsense-viewer` / `rs-enumerate-devices --compact` (intrinsèques usine),
   calibrage extrinsèque par cible ArUco/chessboard sur le G1 réel, ou URDF
   Unitree. Écrit dans `calibration.yaml` section `real`.

## 7. Écarts caméra virtuelle vs sim complète

- La caméra virtuelle est **cinématique** : pas de balancement dynamique du
  pas (le robot est posé/settlé, pas simulé en marche) → images plus stables
  qu'en marche réelle ; C.3 quantifiera l'écart de netteté.
- z imposé par le contact (settle au sol), pas par la policy → hauteur
  d'arrêt ~0.75 m cohérente avec C.2 (0.748-0.757).
- Le robot est exclu du check de collision des geoms plan (sol nominal) —
  une pénétration du sol n'est pas détectée par ce check (couvert par le
  settle) ; limitation documentée dans `collision.py`.
- Tolérances (e) = erreurs systématiques sim + marge ; la variabilité du
  robot réel est INCONNU.
- RPL non supporté (phase 2) : l'accroupissement/hauteur RPL exige une IK
  non disponible ; refus explicite (`NotImplementedError`).

## 8. Décisions prises seul (options les plus prudentes)

1. `SIM_CAM_TF_AT_RENDER` défaut ON uniquement quand `SIM_USE_SIM_TIME=1`
   (l'écart image/TF n'a de sens qu'en temps simulé).
2. Sol exclu du check collision (le robot debout y est toujours en contact).
3. Re-settle depuis +3 cm après perturbation (z imposé par contact).
4. Rendu via import de `G1ROS2Sensors` (pas de duplication) ; `render_rgbd()`
   extrait et partagé, preuve octet/octet à faire en C.1.
5. C.2 à vx = 0.2 (à 0.3 l'arrêt est bistable, à 0.5 impossible) : le
   protocole de la mission (`PAD_TEST_VX`) reste utilisable mais l'arrêt doit
   être assisté. Jamais corrigé dans la policy (fichier interdit).
6. `numpy 2.5.5` en local (pas de roue cp314 pour 2.2.6) vs `2.2.6` en
   conteneur : résultats numériques C.2 à reconfirmer en conteneur si les
   gains de sol diffèrent.
7. Pas de modification de `compose.yaml`, de `run_sim.py`, `controllers/`,
   `rpl_lane.py`, `fastsac_lane.py`, `teleop/`, `deploy_real/`,
   `integration/`, `scene/` existante (lues seulement).
8. keyframes : disque plutôt que paquet d'interfaces ROS (justifié §5).

## 9. Non-régression

- `cd reconstruction/tools/teleop && PYTHONPATH=. python3 test_teleop_core.py`
  → **10 tests OK**.
- Réplique headless de `PAD_STAIR_TEST` (C.2, vx=0.2 puis 0.5) : marche saine,
  z stable ~0.75 m, aucun NaN/QACC sur 15+ runs. Le `run_sim.py` complet
  (viewer, pad, sensors) exige GL/ROS : à relancer en conteneur selon
  `docs/FASTSAC_INTEGRATION.md`.
- 50 tests `virtual_camera/tests` OK ; 3 tests `test_keyframe_selector.py` OK.

## 10. Ce qui n'est pas vérifié (à faire en conteneur)

1. C.1 équivalence octet/octet (`benchmarks/c1_equivalence_rendu.py`).
2. C.3 netteté marche/arrêt (`benchmarks/c3_nettete_marche.py`).
3. `SIM_USE_SIM_TIME` / `/clock` / `tf2_echo odom base_link` (§2).
4. Écarts 1 (image/TF), 2 (cadence), 4 (far plane), 6 (calibration réelle).
5. Comportement réel des 3 scénarios en rendu (chargement testé seulement).
6. Nœud `keyframe_selector` en intégration ROS réelle (tests hors ROS OK).
7. Validation `LISEZMOI.md`/`02_COMMANDES.md` : commandes non exécutées
   faute de Docker (relecture seule).
