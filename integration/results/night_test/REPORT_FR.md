# Rapport de nuit — vérification dev/3d_reconstruction

Date : nuit du 1er au 2 décembre 2026. Exécution non supervisée selon /tmp/night_prompt.md.
Journal détaillé (preuves brutes) : `integration/results/night_test/JOURNAL.md` — logs bruts dans `integration/results/night_test/logs/`.

## 1. Résumé exécutif

- Vérification (et non développement) de l'intégration 3D : 28/42 fichiers de test g1_recon au vert, régressions intactes (perception 37, operator_ui 18/18, m4_cmd 34, m4_mapping 34, m5_fsm 11, p6_safety 30), 4 nouveaux fichiers de test ajoutés (24 tests + 3 xfail).
- 3 FINDINGS de géométrie/planning confirmés par tests de propriétés sur grilles synthétiques : rayon d'orbite trop petit (0,46 m mesuré < 0,58 m requis), scan impossible près d'un mur (abandon de planification), cercle d'obstacle plafonné à 1,2 m laissant 3,6 m d'un mur de 6 m non couvert.
- Runtime : pipeline perception confirmé en direct (points_camera=39779, cells_known=27873, clearance 0,97/0,55/0,42 exposée), MAIS caméra dégradée à 0,692 Hz (vs 2,3–2,9 Hz) et FSM en ERROR (« scan échoué » après 10 timeouts de waypoint à 90 s) → scan NON tenté, conditions non saines.
- Bloqueur runtime : la commande de récupération `safe_stop` demandée par le prompt est rejetée par m5_mission_node (« mission_cmd JSON invalide », 2 tentatives) ; l'ERROR n'a pas pu être effacée à distance.
- Le conteneur g1_scanner a été tué (exit 137) à ~07h28, après la capture des preuves ; la mesure d'attitude (limite de tangage) n'a PAS été exécutée — aucune limite candidate n'est donc rapportée.

## 2. Table des tests

Environnement : conteneur docker `g1_scanner` (ROS Humble, ws /tmp/g1_scanner_ros_ws, /rpl), ROS_DOMAIN 77, port UI 8090. Les tests ros2 sont des scripts autonomes (`python3 integration/ros2/<fichier>` depuis /rpl), pas des fichiers pytest.

| Ensemble | Env | Résultat | Durée | Verdict | Log |
|---|---|---|---|---|---|
| compileall g1_recon + ros2 | hôte | exit 0 (PYTHONPYCACHEPREFIX requis) | ~10 s | PASS | journal §0.4 |
| g1_recon pytest (42 fichiers) | conteneur | 28 verts, 14 en échec classés | ~15 min | PASS w/ findings | logs/step1_*.log |
| test_perception.py | conteneur | 37 passed | n/d | PASS | logs/step1_*.log |
| test_operator_ui_http.py (complet) | conteneur | 18 passed, 0 failed | 62 s | PASS (après fix env port) | logs/step4_operator_ui_http_full2.log |
| test_m5_fsm.py | conteneur | 11/11 | n/d | PASS | logs/step4_*.log |
| test_m4_cmd.py | conteneur | 34/34 | n/d | PASS | logs/step4_*.log |
| test_m4_mapping.py (cwd=/rpl) | conteneur | 34/34 | n/d | PASS | logs/step4_*.log |
| test_p6_safety.py (script) | conteneur | 30/30 | n/d | PASS | logs/step4_*.log |
| test_scan_safety_config.py (script) | conteneur | PASS (« capture gate still rejects pitch ») | n/d | PASS | logs/step4_*.log |
| test_dds_discovery.py (script) | conteneur | discovery OK (1 msg) | n/d | PASS | logs/step1_dds.log |
| test_no_gt_in_execution.py (NOUVEAU) | hôte | 2 passed | n/d | PASS | logs/step2_*.log |
| test_night_lot1_failclosed.py (NOUVEAU) | hôte | 12 passed | n/d | PASS | logs/step2_*.log |
| test_night_planning_geometry.py (NOUVEAU) | hôte | 5 passed, 3 xfailed | n/d | PASS (xfail = FINDINGS) | logs/step3_planning_geometry2.log |
| Runtime /status + /environment/map | conteneur live | lecture OK, valeurs brutes | n/d | PASS (cf. réserve §4) | logs/step5_readonly.log |
| Runtime ros2 topic hz | conteneur live | 0,692 Hz | 12 msgs | FINDING | logs/step5_camera_hz.log |
| Runtime scan /scan_object | conteneur live | non tenté | — | NON RUN (conditions) | logs/step5_loco_state_full.log |
| Runtime récupération safe_stop | conteneur live | rejetée ×2 (« JSON invalide ») | — | BLOCKER | logs/step5_safe_stop2.log |

Échecs classés ENVIRONNEMENT (14 fichiers, étape 1 — Causes C = données absentes du conteneur : /workspace, meshes unitree, assets/object_library, scènes n1_socle/mug, port éphémère) : test_perception_http (7 err), test_scene_backend (5 err), test_scene_registry (2 éch/9 ok), test_v3_scenes (6 éch/5 ok), test_v4_scenes (13 éch/24 ok), test_v52_recon_quality (2 éch/3 ok), test_zone_adaptive_launch (5 err), test_zone_launch_gate (7 err), test_zone_scene (3 éch/2 ok), test_scene_http (7 éch — corrigé ensuite : 6/7 verts, le dernier requiert la scène n1_socle absente), etc. Aucun échec classé « bug produit confirmé » hors FINDINGS ci-dessous.

## 3. Nouveaux tests ajoutés (cette nuit, test-only)

- `g1_recon/test/test_no_gt_in_execution.py` — 2 passed. Scan AST de tout le code d'exécution : aucun accès GT hors chemin gt_debug ; liste des correspondances dans le journal.
- `g1_recon/test/test_night_lot1_failclosed.py` — 12 passed. Validate_zone fail-closed (HTTP 200 + ok:false + code=perception_unavailable), géométrie de sécurité (0,97/0,55/0,42 ; override ne peut qu'augmenter ; invalide → exception), grep de littéraux propre.
- `g1_recon/test/test_night_planning_geometry.py` — 5 passed, 3 xfailed (FINDINGS 3.1/3.2/3.6).
- Fix de harnais (test-only) : `_spawn_ui` retire `G1_OPERATOR_UI_PORT` de l'env des UI de test (sinon elles se lient au 8090 LIVE — cause des 4 « Address already in use ») ; fixture ui_app attend l'ingestion perception ; normalisation de quotes dans test_gt_execution_gate ; G1_GT_DEBUG=1 pour le harnais de scènes GT.

## 4. FINDINGS par sévérité

**Sévère (sécurité/correction)**
1. FINDING-3.1 — Rayon d'orbite sans terme de rayon robot : mesuré 0,46 m < 0,58 m requis (0,03 bounding + 0,55 robot). `viewpoint_planner.py:88`. Preuve : test xfail + scan live précédent (10× « transit waypoint timed out: pose target not reached within 90.0 s »).
2. FINDING-3.2 — Mur à 5 cm derrière l'objet : `plan_avoiding_route` ABANDONNE (« obstacle clearance covers the whole orbit ring ») → scan impossible près d'un mur. `scan_route.py:232+`.
3. FINDING-3.6 — Cercle d'obstacle plafonné à 1,2 m (`perception.py:101,512`) : un mur de 6 m → 1 seul cercle → 3,6 m non couverts ; le planner peut couper par les extrémités.

**Majeur (runtime)**
4. FINDING-5.3 — Caméra à 0,692 Hz (réf. 2,3–2,9 Hz) ; conséquence mesurée : 1516/5024 frames ingérées, 3508 rejetées (gate mouvement). logs/step5_camera_hz.log.
5. BLOCKER-5.5 — Récupération FSM impossible à distance : m5_mission_node rejette `{data: safe_stop}` ET `{"data": "safe_stop"}` (« [M5] mission_cmd JSON invalide », ts 1796167396 et 1796167445). Le schéma attendu sur /g1_pipeline/mission_cmd n'est documenté nulle part dans le prompt ; FSM restée ERROR (mission m5_1796160499, « scan échoué: »).
6. Conteneur tué (exit 137, SIGKILL/OOM probable) à ~07h28 — cause externe, à surveiller.

**Mineur / observations**
7. Réserve de preuve : la lecture /environment/map avec diagnostics (points_camera=39779, etc.) a été transcrite depuis la sortie live mais son log brut n'a pas été sauvegardé avant la mort du conteneur ; la lecture plain (cells_known=27873, obstacles=29, fresh=True) est prouvée dans logs/step5_readonly.log.
8. Déplacement robot ~4,5 m (33.15,1.45 → 28.82,-1.40) avec last_cmd à zéro et mode manual — déplacement non expliqué côté sim, observation seulement.
9. Bruit bénin : ExternalShutdownException au teardown des tests HTTP (28 occurrences), RCLError teardown dds_discovery.

## 5. Résultats runtime

- /status : camera live (age 0,42 s), action « aborted », last_scan_result « abandonné », couverture 0/12.
- /environment/map : source rgbd fresh=True ; 5024 frames vues / 1516 ingérées / 3508 rejetées ; 27873 cellules connues (22609 libres, 5264 occupées) ; 29 obstacles ; clearance_m=0,97, robot_radius_m=0,55, safety_margin_m=0,42 exposées au premier niveau.
- Conditions HANDOFF remplies en direct : points_camera>0 et cells_known>0.
- **Limite candidate de tangage : NON DÉTERMINÉE** — la mesure d'attitude (measure_g1_attitude) n'a pas été exécutée (conditions runtime non saines puis mort du conteneur). Aucune valeur candidate n'est donc rapportée ; le gate « capture gate still rejects pitch » reste PASS au niveau test.
- Scan objet : NON TENTÉ — conditions non saines (caméra dégradée, stand_forced=false, FSM ERROR, dernière mission abandonnée).

## 6. Dépendances sim (observées)

- Conteneur g1_scanner : scan_manager, m5_mission_node, operator_ui:8090 ; ROS_DOMAIN 77 ; CycloneDDS (config autodetermine).
- Absents du conteneur (cause des échecs C) : /workspace, meshes unitree, assets/object_library, scènes n1_socle, données v4.
- Variables d'env influentes : G1_OPERATOR_UI_PORT (héritée par les processus fils — piège corrigé dans les tests), G1_GT_DEBUG (active les chemins GT — doit rester off en exécution).
- m4_mapping exige cwd=/rpl (chemin de scène relatif).

## 7. Non testé cette nuit

- Scan objet complet en conditions saines (5.2/5.4) — bloqué par l'état runtime.
- Mesure d'attitude / limite de tangage candidate.
- test_m3_verify.py (script, exige des topics sim vivants — conteneur mort avant).
- Les 14 fichiers g1_recon classés ENVIRONNEMENT (données absentes du conteneur).
- Comportement hors sim (robot réel) — hors périmètre.

## 8. Commits de la nuit + relance

Commits (branche dev/3d_reconstruction, base `7ae4c65` wip baseline) : `8bb7ef8` (step 1), `42427ae` (fix harnais), `6b766f7` (GT-isolation + Lot 1), `b904b7f` (propriétés planning), `8bf88f4` (fix port UI test), `6a3a044` (step 5), plus le commit du présent rapport. Poussée unique en fin de run vers origin/dev/3d_reconstruction (cf. journal étape 7).

Relance :
```bash
# Tests conteneur (g1_scanner UP requis)
docker exec g1_scanner bash -lc "source /opt/ros/humble/setup.bash && source /tmp/g1_scanner_ros_ws/install/setup.bash && cd /rpl/integration/scanner/ros_ws/src/g1_recon && python3 -m pytest -q test/test_night_lot1_failclosed.py test/test_no_gt_in_execution.py"
docker exec g1_scanner bash -lc "source /opt/ros/humble/setup.bash && source /tmp/g1_scanner_ros_ws/install/setup.bash && cd /rpl/integration/scanner/ros_ws/src/g1_recon && python3 -m pytest -q test/test_night_planning_geometry.py"
# Tests ros2 (scripts)
docker exec g1_scanner bash -lc "source /opt/ros/humble/setup.bash && source /tmp/g1_scanner_ros_ws/install/setup.bash && cd /rpl && python3 integration/ros2/test_m5_fsm.py"
# Runtime : UI http://127.0.0.1:8090 — vérifier /g1_pipeline/mission_state AVANT tout scan
```
