# Rapport final d'intégration — G1 Scanner dans rpl_deploy

Mission de finalisation et de publication — branche `dev/3d_reconstruction`.

## 1. Dépôt et branche finalisés

- Dépôt : `git@github.com:Oedry/rpl_deploy.git` (remote `origin`).
- Le « dépôt de référence » `/home/camille/Documents/rpl_deploy` et le worktree
  M4 `/home/camille/Documents/rpl_m4` sont **le même dépôt Git** (worktrees
  partagés) : la branche `dev/3d_reconstruction` existait déjà localement avec
  les commits M4 — aucune copie de fichiers ni transfert n'a été nécessaire.
- Branche publiée : `dev/3d_reconstruction`.
- HEAD final local : voir §8 (valeur exacte après commit documentaire).
- Dépôt principal `/home/camille/Documents/rpl_deploy` : inchangé, sur
  `dev/mujoco` @ `2177191` (fichiers non suivis `MUJOCO_LOG.TXT` et `integration/`
  préexistants, non touchés).
- Worktree investigation `/home/camille/Documents/rpl_stab`
  (`investigation/stability` @ `e731476`) : intact.
- `main` et `dev/manipulation` : non modifiés. Aucune fusion, aucun reset,
  aucun force push.

## 2. Commits intégrés (base 296430d → e1b21f4)

| Commit | Contenu |
|---|---|
| `3796681` | M4.0 : mapping actionneurs par nom (`rpl_actuators.py`) + tests + docs |
| `6840b83` | M4.0 : gate stabilité (180 s + 5×30 s, CSV/JSON) |
| `b2e9191` | M4.1 : pont de commande ROS 2, arbitrage manuel/autonome, watchdog |
| `e1b21f4` | REPORT_M4.md, README_TEST_M4.md, scripts opérateur m4_* |

Plus le commit documentaire de finalisation (ce rapport + correction
d'attribution des chutes dans `docs/M3_VALIDATION.md`).

## 3. Audit des 29 fichiers du diff 296430d..e1b21f4

- **Code M4.0** : `deploy/deploy_mujoco/rpl_actuators.py` (mapping par nom via
  `actuator_trnid`, protection `mjJNT_FREE`, `RplMappingError` explicite),
  `run_sim.py` (plus aucun repli positionnel `ctrl[:29]`),
  `controllers/locomotion.py` (arbitrage `set_autonomous_source()`,
  `_autonomous_tick()`, chemin manuel extrait verbatim).
- **Code M4.1** : `integration/ros2/m4_cmd_bridge.py` (mailbox thread-safe,
  watchdog `time.monotonic()`, rejet vy, filtre NaN/Inf, purge au changement
  de mode, clamp PROVISOIRE vx 0.5 / wz 0.8), `m4_stab_sim.py` (harnais),
  `m3_bridge.py` (blindage `destroy_node`, 5 lignes).
- **Tests** : `test_m4_mapping.py` (34 tests), `test_m4_cmd.py` (28 tests).
- **Résultats** : `integration/results/m4_gate/` — 12 CSV/JSON de mesure
  (gate 180 s, 5×30 s, run cmd), preuves volontairement versionnées.
- **Config** : `integration/config/integrated_session.yaml` (bloc `cmd_bridge`,
  valeurs `provisional: true` explicites).
- **Docs** : `REPORT_M4.md`, `README_TEST_M4.md`, `docs/M4_ACTUATOR_REFERENCE.md`,
  scripts `scripts/m4_start.sh` / `m4_sendcmd.sh` / `m4_stop.sh`.

**Aucun gros binaire ONNX/STL dans le diff M4.** Les gros fichiers ONNX, STL et
meshes visibles dans l'arbre HEAD sont des assets upstream préexistants
(politiques RPL et modèles G1), non ajoutés par M4. Aucune copie accidentelle,
aucun fichier temporaire.

## 4. Audit technique

Vérifié dans le code (grep + lecture) :
- Mapping : par nom uniquement, aucun `ctrl[:29]` restant, actionneurs de base
  libre jamais écrits, mains 43 DOF jamais écrites (tests T4).
- Pont : pas d'écriture directe `target_cmd` depuis ROS (arbitre dans
  `locomotion.py`), watchdog temps mural, STANCE explicite après settle,
  vy rejeté (`vy_eps`), mailbox vidée au changement de mode, statut JSON 5 Hz.
- Boucle physique : aucune opération ROS bloquante (thread dédié + snapshot).
- Aucun chemin absolu au poste de développement dans les scripts et le code
  (vérifié par grep sur `scripts/`, `integration/`, modules modifiés).
- Aucune dépendance obligatoire à Leap Motion / webcam / manette / XR
  (`PAD_ALLOW_NO_PAD=1`, démarrage sans périphérique testé).
- Défaut STAND/WALK unidirectionnel (`rpl_lane.py`) : **non corrigé**,
  explicitement reporté à M5a.
- Gains PD, politique ONNX, observations : inchangés.

## 5. Tests réellement exécutés pendant cette mission

| Batterie | Résultat |
|---|---|
| `test_m4_mapping.py` (conteneur g1_scan:m2, MuJoCo 3.17, ROS Humble sourcé) | **34/34 PASS** (T1–T4, 29 et 43 DOF + scènes) |
| `test_m4_cmd.py` (session réelle headless temps réel 28 s, PAD_CMD_BRIDGE=1) | **28/28 PASS** — marche dx=0.487 m, rotation Δyaw=0.741 rad, arrêt v=0.045, rejet latéral (9/144), watchdog + stance forcée dx=0.000, reprise, retour manuel ; z_min=0.733, RTF=0.999 |
| `test_m3_verify.py` (régression M3, procédure officielle m3_start.sh : CycloneDDS + PAD_ROS2_BRIDGE=1 + scène générée) | **29/29 PASS** — /clock 50 Hz monotone, TF d435 ±1 mm, IMU \|acc\|=9.810, RGB 1280×720 var>0, depth 32FC1 reprojection sol z=0.0 cm, CameraInfo fx cohérents |

Note d'exécution : deux lancements initiaux ont échoué pour des raisons
environnementales de l'opérateur, diagnostiquées puis corrigées — (1)
`test_m4_cmd.py` sans `PAD_CMD_BRIDGE=1` (pont désactivé par défaut), (2)
`test_m3_verify.py` sans le simulateur + environnement CycloneDDS du harnais
officiel (`m3_start.sh`). Les relances conformes passent intégralement. Ce ne
sont pas des régressions produit.

## 6. Validations antérieures réutilisées comme preuves (M4, commit e1b21f4)

- Gate M4.0 : 180 s headless + 5×30 s (seeds 1–5) sans chute, RTF 3.34–3.39
  (CSV/JSON versionnés dans `integration/results/m4_gate/`). Gate 180 s **non
  re-joué** dans cette mission (budget 30 min) — preuve antérieure conservée.
- Suite g1_recon : 344/345 — l'échec `test_operator_ui_http::
  test_polygon_really_published_and_poi` est environnemental (isole 13/13 ;
  ExternalShutdownException rclpy entre tests du même process). **Non re-joué**
  dans cette mission. Scanner G1 non modifié par M4.
- Flux opérateur interactif : `scripts/m4_start.sh 60` (RTF 0.999), marche
  autonome +0.56 m, `m4_stop.sh` propre.

## 7. Documentation

- `README_TEST_M4.md` : commandes toutes relatives au dépôt (aucun chemin
  worktree), testées lors de M4 ; prérequis, démarrage, vérification topics,
  marche avant, rotation, watchdog, arrêt propre couverts.
- `docs/M3_VALIDATION.md` : **corrigé** — l'attribution des chutes à une
  « instabilité inhérente à rpl_deploy » est remplacée par la cause racine M4.0
  (mapping positionnel erroné `ctrl[:29]`), avec référence à `REPORT_M4.md` ;
  la limitation restante est reformulée (STAND/WALK unidirectionnel → M5a).
- `REPORT_M4.md` : conservé tel quel (rapport historique de la mission M4, les
  chemins worktree qu'il mentionne sont descriptifs de l'époque).
- Paramètres provisoires signalés : limites de clamp, watchdog, settle
  (`provisional: true` dans le YAML et les logs du pont).
- Non prétendu : la caractérisation physique des limites de la politique (M5a)
  n'est PAS faite ; calibration D435i physique inconnue.

## 8. Publication

- `origin/dev/3d_reconstruction` n'existait pas avant publication : push simple,
  aucun commit distant écrasé, aucun force push.
- Push avec tracking (`git push -u origin dev/3d_reconstruction`).
- HEAD distant vérifié après publication : voir §12.

## 9. État des scripts

- `scripts/m4_start.sh` / `m4_sendcmd.sh` / `m4_stop.sh` : exécutables, testés
  (M4 + cette mission pour le cycle test complet en conteneur).
- `scripts/m3_start.sh` / `m3_stop.sh` / `m3_status.sh` : inchangés, testés en M3.
- Aucun script n'arrête de conteneur étranger au projet (cible explicite
  `m4_sim` / `m3_sim` uniquement).

## 10. Instructions de démarrage

Voir `README_TEST_M4.md` (racine du dépôt). Résumé :

```bash
# prérequis : image g1_scan:m2, clone du dépôt, branche dev/3d_reconstruction
scripts/m4_start.sh 60                                   # simulateur + pont M3/M4
scripts/m4_sendcmd.sh 0.2 0.0 4                          # petite marche avant 4 s
scripts/m4_sendcmd.sh 0.0 0.3 3                          # rotation
scripts/m4_sendcmd.sh 0.0 0.0 2                          # arrêt
scripts/m4_stop.sh                                       # arrêt propre
```

Attention : `PAD_CMD_BRIDGE=1` est requis pour le pont de commande (fait par
`m4_start.sh`) ; sans lui, le simulateur tourne en stance seule.

## 11. Travaux reportés à M5a

- Caractérisation physique de la politique (limites vx/wz réelles, essais
  avant/arrière/rotation/virages/arrêt/redémarrage) → remplacement des clamp
  PROVISOIRES.
- Correction du verrou STAND/WALK unidirectionnel (`rpl_lane.py:181-192`) avec
  hystérésis, à partir de la caractérisation.
- Certification des appuis (capteurs de force + `mjData.contact`/`efc_force`)
  selon le protocole du complément documentaire.
- Validation du mapping sur l'exemplaire physique du hackathon (montage D435i,
  variante réelle du G1).
- Fréquence caméra (5.6 Hz mesurée < 15 Hz cible, raycast CPU).

## 12. HEAD final

Voir le résumé final de la session : HEAD local = HEAD distant après push
(`git push -u origin dev/3d_reconstruction`, vérifié par `git ls-remote`).
