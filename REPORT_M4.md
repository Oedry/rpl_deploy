# M4 — Correction du contrôleur G1 et pilotage autonome ROS 2

Branche : `dev/3d_reconstruction` (dépôt `rpl_deploy`). Travail réalisé dans le
worktree `/home/camille/Documents/rpl_m4`. Base : `296430d` (M3.8).
Investigation source : `/home/camille/Documents/rpl_stab`, branche
`investigation/stability`, commit `e731476`.

Environnement de tous les tests : conteneur `g1_scan:m2` (Ubuntu 22.04,
ROS 2 Humble, MuJoCo 3.17.0, NumPy 1.21.5, ONNX Runtime 1.23.2),
`MUJOCO_GL=egl`, `--device /dev/dri`, RAM conteneur limitée à 5 Go.

---

## 1. État Git

- Départ : `dev/3d_reconstruction` @ `296430d` (M3.8), propre. Le checkout
  principal `/home/camille/Documents/rpl_deploy` reste sur `dev/mujoco`
  @ `2177191` (jamais modifié). Travail dans un worktree dédié.
- Arrivée : `dev/3d_reconstruction` @ (voir §9), aucun push, main et
  dev/manipulation intacts, dev/mujoco non fusionné.

## 2. Cause racine du mapping (confirmée dans le code)

`deploy/deploy_mujoco/run_sim.py` (avant correctif, lignes 130-149 et 288-294) :

- Le mapping par nom `rpl_act` n'était construit que si
  `obs_format == "rpl" and m.njnt > 1 + ndof` — vrai uniquement pour le 43 DOF
  (njnt=44 > 30).
- Pour le 29 DOF (njnt=30), `rpl_act` restait `None` et l'écriture tombait sur
  `elif m.nu > tau.shape[0]: d.ctrl[:29] = tau` — or **les actionneurs 0-5 du
  modèle sont `fx,fy,fz,tx,ty,tz`, des moteurs à force NON BORNÉE sur
  `floating_base_joint`** (`g1_29dof_freebase_local.xml:443-449`).
  Les 29 actionneurs corporels sont aux indices ctrl **6-34**.
- Conséquence mesurée (investigation, 5/5 déterministe) : torques de jambes
  (±88 N·m) appliqués comme forces de base → chute explosive à t = 0.36 s
  (z_min −2.12 m, roll = π), identique sur les deux branches et les deux
  scènes. Le bras droit ne recevait aucun torque.

## 3. Correctif M4.0

Nouveau module `deploy/deploy_mujoco/rpl_actuators.py` :

- `build_rpl_actuator_mapping(m, body_joint_names)` → `RplActuatorMapping`
  avec `ctrl_idx`, `qpos_adr`, `dof_adr`, `base_actuator_ids`, et `apply(d, tau)`
  qui n'écrit qu'aux indices validés.
- Mapping **par nom uniquement** : joint du contrat RPL (`BODY_JOINT_NAMES`)
  → actionneur via `actuator_trnid` **et** `actuator_trntype == mjTRN_JOINT`.
  Aucune dépendance à `njnt`, à un ordre supposé, ni à une tranche `ctrl[:N]`.
- Erreurs explicites (`RplMappingError`, jamais de repli positionnel) :
  joint absent, aucun actionneur, mapping ambigu (2 actionneurs sur un joint),
  collision d'indices.
- **Protection base libre** : un actionneur ciblant un joint `mjJNT_FREE`
  n'est jamais retenu ; ses indices sont exposés (`base_actuator_ids`) et
  doivent rester à zéro.
- `run_sim.py` : le mapping par nom est construit pour **tout** format `rpl`
  (29 et 43 DOF) ; le repli positionnel `ctrl[:29]` a disparu du chemin rpl.
  Référence d'indices : `docs/M4_ACTUATOR_REFERENCE.md`.

### Mapping réel mesuré

| Modèle | nu | njnt | base libre | corps | mains |
|---|---|---|---|---|---|
| 29 DOF | 35 | 30 | ctrl 0-5 (`fx..tz`, non bornés) | ctrl 6-34 (29 actionneurs, ordre XML = ordre contrat) | — |
| 43 DOF | 49 | 44 | ctrl 0-5 (identiques) | ctrl 6-34 (identiques) | ctrl 35-48 (14 Dex3-1, non pilotés par la politique) |

Sur le 43 DOF, les actionneurs de main restent gérés par le module `hands`
(servos positionnels, `arbiter.hand_targets`) ; aucune sortie de la politique
n'est détournée vers eux (testé).

## 4. Tests M4.0

`integration/ros2/test_m4_mapping.py` — **34/34 PASS** :
- 4 modèles/scènes (29dof, 43dof, rpl_terrain_29dof, rpl_terrain_43dof) :
  29 sorties mappées, indices uniques, base libre protégée, `trnid` vérifié
  contre les noms de joints, indices 6-34 exacts en 29 DOF ;
- écriture ctrl réelle avec sentinelle : `ctrl[0:6]` intacte, `ctrl[6:35] == tau`,
  `ctrl[35:49]` intact en 43 DOF ;
- joint absent → erreur ; ambiguïté (mini-modèle synthétique) → erreur ;
- régression : l'ancienne écriture positionnelle touche la base libre (bug
  démontré), le nouveau mapping jamais.

### Gate stabilité (harnais `integration/ros2/m4_stab_sim.py`, boucle réelle)

| Test | Résultat |
|---|---|
| 180 s headless, scène rpl_terrain_29dof | **aucune chute**, z_min = 0.733 m, RTF 3.39 |
| 5 × 30 s (seeds 1-5) | **5/5 aucune chute**, z_min = 0.733 m, RTF 3.34-3.39 |

CSV + JSON : `integration/results/m4_gate/gate_*.csv|_summary.json`.
Conforme à la référence d'investigation (c1 : z_min 0.733). Aucun gain,
aucun paramètre physique modifié.

## 5. Architecture M4.1 — pont de commande

```
ROS 2 /cmd_vel (Twist)          /g1_pipeline/mission_mode (String)
        |                                |
        v                                v
  callback ROS (thread m4-cmd)   set_mode() — mailbox vidée à chaque changement
        |                                |
        +-------- mailbox (Lock) --------+
                     |
                     v  snapshot() — thread simulateur uniquement (50 Hz)
   LocomotionController._autonomous_tick()
                     |
     + prise de contrôle manuelle : bouton A/L2 ou stick > 0.12
     + watchdog expiré (time.monotonic()) : cible 0, puis STANCE forcée
       (rpl_lane stand=0) après stand_settle_s — PAS un simple cmd_vel=0
     + sinon : target_cmd = [vx clampé, 0, wz clampé]
                     |
                     v
   slew RATE (inchangé) -> rpl_lane.step() -> policy ONNX -> PD 500 Hz
                     |
                     v
   mapping M4.0 validé -> d.ctrl (base libre protégée)
```

Propriétés :
- Le contrôleur RPL reste l'unique contrôleur de locomotion ; le pont ne
  transmet que des consignes. Aucune écriture directe de `target_cmd` depuis
  ROS (le callback ne touche que la mailbox ; `target_cmd` est écrit par le
  thread simulateur).
- **vy non supporté** : `rpl_lane.step()` force vy=0. Toute commande latérale
  non nulle est rejetée **entièrement** (compteur `rejected_lateral`, statut),
  jamais convertie ni répartie.
- **Watchdog temps mural** (`time.monotonic()`) : expirera même si le temps
  simulé est arrêté. Après expiration : plus aucune réutilisation de la
  dernière commande, cible 0, puis stance explicite après stabilisation
  (défaut 1.0 s, `stand_settle_s`). Un simple `cmd_vel=0` ne suffit pas à
  passer en stance (verrou STAND→WALK unidirectionnel, cf. §6).
- **Arbitrage déterministe** : un seul propriétaire à la fois ; démarrage en
  `manual` ; passage à `autonomous` uniquement via le topic de mode ; la
  mailbox est vidée à chaque changement (une commande ancienne n'est jamais
  réutilisée) ; retour manuel par topic **ou** par prise physique manette
  (A/L2 ou stick), journalisé.
- **Limites PROVISOIRES** : clamp vx ±0.5 m/s, wz ±0.8 rad/s (config
  `cmd_bridge`, marquées provisional — `max_cmd` du YAML est l'échelle du
  joystick manuel, pas une limite physique ; aucune caractérisation n'a encore
  été faite). Clamps comptabilisés et publiés dans le statut.
- Concurrence : callback ROS = mailbox uniquement ; thread ROS séparé
  (executor `SingleThreaded`, spin 50 ms) ; aucune opération bloquante dans la
  boucle 500 Hz ; aucun rendu dans le callback ; MjData jamais partagé.
- Statut observable : `/g1_pipeline/cmd_status` (JSON, 5 Hz) — mode, watchdog,
  dernière commande, âge, compteurs, limites.

Configuration : bloc `cmd_bridge` de `integration/config/integrated_session.yaml`
(topics, watchdog, settle, limites provisoires). Pont OFF par défaut
(`PAD_CMD_BRIDGE=1` pour l'activer) ; démarrage possible sans manette
(`PAD_ALLOW_NO_PAD=1`), sans Leap/webcam/XR.

## 6. États STAND/WALK (Phase 3) — transitions documentées

États réels observés (mesures investigation + M4) :

| Transition | Mécanisme | État M4 |
|---|---|---|
| STAND → WALK | seuil 1e-3 sur |vx| ou |wz| (`rpl_lane.py:181-192`), verrou unidirectionnel : `stand_command` ne revient jamais à 0 tout seul | **inchangé (upstream)** — défaut documenté |
| Frein → commande | frein de station (défaut ON) injecte des corrections PD (±0.15/0.20) ; déclenche WALK fantôme dès t=0.02 s ; sa composante vy est ignorée par la lane | inchangé en mode manuel |
| WALK → STAND (autonome) | **nouveau** : watchdog expiré → cible 0, puis `stand=0` explicite passé à `rpl_lane.step()` après `stand_settle_s` | implémenté + validé (B7/B8) |
| STANCE → WALK (autonome) | reprise : nouvelle commande non nulle → auto-walk (`stand_command` 0→1) | implémenté + validé (B8) |
| Autonome → manuel | topic de mode ou manette ; le frein reprend son rôle naturellement | implémenté + validé (B9) |

Décision : la correction du verrou interne de `rpl_lane` (hystérésis
bidirectionnelle, seuil 1e-3) **n'est pas faite** — elle exige la
caractérisation de la politique (essais avant/arrière/rotation/arrêt prévus
M5a, cf. Mission corrective 2 §1). Le contournement côté M4 (stance explicite
via le paramètre `stand` existant de `RplLane.step`) est sûr et validé :
il ne modifie pas `rpl_lane.py` et ne prétend pas que `cmd_vel=0` certifie
un STAND stabilisé. Mesure B7 : après stance forcée, déplacement 0.000 m sur
1.0 s, vitesse résiduelle 0.040 m/s (transitoire d'établissement exclu).

## 7. Tests d'intégration M4.1 (`integration/ros2/test_m4_cmd.py`) — 28/28 PASS

Partie A (unitaire, mailbox sans simulation) : mode manual par défaut, commande
ignorée hors mode autonome, mailbox vidée au changement de mode, acceptation
vx/wz, rejet vy, clamp traçable, watchdog expiré (temps mural), NaN ignoré,
mode inconnu rejeté.

Partie B (session réelle headless, temps réel, 28 s sim) :

| Test | Résultat mesuré |
|---|---|
| B0 statut du pont reçu | oui (5 Hz) |
| B1 phase initiale manual | oui |
| B2 commandes nulles autonomes immobiles | dx = 0.011 m |
| B3 marche avant 0.2 m/s | dx = 0.487 m / 4 s, z_min 0.752 |
| B4 arrêt (cmd nulles) | v = 0.045 m/s |
| B5 rotation wz=0.3 | Δyaw = 0.741 rad / 3 s |
| B6 rejet latéral | compteur +9, déplacement latéral 0.008 m |
| B7 watchdog + stance forcée | déplacement 0.000 m / 1 s, v résiduelle 0.040 |
| B8 reprise après watchdog | stand_command → 1.0, marche repart |
| B9 retour manuel | commandes autonomes ignorées (+9 rejets) |
| B10 | aucune chute sur la session (z_min 0.733) |

Régression M3 : `test_m3_verify.py` — **29/29 PASS** (/clock, /joint_states,
/tf chaîne complète ±1 mm, /imu/data acc=9.810, RGB 1280×720 rgb8, depth
848×480 32FC1 100 % valide, reprojection sol z≈0, CameraInfo fx exacts,
frames optiques corrects) — exécuté après les modifications M4.

## 8. Consommation / performance

- Gate headless : RTF ≈ 3.4 (inchangé vs investigation) ; boucle physique non
  dégradée par le pont (callback mailbox uniquement).
- Test d'intégration temps réel : RTF ≈ 1.0 (pacing), 14 Go machine hôte,
  conteneur limité à 5 Go — aucun OOM observé.
- Aucune fréquence caméra modifiée (le pont de commande ne rend rien).

## 9. Limites connues et risques

1. **Verrou STAND→WALK unidirectionnel toujours présent dans `rpl_lane`** :
   en mode manuel, le frein maintient un WALK fantôme permanent (comportement
   upstream, stable au spawn mais conceptuellement faux). Correction → M5a
   après caractérisation.
2. **Limites de commande PROVISOIRES** (0.5 m/s / 0.8 rad/s) : hypothèses
   conservatrices, pas des limites physiques mesurées. Caractérisation → M5a.
3. **Rotation sur place** : wz=0.3 a produit 0.74 rad en 3 s (le robot tourne),
   mais les capacités réelles de rotation sur place de la politique ne sont
   pas caractérisées (mission corrective 2 : ne pas présumer (vx=0, wz≠0)
   réalisable). → M5a.
4. Le pont M4 et le pont M3 peuvent coexister (rclpy partagé, ordre
   d'arrêt m4→m3 blindé) mais la coexistence complète n'a été testée que
   indirectement (m4_stab_sim avec bridge seul ; test B sans pont M3).
5. Le mode 43 DOF est validé au niveau mapping (têtes de série) mais la
   stabilité 180 s n'a été mesurée qu'en 29 DOF (scène de référence).
6. Le watchgod autonome ne certifie pas une posture STAND « certifiée » au
   sens du protocole M5a (appuis croisés mjData.contact/efc_force) — la
   stance forcée est un arrêt explicite, pas une certification d'appuis.

## 10. Recommandations M5a

1. Corriger le verrou STAND/WALK de `rpl_lane` : hystérésis bidirectionnelle
   (entrée WALK si cmd soutenue > T1 ; retour STAND si cmd ≈ 0 > T2), en
   s'appuyant sur la certification d'appuis (force sensors × mjData.contact).
2. Caractériser les limites réelles : essais avant/arrière/rotation/virages/
   arrêt/redémarrage à plusieurs consignes ; remplacer les limites
   PROVISOIRES du bloc `cmd_bridge` par des valeurs mesurées.
3. Réutiliser `m4_stab_sim.py` + `test_m4_cmd.py` comme harnais de
   caractérisation (CSV déjà orientés : cible/cmd/état/watchdog).

## 11. Fichiers modifiés

| Fichier | Changement |
|---|---|
| `deploy/deploy_mujoco/rpl_actuators.py` | nouveau — mapping validé |
| `deploy/deploy_mujoco/run_sim.py` | mapping par nom tout format rpl ; hook PAD_CMD_BRIDGE |
| `deploy/deploy_mujoco/controllers/locomotion.py` | `_manual_input_step` (verbatim), `_autonomous_tick`, `set_autonomous_source`, stance forcée |
| `integration/ros2/m4_cmd_bridge.py` | nouveau — pont de commande |
| `integration/ros2/m4_stab_sim.py` | nouveau — harnais headless (gate + tests) |
| `integration/ros2/test_m4_mapping.py` | nouveau — 34 tests |
| `integration/ros2/test_m4_cmd.py` | nouveau — 28 tests |
| `integration/ros2/m3_bridge.py` | close() blindé |
| `integration/config/integrated_session.yaml` | bloc `cmd_bridge` |
| `docs/M4_ACTUATOR_REFERENCE.md` | référence mesurée des indices |
| `integration/results/m4_gate/` | CSV/JSON preuves |

## 12. Commits

1. `3796681` — M4.0 : mapping actionneurs par nom validé (base libre protégée)
2. `6840b83` — M4.0 : gate stabilité 180 s + 5×30 s
3. `b2e9191` — M4.1 : pont de commande ROS 2 (mailbox, arbitrage, watchdog)
4. (voir git log — tests + documentation)

Aucun push. main, dev/manipulation, dev/mujoco : intacts.
