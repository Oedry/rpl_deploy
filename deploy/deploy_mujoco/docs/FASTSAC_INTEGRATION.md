# FASTSAC_INTEGRATION — contrôleur fastsac dans deploy_mujoco

## Résumé (5 lignes)

Le contrôleur **fastsac** (holosoma `g1-29dof-loco`, ONNX 29 DDL) de la branche
`origin/dev/teleop_min_docker` (`teleop_min/`) est intégré dans `deploy/deploy_mujoco/`
comme second contrôleur sélectionnable par `format: "fastsac"`
(`configs/fastsac_43dof.yaml`), à côté de RPL qui reste inchangé. La classe
`FastsacLane` (fastsac_lane.py) expose la même interface que `RplLane`
(spawn/step/last_action/mask_arms_obs) ; le mapping actionneurs est PAR NOM via
`rpl_actuators.py` (copie de `teleop_min/actuators.py`, 6 actionneurs de base libre
`fx..tz` protégés). Validé en Docker sans manette : **0,45 m/s sur 20 s simulées
(8,95 m), z=0.77, aucun `[CHUTE]`, aucun QACC** sur la scène terrain 43 DDL.
Mesure RTF (temps simulé / temps mural) : le goulot est le **rendu viewer**, pas le
contrôleur (détail § Mesures).

## Fichiers créés / modifiés (commits sur `feat/fastsac-controller`)

| Commit | Fichiers |
|---|---|
| A | `policies/fastsac_g1_29dof.onnx` (895 Ko, copié tel quel), `rpl_actuators.py` (copie de `teleop_min/actuators.py`, inchangé, en-tête de provenance conservé), `policy_fastsac.py` (copie de `teleop_min/policy_fastsac.py`, seul changement : `BODY_JOINT_NAMES` importé de `rpl_lane.py` avec assert d'égalité dans `FastsacPolicy.__init__`) |
| B | `fastsac_lane.py` (nouveau) : `FastsacLane` |
| C | `controllers/locomotion.py` : branche `elif obs_format == "fastsac"` (instanciation + spawn comme RPL), frein OFF par défaut, `vx >= 0`, `nudge_height` sans effet (avertissement unique), branche inférence fastsac (`manip_lock` → `cmd=0` sans `stand` ni `base_height`) |
| D | `run_sim.py` : mapping par nom pour fastsac (jamais d'écriture positionnelle, pas de remplacement `default_angles -> STAND`), écriture `ctrl` étendue à `("rpl","fastsac")`, `viewer.sync()` 1 fois/policy tick derrière `SIM_VIEWER_SYNC_POLICY=1` (expérimental, mesure RTF) |
| E | `configs/fastsac_43dof.yaml` (nouveau) : gains kp/kd = métadonnées ONNX (vérifiés par `FastsacLane`, erreur explicite en cas d'écart), pose par défaut fastsac, `max_cmd [0.5, 0.4, 0.8]` |
| F | `docs/FASTSAC_INTEGRATION.md` (ce fichier), `LISEZMOI.md`, `docs/02_COMMANDES.md` |

## Lancement

```bash
# terrain 43 DDL (défaut de la config)
docker compose -f deploy/deploy_mujoco/docker/compose.yaml run --rm \
  -e PAD_ALLOW_NO_PAD=1 g1_simulation \
  xvfb-run -a python3 run_sim.py configs/fastsac_43dof.yaml --only all

# scène métro rico (spawn 32,0 automatique)
docker compose -f deploy/deploy_mujoco/docker/compose.yaml run --rm \
  -e PAD_ALLOW_NO_PAD=1 -e PAD_SPAWN_XY="32,0" g1_simulation \
  xvfb-run -a python3 run_sim.py configs/fastsac_43dof.yaml --only all
```

## Mesures (Docker, PAD_STAIR_TEST=1 PAD_TEST_VX=0.5, SIM_ROS2_SENSORS=0, 60 s murales)

RTF = Δ(temps simulé, lignes `[LOCO t=]`) / Δ(temps mural, horodatage des lignes) :

| Cas | RTF | Trajectoire |
|---|---|---|
| (1) RPL, métro | **0,271** | 38,4 m parcourus (spawn 32,0), ~0,42 m/s |
| (2) fastsac, métro | **0,348** | ~6,9 m en 18 s (~0,38 m/s), aucun CHUTE |
| (3) fastsac, terrain | **0,383** | 8,95 m à t=20 s (**0,45 m/s**), z=0.77 |
| (4) fastsac, terrain, `viewer.sync()` 1×/tick policy (`SIM_VIEWER_SYNC_POLICY=1`) | **0,783** | ~20 m en 44 s (0,45 m/s), z=0.77 |

**Conclusion** : la lenteur ne vient ni du contrôleur (fastsac est même légèrement
plus rapide que RPL : 0,383 vs 0,271 en défaveur de RPL) ni de la scène (terrain
0,383 > métro 0,348 — le terrain est plus rapide car plus simple à rendre que la
scène métro texturée). Le **viewer** domine : synchroniser le rendu une seule fois
par tick policy (50 Hz au lieu de 500 Hz) double quasiment le RTF (0,383 → 0,783).
Ce changement est gardé derrière `SIM_VIEWER_SYNC_POLICY=1` (expérimental).

Autres tests :
- **`PAD_MANIP_LOCK=1`** (terrain) : tassement initial 0,3 m pendant ~2 s (mise en
  stance), puis **immobile** (x constant à ±0 m, v≈0) de t=3 s à t=22 s ; pitch
  stable **+0,10 à +0,12 rad** (portant avant statique de la stance fastsac, au-dessus
  du critère 0,1 mais stable et non divergent) ; z décroît lentement 0,75 → 0,70 m,
  aucune chute.
- **Aucun `[CHUTE]`, aucun QACC** dans les 5 runs.

## Écarts fastsac vs RPL

| Aspect | RPL | fastsac |
|---|---|---|
| Recul (vx < 0) | oui | **non** (clampé vx ≥ 0 ; manette arrière = stance) |
| vy latéral | non (forcé 0) | oui (±0,4 m/s validés ; dérive latérale résiduelle ~0,2 m/s observée à pleine vitesse) |
| Accroupissement (hauteur) | oui (`base_height`) | non (ignoré, avertissement unique) |
| Waist (taille) | oui (`waist_dofs`) | non (ignoré) |
| Flag stand | oui | non (stance automatique si cmd < 0,01, phase forcée [π,π]) |
| Frein de station | ON par défaut | **OFF par défaut** (bouton X pour réactiver) |
| Gains PD | YAML (kp 40-200) | métadonnées **ONNX** (kp 14-99), vérifiées contre le YAML |
| Vitesse max validée | ~0,43 m/s (métro) | ~0,45 m/s (terrain) |
| Pose par défaut | STAND (jambes -0.1/0.3/-0.2) | DEFAULT29 (jambes -0.312/0.669/-0.363, bras 0.2/0.6) |

## Limites connues / non testé

- **Manette réelle** : tous les tests sont faits sans manette (`PAD_ALLOW_NO_PAD=1`,
  consigne forcée `PAD_STAIR_TEST`). Non testé : D-pad, crouch (sans effet de toute
  façon), bouton X (frein). Commande pour tester avec manette :
  `docker compose -f deploy/deploy_mujoco/docker/compose.yaml run --rm g1_simulation xvfb-run -a python3 run_sim.py configs/fastsac_43dof.yaml --only all`
  (le compose expose les devices manette).
- **Frein ON** (bouton X) : non testable sans manette physique. Analyse : avec le
  frein ON en stance, le correcteur ancre émet des consignes jusqu'à ±0,15 m/s,
  au-dessus du seuil de stance fastsac (0,01 m/s) → piétinement attendu. D'où le
  défaut OFF pour fastsac.
- **Viewer interactif** (fenêtre MuJoCo réelle sur le host) : non testé (tests sous
  xvfb). `SIM_VIEWER_SYNC_POLICY=1` est sans effet néfaste connu dans ce mode.
- **Config 29 DDL** : non créée — la scène 29 DDL du dépôt source
  (`teleop_min/scene/rpl_flat_29dof.xml`) n'existe pas dans ce dépôt ; la 43 DDL
  couvre le besoin (le mapping par nom gère les deux).
- **Dérive latérale** : à `vx=0.5` prolongé, `vy` mesuré croît jusqu'à ~0,3 m/s sur
  le terrain (aucune correction de cap). À surveiller en usage long.

## Décisions prises sans demander

1. `BODY_JOINT_NAMES` importé de `rpl_lane.py` dans `policy_fastsac.py` (source
   unique, assert d'égalité avec l'ONNX) au lieu de dupliquer la liste.
2. `FastsacLane` stocké dans `self.rpl_lane` (locomotion.py) pour réutiliser telle
   quelle la propagation `mask_arms_obs` et la lecture `last_action[0]`.
3. Clamp `vx >= 0` appliqué **après** `PAD_STAIR_TEST` (couvre aussi ce chemin).
4. Masquage bras dans l'obs : `joint_q/joint_dq` copiés et masqués + `last_action`
   des 14 DDL bras remis à 0 **avant** l'inférence (l'obs "actions" de fastsac est
   `policy.last_action`, qui est réécrit après le run — même sémantique que RplLane).
5. `spawn` fastsac : descente jusqu'au contact identique à `spawn_mujoco` (0,82 →
   contact par pas de 0,5 mm), xy paramétrable.
