# CONTEXT_PAS_DE_COTE — Pas de côté (vy latéral) pour le G1 en sim MuJoCo

Date : 2026-12-02 — branche `dev/pas-de-cote` (base `dev/mujoco`)

## 1. Problème initial

Le modèle de déplacement actuel est le **RPL student Amazon**
(`deploy/deploy_mujoco/policies/rpl_holosoma_model_19999.onnx`, lane `rpl` de
`run_sim.py`). Dans cette lane, `vy` est forcé à 0 (`rpl_lane.py:200`) : le RPL
n'a **jamais été entraîné avec vy** → aucun pas de côté possible.

## 2. Quels modèles installés savent faire du latéral ? (tests headless)

Harnais : `deploy/deploy_mujoco/dev/test_lateral_headless.py` — sim MuJoCo headless
500 Hz × décimation 10 (policy 50 Hz), séquence stance 3 s → vy=+0.30 5 s → stance →
vy=−0.30 5 s → stance, métriques ΔY / vy_body / zmin / |roll/pitch| / chute.
Logs : `integration/results/lateral/`. Rapport détaillé : `REPORT_LATERAL.md`.

| Modèle | Résultat |
|---|---|
| `rpl_holosoma_model_19999.onnx` (actuel) | stable mais **ignore vy** (ΔY≈0) |
| `rpl_original_model_19999.onnx` (teacher) | idem |
| `g1_stair_policy.onnx` | stance OK, **chute dès vy≥0.15** |
| `pre_train/g1/motion.pt` (base, 12 dof) | **chute en stance (~1.6 s)** sur robot 29/43 dof ; OK uniquement sur XML officiel 12 dof (`resources/robots/g1_description/g1_12dof.xml`, retrouvé dans git `a7b4925`) : LATERAL_OK, vy=0.5 → ~1 m/5 s |
| `falcon_g1_29dof.onnx` (git `7a7b8d9`) | contrat `actor_obs` 575 = famille teacher → vy ignoré |
| **`homie_deploy_g1_27dof.onnx` (OpenHomie, git `7a7b8d9`)** | **LATERAL_OK natif** : vy=0.3 → +1.20 m/5 s, vy=0.5 → **+1.86 m/5 s**, stance 29 s stable, 0 chute, sur scène 43 dof de prod |

→ **Décision : OpenHomie comme lane « side » dédiée** (vy uniquement), RPL pour
le reste. Fichiers remis en place depuis git : `homie_lane.py`,
`configs/homie_lane_43dof.yaml`, `policies/homie_deploy_g1_27dof.onnx`.

## 3. Implémentation (lane side OpenHomie)

- `controllers/locomotion.py` : charge `HomieLane` si `side_policy_path` défini.
  Garde-fous de commutation RPL↔Homie :
  - **hystérésis** : activation si `|vy| > side_vy_min` (0.08), maintien
    `side_hold_s` (0.4 s) après retour sous le seuil (anti-pompage) ;
  - **blend** `side_blend_s` (0.4 s) des cibles articulaires ET des gains PD
    (`loco.kps_kds()`, appliqué par `run_sim.py` à chaque pas physique) ;
  - `reset_history()` des 6×76 obs Homie à l'activation ;
  - **pas de combiné vx+vy** (`side_vx_max: 0.15`, testé instable) ;
  - pas d'activation si `manip_lock` (bras) ; en mode side les 17 DDL hauts = 0 ;
  - **watchdog** : z < 0.66 ou |roll|/|pitch| > 0.35 → vy coupé, retour RPL ;
  - **garde NaN** sur cmd/target_cmd (le frein aurait propagé NaN sinon).
- `run_sim.py` : gains PD via `loco.kps_kds()` ; **`--no-view`** ajouté (la fenêtre
  viewer MuJoCo s'ouvre par défaut, c'est la vue live).
- `dev/deploy_mujoco_pad.py` (simulateur de manette) : même dispatch side câblé.
- Configs `rpl_lane.yaml` / `rpl_lane_43dof.yaml` : `side_policy_path` → homie onnx,
  `side_vy_min: 0.08`, `side_vx_max: 0.15`, `side_hold_s/blend_s: 0.4`,
  `side_watchdog_z/rp: 0.66/0.35`, `side_cmd_scale: [2,2,0.25]`,
  `side_*_height: 0.74/0.60/0.74`, `max_cmd: [1.0, 0.4, 1.0]` (**plafond vy 0.4**,
  0.5 chute) ; D-pad G/D = ±0.4 m/s.
- Supprimé : ancienne lane `side_lane.py` (motion.pt) + stabilisateur de bassin.

## 4. Validation headless (scène 43 dof de prod, 40 kg avec mains Dex3)

- `dev/test_side_lane_headless.py` (garde-fous prod) : vy=0.30 → 0.55/0.49 m/3 s ;
  vy=0.40 → **~1.0 m/3 s et 5 s**, 0 chute ; vy=0.50 → **CHUTE** (contre-exemple
  archivé). Logs `integration/results/lateral/side_homie_gardefous_*.csv`.
- `dev/test_all_moves_headless.py` — **tous les mouvements en manette virtuelle**
  injectée dans le vrai `LocomotionController` : stance, avancer **+1.01 m**,
  reculer, tourner G/D (±1.2–1.5 rad), pas de côté **+1.22 / −1.27 m**, diagonale,
  rot+lat, stance → **10/10 OK, 0 chute** (zmin 0.532, |r/p|max 0.618 < 0.8).
  Log `integration/results/lateral/all_moves_headless.csv`, **vidéo
  `integration/results/lateral/all_moves.mp4`** (137 frames).

## 5. Commandes

```bash
# live (fenêtre MuJoCo ouverte par défaut) :
cd deploy/deploy_mujoco
PYTHONPATH=../.. OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 \
  python run_sim.py configs/rpl_lane_43dof.yaml --only locomotion
# headless sans fenêtre : ajouter --no-view
# manette /dev/input/js* : stick G = vx/vy, D-pad G/D = pas de côté ±0.4, stick D = yaw

# tests headless :
cd deploy/deploy_mujoco/dev
PYTHONPATH=../.. PAD_ALLOW_NO_PAD=1 SDL_VIDEODRIVER=dummy \
  ~/unitree_env/bin/python test_all_moves_headless.py --render-dir /tmp/f --video /tmp/all.mp4
PYTHONPATH=../.. ~/unitree_env/bin/python test_side_lane_headless.py --vy 0.40
PYTHONPATH=../.. ~/unitree_env/bin/python test_lateral_headless.py --model all
```

## 6. Limites connues

- Plafond vy = **0.4 m/s** (0.5 chute en sim avec watchdog). Latéral ~0.33 m/s effectif.
- Pas de combiné vx+vy (bloqué, `side_vx_max`) ; rotation+vy OK.
- OpenHomie ne contrôle que les 12 jambes → bras forcés en posture neutre (0) en
  mode side ; pas de mode manipulation simultané.
- Sur le G1 réel : OpenHomie est un modèle Unitree officiel (deploy_real) — à
  valider sur le robot (pas de stabilisateur de bassin là-bas, le watchdog suffit).
