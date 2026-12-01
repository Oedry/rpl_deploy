# REPORT_LATERAL — Les pas de côté (vy) sont-ils possibles avec les modèles installés ?

Date : 2026-11-30 — branche `dev/mujoco`

## 1. Question

Le modèle actuellement utilisé pour les déplacements est le **RPL student Amazon**
(`deploy/deploy_mujoco/policies/rpl_holosoma_model_19999.onnx`, lane `rpl` de
`run_sim.py`). Dans cette lane, `vy` est forcé à 0 (`rpl_lane.py:200` :
`lin = [[vx*s, 0.0]]`) car la config note « vy jamais entraîné -> 0 »
(`configs/rpl_lane.yaml`). Objectif : tester si un des modèles **déjà installés**
permet des pas de côté stables, et sinon le **motion.pt de base**
(`deploy/pre_train/g1/motion.pt`).

## 2. Protocole de test (100 % additif)

- Script : `deploy/deploy_mujoco/dev/test_lateral_headless.py` (nouveau, aucun fichier
  de production modifié). Boucle MuJoCo headless 500 Hz × décimation 10 = policy 50 Hz,
  PD identique au harness de prod, spawn au sol z=0.78 (contact semelles).
- Séquence : stance 3 s → **vy = +0.30 m/s** 5 s → stance 2 s → **vy = −0.30** 5 s →
  stance 3 s, rampe vy 1.5 m/s² (comme la manette de prod).
- Métriques : déplacement latéral monde ΔY par phase, vitesse latérale corps `vy_body`,
  z min, |roll|/|pitch| max, chute (z<0.30 ou |roll|>0.8 ou |pitch|>0.8).
- Verdict : `CHUTE` | `LATERAL_OK` (|ΔY| ≥ 0.25 m sans chute) | `STABLE_SANS_LATERAL`.
- Logs CSV + résumé JSON archivés dans `integration/results/lateral/`.
- Pour la lane RPL, `vy` est injecté directement dans `command_lin_vel` (obs[34:36])
  via une sous-classe de test, avec `stand=1` forcé (sinon l'auto-walk ne s'enclenche
  pas sur vy seul) — mesure de la réaction **hors distribution** du modèle.
- Lane stair testée avec sa vraie caméra `front_depth` (contrat PORT_CONTRACT.md:119,
  ajoutée dans `scene/_tmp_g1_29dof_frontdepth.xml` + scène plate
  `scene/_tmp_flat_frontdepth.xml`), `action_scale=0.25`, spawn z=0.78, G1_HOME.

## 3. Résultats (vy = ±0.30 m/s, 18 s de sim par modèle)

| Modèle | Contrat | Stance | vy+ | vy− | Verdict |
|---|---|---|---|---|---|
| `rpl_holosoma_model_19999.onnx` (Amazon student, **actuel**) | RPL ONNX [1,5761]+[1,575]→[1,29] | stable (zmin 0.716) | ΔY=+0.00 m, vy_body≈0 | ΔY=−0.07 m | **STABLE_SANS_LATERAL** — vy ignoré |
| `rpl_original_model_19999.onnx` (teacher) | idem | stable (zmin 0.722) | ΔY=+0.11 m | ΔY=−0.07 m | **STABLE_SANS_LATERAL** — vy ignoré |
| `g1_stair_policy.onnx` (mjlab stair) | ONNX obs 96 + depth 48×64 récurrent → 29 | stable (z≈0.78) | chute à t=3.7 s (roll 0.81) dès vy≥0.15 | — | **CHUTE en latéral** |
| `pre_train/g1/motion.pt` (**motion.pt de base**, deploy_real) | TorchScript LSTM obs 47 → 12 dof jambes | **chute à ~1.6–1.9 s même à vy=0** (pitch +0.4 dès t=1 s) | — | — | **CHUTE (instable en sim)** |

Détail : le stair tient le stance 3 s mais tombe dès qu'on pousse vy (0.15, 0.20 ou
0.30 m/s : roll > 0.8 en < 1 s) — il n'a pas été entraîné au latéral. Le motion.pt
est le **seul modèle entraîné avec vy** (`deploy_real/configs/g1.yaml` :
`max_cmd: [0.8, 0.5, 1.57]`, `cmd_scale: [2.0, 2.0, 0.25]`), mais dans cette sim
MuJoCo il diverge dès la stance (LSTM, action oscillante, chute en ~1.6 s) — il est
calibré pour le robot réel (`deploy_real.py`), pas pour cette scène sim.

## 4. Conclusion

**Aucun des modèles actuellement installés ne permet de pas de côté stables en
simulation MuJoCo.**

- Les deux modèles RPL (Amazon) restent stables mais **ignorent complètement vy**
  (vy jamais dans leur distribution d'entraînement — confirmé ici hors distribution).
- Le stair policy chute dès qu'on commande du latéral.
- Le motion.pt de base, seul modèle entraîné avec vy, est **instable en sim**
  (chute en stance) — à réserver au déploiement robot réel où il est le modèle de
  prod (`deploy_real/configs/g1.yaml`).

## 5. Pistes pour la suite (lane « side » dédiée)

1. **motion.pt en lane side sur le robot réel** : seul candidat entraîné avec vy
   (max 0.5 m/s). À valider sur le G1 réel via `deploy_real` avant toute intégration.
2. **Entraîner un modèle latéral dédié** (RPL ou rsl_rl) avec `lin_vel_y` dans les
   command ranges, puis l'embarquer comme policy « side » uniquement.
3. Ne **pas** forcer vy dans le RPL student : stable mais sans effet (ΔY ≈ 0).

Le harnais de test reste disponible :
`PYTHONPATH=../.. ~/unitree_env/bin/python deploy/deploy_mujoco/dev/test_lateral_headless.py --model all`

---

## 6. Implémentation retenue (2026-11-30, màj) : lane « side » = OpenHomie

**Remplacé le 01/12** : la lane side n'est plus motion.pt + stabilisateur de
bassin, mais **OpenHomie** (`policies/homie_deploy_g1_27dof.onnx`, retrouvé dans
git commit `7a7b8d9` avec `homie_lane.py` + `configs/homie_lane_43dof.yaml`),
meilleur modèle pour le latéral sur la scène 43 dof (§7). Fichiers remis en
place : `deploy/deploy_mujoco/homie_lane.py`, `configs/homie_lane_43dof.yaml`,
`policies/homie_deploy_g1_27dof.onnx` (+ falcon_*.onnx). `side_lane.py`
(motion.pt) et le stabilisateur de bassin (run_sim ctrl[0:6]) sont **supprimés**.

### Câblage (garde-fous de commutation RPL ↔ Homie, dans `controllers/locomotion.py`)

- **Hystérésis** : activation si `|vy| > side_vy_min` (0.08), maintien
  `side_hold_s` (0.4 s) après retour de vy sous le seuil → anti-pompage + amorti
  du pas latéral.
- **Blend** `side_blend_s` (0.4 s) des **cibles articulaires** (RPL↔Homie) et des
  **gains PD** (`loco.kps_kds()` appliqué par run_sim à chaque pas physique,
  RPL ↔ HOMIE_KP29/KD29).
- **reset_history()** des 6×76 obs Homie à l'activation.
- **Verrouillage bras** : pas d'activation si `manip_lock` ; en mode side, Homie
  met les 17 DDL hauts à 0 = posture neutre sûre.
- **Watchdog conservé** : z < 0.66 ou |roll|/|pitch| > 0.35 → vy coupé, retour RPL.
- Config : `side_policy_path` → homie onnx, `side_vy_min/hold_s/blend_s`,
  `side_watchdog_z/rp`, `side_cmd_scale [2,2,0.25]`, `side_*_height` 0.74/0.60/0.74,
  `max_cmd: [1.0, **0.4**, 1.0]` (plafond sûr, voir ci-dessous). D-pad G/D = ±0.4.

### Validation headless avec garde-fous (`dev/test_side_lane_headless.py`, scène 43 dof)

Séquence RPL stance 3 s → side vy 3–5 s → RPL 3 s → side vy opposé → RPL 3 s :

| vy | \|Δy\| droite | \|Δy\| gauche | zmin | \|r/p\|max | chute | watchdog |
|---|---|---|---|---|---|---|
| 0.30 | 0.55 m / 3 s | 0.49 m / 3 s | 0.651 | 0.20 | **non** | oui (fin de phase), retour RPL OK |
| 0.40 | 1.00 m / 3 s (0.99 m / 5 s) | 0.93 m / 3 s (0.75 m / 5 s) | 0.638 | 0.32 | **non** | idem |
| 0.50 | 1.15 m puis **CHUTE** à t=9.6 s (pitch 0.86) | — | 0.528 | 0.86 | **oui** | ⚠️ plafond 0.5 dangereux avec watchdog |

→ **plafond vy bridé à 0.4 m/s** (`max_cmd[1]`, D-pad ±0.4). Logs :
`integration/results/lateral/side_homie_gardefous_vy{030,040,040_5s}.csv` et
`side_homie_vy050_CHUTE.csv` (contre-exemple).

Commande : `PYTHONPATH=../.. ~/unitree_env/bin/python deploy/deploy_mujoco/dev/test_side_lane_headless.py --vy 0.40`

---

## 6b. Ancienne implémentation (motion.pt + stabilisateur) — remplacée

Lane « side » hybride RPL + motion.pt

Décision : **motion.pt embarqué comme lane « side » dédiée, UNIQUEMENT pour les
pas de côté droite/gauche** ; le RPL Amazon reste le modèle principal pour
stance / vx / wz. Comme le motion.pt seul ne tient pas en sim sur ce robot
(mismatch physique XML local vs G1 officiel d'entraînement, cf. §3), la lane side
est **protégée par un watchdog anti-chute** qui rend la main au RPL.

### Fichiers

- `deploy/deploy_mujoco/side_lane.py` (nouveau) : `SideLane` — motion.pt
  (TorchScript LSTM, obs 47 → 12 dof jambes), contrat identique à
  `controllers/locomotion.py` lane motion ; watchdog `check_watchdog()` ;
  **stabilisateur de bassin** `base_stabilizer()` (PD roll/pitch → torques
  freebase tx/ty, cf. ci-dessous).
- `deploy/deploy_mujoco/controllers/locomotion.py` : si la config définit
  `side_policy_path` et `|cmd vy| > side_vy_min` (0.05) → `side_lane.step()`
  + `side_active=True` ; si watchdog (z < 0.66 ou |roll|/|pitch| > 0.35) → vy
  coupé (`cmd[1]=target_cmd[1]=0`) et retour immédiat lane RPL.
  `base_stabilizer(d)` exposé pour run_sim. Inactif en mode manipulation /
  stance forcée / autonome (vy=0).
- `deploy/deploy_mujoco/run_sim.py` : à chaque pas physique, `d.ctrl[0:6] =
  loco.base_stabilizer(d)` — torques freebase actifs UNIQUEMENT en mode side
  (sinon zeros : base libre non motorisée, comme en prod RPL).
- `configs/rpl_lane.yaml` / `rpl_lane_43dof.yaml` : `side_policy_path`,
  `side_vy_min: 0.05`, `side_watchdog_z: 0.66`, `side_watchdog_rp: 0.35`,
  `side_cmd_scale: [2,2,0.25]`, **`side_base_kp: 500`, `side_base_kd: 40`**,
  et `max_cmd: [1.0, 0.5, 1.0]` (vy autorisé, plafond 0.5 m/s).
- Manette : stick gauche latéral (lx) ou D-pad gauche/droite → vy ±0.4.

### Pourquoi le stabilisateur de bassin (point clé stabilité)

Le motion.pt ne tient pas droit seul sur ce robot sim (mismatch physique XML
local vs G1 officiel — §3) : à chaque pas de côté le pelvis partait en
roll/pitch (~0.35 rad) jusqu'à la chute. En mode side, un **PD sur le freebase**
(`side_base_kp/kd`, appliqué à 500 Hz sur les 6 moteurs factices fx..tz du XML,
`ctrl[0:6]`) maintient le pelvis droit. C'est **sim-only** (pas de moteur de
bassin sur le G1 réel) — d'où le watchdog qui reste en filet de sécurité.

### Validation headless (scène 43 dof de prod, `dev/test_side_lane_headless.py`)

Séquence RPL stance 3 s → side vy 3 s → RPL 3 s → side vy opposé 3 s → RPL 3 s,
avec stabilisateur kp=500/kd=40 (config de prod) :

| vy | \|ΔY\| droite | \|ΔY\| gauche | \|roll/pitch\|max | chute | watchdog |
|---|---|---|---|---|---|
| 0.30 m/s | **0.675 m** | **0.599 m** | **0.098 rad (~5.6°)** | non (zmin 0.716) | 0 |
| 0.50 m/s (plafond) | **1.082 m** | **1.008 m** | **0.098 rad** | non (zmin 0.716) | 0 |

Le robot **reste droit pendant le pas de côté** et le RPL reprend stable après
(z retour 0.744). Logs : `integration/results/lateral/side_lane_validation_vy030.csv`
et `_vy050.csv`. Commande :
`PYTHONPATH=../.. ~/unitree_env/bin/python deploy/deploy_mujoco/dev/test_side_lane_headless.py --vy 0.30`

### Limites connues

- Stabilisateur de bassin = **sim uniquement** (moteurs factices du freebase).
  Sur le G1 réel il n'y a pas de torque de bassin : la lane side y reposera sur
  le watchdog + le motion.pt (calibré réel) — à valider sur le robot.
- Seul un obstacle peut provoquer une chute (le gardien caméra reste actif
  côté RPL ; le watchdog coupe vy dès que le bassin s'incline).

---

## 7. Retrouvé dans l'historique : la « vraie » translation latérale était sur le 12 dof officiel

L'ancienne config `deploy/deploy_mujoco/configs/g1.yaml` (supprimée, retrouvée
dans git, commit `a7b4925`) faisait tourner **motion.pt sur
`resources/robots/g1_description/scene.xml` = `g1_12dof.xml`** : robot G1 **12 dof,
sans bras ni taille** (`max_cmd: [1.0, 0.5, 1.57]`, vy autorisé). C'est de là que
vient le souvenir d'une translation latérale performante.

Re-validé headless sur ce XML officiel (récupéré de git dans
`resources/robots/g1_description/`, scène plate `_scene_12dof.xml`, spawn z=0.793
joints à 0 comme `deploy_mujoco.py` upstream) — `test_lateral_headless.py
--model motion --scene .../_scene_12dof.xml --spawn-z 0.793`, **sans stabilisateur
ni watchdog** :

| vy | ΔY droite | ΔY gauche | zmin | \|roll/pitch\|max | chute |
|---|---|---|---|---|---|
| 0.30 | +0.44 m / 5 s | −0.67 m / 5 s | 0.772 | 0.067 | non |
| 0.50 | +0.79 m / 5 s | −1.05 m / 5 s | 0.770 | 0.071 | non |

Logs : `integration/results/lateral/lateral_motion_12dof_officiel_vy030.csv` et
`_vy050.csv`. Verdict **LATERAL_OK**.

**Pourquoi ça ne marche pas sur le robot actuel (29/43 dof)** : le motion.pt ne
contrôle que les 12 jambes ; avec un torse + bras (masse, CoM haut) tenus en PD,
la boucle diverge en sim (chute ~1.5 s en stance, testé sur XML humanoidverse
local ET sur `g1_29dof.xml` officiel). Seul le 12 dof officiel (sans bras) est dans
sa distribution.

**Conséquence pour la prod (43 dof)** : la lane side + stabilisateur de bassin
(§6) reste la solution : stable (0 chute, < 6° d'inclinaison) mais ~0.2–0.4 m/s
avec oscillations de gait. Pour retrouver la perf du 12 dof sur le 43 dof, il
faudrait entraîner un modèle latéral sur ce robot (rsl_rl avec `lin_vel_y` dans
les command ranges).
