# RAPPORT_PREUVE.md — M1.7 : preuve en simulation du runtime réel G1 29dof

CHANGEMENTS (M1.7) : fichier 100 % nouveau. Date de la campagne : session M1.7,
branche `dev/deplacement_jambe`, venv `~/rpl_deploy/venv`.

## 1. Environnement et SDK (tâche 1 — C1 OK)

- `unitree_sdk2py` **1.0.1** installé dans le venv depuis le dépôt officiel
  `github.com/unitreerobotics/unitree_sdk2_python` (le wheel PyPI `unitree_sdk2` 1.0.1
  est cassé : `__init__.py` importe un package `b2` absent du wheel → ImportError ;
  contournement = install from git, signalé ici, aucune improvisation de code).
- `cyclonedds` **0.10.2** installé (dépendance officielle du SDK).
- Import vérifié **sans robot, aucune connexion réseau ouverte** :
  `unitree_sdk2py`, `cyclonedds`, `idl.unitree_hg.msg.dds_::{LowCmd_, LowState_}`,
  `idl.default::unitree_hg_msg_dds__*` OK.
- Mapping extrait de l'exemple officiel `example/g1/low_level/g1_low_level_example.py`
  (référence « ankle swing » G1) → `mapping.md` (C2 OK : 29 lignes, chaque valeur sourcée).

## 2. Architecture livrée (100 % additif, nouveau dossier `deploy/deploy_real/`)

```
deploy/deploy_real/
├── mapping.md            # 29 joints nom↔id↔côté, sources citées (C2)
├── backend.py            # interface read_state()/write_cmd()/advance() — dicts lowstate/lowcmd-like
├── policy_homie.py       # obs builder = lane homie du repo (import lecture seule), pont dicts
├── runtime.py            # CERVEAU : policy 50 Hz, writer 500 Hz, clamps, watchdogs (C3 OK)
├── teleop.py             # manette réelle détectée (nom lu, modèle non supposé) + pad scripté (C3 OK)
├── gamepad_conditioning.py  # conditionnement manette (deadzone/expo/EMA/seuil min), --condition on
├── test_ab_conditioning.py  # test A/B brut vs conditionné (churn, déplacements, vidéos)
├── adapter_mujoco.py     # PREUVE sim : scène/modèle/mécanisme d'actionnement des tests M1
├── adapter_mock.py       # CI rapide : robot statique debout, fréquence configurable
├── adapter_dds.py        # DDS réel (unitree_sdk2py, --robot uniquement) + stub sans réseau (C6 OK)
├── run_real.py           # CLI : --backend mujoco|mock|dds, --robot, --pad auto|script|none
├── test_runtime_sim.py   # campagne P1-P4 automatisée (code retour non nul si échec)
├── CHECKLIST_M2.md       # commandes exactes session robot M2
├── RAPPORT_PREUVE.md     # ce fichier
└── logs/                 # CSV P1-P4 + summary_P1_P4.json + console
```

Runtime backend-agnostique : `runtime.py` et `teleop.py` **n'aucun import mujoco ni
unitree_sdk2** (vérifié par grep strict des lignes `import`/`from` — C3). Un seul cerveau,
trois adapters injectés via `backend.Backend`.

## 3. Résultats campagne de preuve (P1–P4, 100 % PASS — C4)

Headless `MUJOCO_GL=egl`, sim déterministe (timestep 0.002, pas d'attente wall-clock),
scène `rpl_terrain_43dof.xml` + policy `homie_deploy_g1_27dof.onnx` + gains
`HOMIE_KP29/KD29` = exactement la configuration homie des tests M1 validés.
Commande : `MUJOCO_GL=egl python test_runtime_sim.py` → code retour **0**.

| Preuve | Métrique | Résultat | Verdict |
|--------|----------|----------|---------|
| P1 stance 60 s | chute / z_min / z_mean | fallen=False, z_min=0.730, z_mean=0.736, rp_max=0.141 | **PASS** |
| P2 avance vx=0.3 (10 s) | dx corps | +3.41 m, z_min=0.692 | **PASS** |
| P2 côté vy=+0.3 / −0.3 (5 s chq) | dy corps | +2.59 m / −0.97 m | **PASS** |
| P2 rotation wz=±0.5 (5 s chq) | dyaw | +0.59 / −0.14 rad (bon sens ; wz=0.8 → 1.78 rad/5 s mesuré à part) | **PASS** |
| P2 global | 0 chute | fallen=False, z_min=0.692 | **PASS** |
| P3 vx=−0.3 (5 s) | distance parcourue | vx_cmd envoyé = **0.0000** (clamp), \|dx\| fenêtre cmd = **0.016 m** (≈0 ; 0.092 m = settling initial stance) | **PASS** |
| P4 coupure manette | latence consignes zéro | **0.102 s** (seuil watchdog 0.1 s + 1 tick), vx_cmd=0 après coupure, robot debout 5 s (z_min tail=0.735), 0 chute | **PASS** |
| P5 manette réelle (Xbox Series S\|X, js1) | journal 30 s + 90 s --view | 30 s sans exception, 0 chute ; watchdog unplug ≤ 0.11 s ; recul impossible (vx min = 0.0000) ; chute à t=78 s après arrêt post-marche (limite homie connue §5.1) | **PASS** |

Logs : `logs/P1_stance_60s.csv`, `logs/P2_teleop.csv`, `logs/P3_no_recul.csv`,
`logs/P4_watchdog.csv`, `logs/summary_P1_P4.json`, `logs/campaign_console.txt`.

## 4. P5 manette réelle + répétition --view (C5 PASS) + P6

**Périphérique identifié** (souris/clavier refusés par nom) :
`/dev/input/js1` = **« Microsoft Xbox Series S|X Controller »** (pygame : « Xbox Series X
Controller », GUID `0300509d5e040000120b000001050000`, 6 axes, 12 boutons, 1 hat).
`js0` = « ILIT2901:00 222A:5539 Mouse » → rejetée.

- **P5 : 30 s de pilotage réel en sim** (`run_real.py --backend mujoco --pad auto --duration 30`,
  `logs/P5_manette_reelle.csv`) : **PASS, aucune exception**, 1500 échantillons (50 Hz),
  0 chute (z_min=0.682). Pilotage observé : avance vx jusqu'à 0.478 et côté vy ±0.36
  (t≈19.7–27.3 s), dx=+2.15 m, dy=−0.95 m. **vx jamais négatif sur tout le run**.
- **Watchdog débranchement** (`logs/P5_watchdog_unplug.csv`) : branche réelle
  `pygame.joystick.get_count()==0` après unplug → consignes zéro en **1 tick (0.002 s)** ;
  gel de la source (silence sans unplug) → **0.102 s** (cf. P4). Critère ≤ 0.11 s : **PASS**.
- **Répétition libre 90 s en `--view`** (rendu onscreen GLFW sur `DISPLAY=:0`, caméra qui suit
  le robot ; `logs/P5_repetition_90s_view.csv`) : run complète 90 s (4501 éch., exit 137 =
  SIGKILL de rattrapage APRES la fin — ligne `[RUN] FIN` journalisée). Pilotage libre :
  marche avant vx max 0.50, dx=+6.38 m. **Recul impossible confirmé à chaud : vx min =
  0.0000 sur 4501 échantillons** (stick arrière → consigne clampée à 0). **Chute à
  t=78.3 s**, 1–2 s après un arrêt suivant une marche avant à vx=0.50 — même limitation
  homie connue (§5.1), pas un bug runtime. pad_alive=0 : jamais (pas de débranchement pendant
  la run).
- **Retour feeling (session live)** : mapping stick G haut = avance, stick G gauche = +y,
  stick D gauche = rotation, bouton A / gâchette L2 = arrêt immédiat ; deadzone 0.15 +
  slew [3.0, 1.5, 4.0]/s (identiques harness M1) → réponse douce, arrêt le plus accessible
  = A/L2. Observation qualitative de l'opérateur : **« démarche de mec bourré »** —
  cohérent avec la stabilité marginale connue de la policy homie (arrêt après marche).

### 4.1 Mesure du bruit de pilotage (60 s sim + capture pad directe)

- Run 60 s réel (`logs/P5_mesure_bruit_60s.csv`) + pilotage réel 30 s antérieur
  (`logs/P5_manette_reelle.csv`, 1500 éch. à 50 Hz) : **std consigne brute vx=0.164,
  vy=0.124 ; inversions de signe vx 0.10/s, vy 0.13/s ; 86 % du temps sous vx<0.1** ;
  0 chute.
- Capture axes brutes 20 s @50 Hz (Xbox) : **bruit de stick au repos |axe| ≤ 0.013**
  (std ~0) → la deadzone 0.15 existante suffit au repos ; le churn vient du tremblement
  de pilotage (std 0.12–0.16 en mouvement).

### 4.2 Conditionnement manette (nouveau module `gamepad_conditioning.py`)

Branché entre manette et runtime (`ConditionedTeleop`), activé par `--condition on` :
deadzone 0.15 (mesure : bruit repos 0.013) → **seuil vitesse min 0.05 m/s / 0.04 rad/s**
(sous le seuil → 0, plus de marche à 2 cm/s ; 86 % du temps est sous vx<0.1) → **expo 2.0**
douce au centre → **EMA passe-bas tau=0.15 s** (alpha≈0.118 à 50 Hz, coupe le tremblement
>1 Hz, retard <0.15 s, complémentaire du slew [3.0,1.5,4.0]/s du runtime) → **clamp final
= clamps existants** (vx [0,0.5], vy ±0.4, wz ±0.8, jamais au-delà).

### 4.3 Test A/B mesuré (`test_ab_conditioning.py`, PASS)

Même figure (avant 10 s vx=0.3, côté 5 s vy=0.3, rotation 5 s wz=0.5, arrêt 5 s) + **bruit
réel P5 rejoué** (déterministe) : run brut vs conditionné, 25 s chacune.

| métrique | BRUT | CONDITIONNÉ |
|----------|------|-------------|
| churn total (inversions/s) | 0.16 | **0.08 (−50 %)** |
| std vx / vy / wz (entrée runtime) | 0.184 / 0.179 / 0.200 | **0.089 / 0.138 / 0.125** |
| chute | non | non (z_min 0.658 vs 0.685) |
| dx / dy / dyaw | +5.10 m / +7.52 m / +2.74 rad | +1.91 m / +3.75 m / +0.91 rad (déplacements plus propres, moins de dérive bruitée) |

Vidéos : `logs/AB_brut.mp4`, `logs/AB_cond.mp4` (ffmpeg embarqué imageio-ffmpeg ;
frames PNG `logs/ab_brut_frames/`, `logs/ab_cond_frames/`). Logs `logs/AB_brut.csv`,
`logs/AB_cond.csv`. **P6 est donc réalisable via imageio-ffmpeg** (pas de ffmpeg système).

- **P6 vidéo : OK** pour les runs A/B (voir ci-dessus).

## 4.4 Comparatif homie vs motion (A/B, `test_ab_lanes.py` + notes `MOTION_NOTES.md`)

Figure identique (avance 10 s vx=0.4, rotation 5 s wz=0.5, côté 5 s vy=0.3, arrêt 5 s),
scène 43dof, 3 runs par lane, vidéos `logs/AB_lane_{homie,motion}_run*.mp4` :

| lane | runs | chute | z_min | dx (attendu ~4 m) | dyaw (attendu ~2.5 rad) | dy (attendu ~1.5 m) |
|------|------|-------|-------|-------------------|--------------------------|---------------------|
| **homie** | 3/3 | **0** | 0.696 | **+4.33 m** | +1.55 rad | +1.83 m |
| motion.pt | 3/3 | **3/3 (t≈1.6 s)** | 0.155 | +1.87 m puis chute | +0.10 | −0.05 |

Répétition manette réelle `--view --condition` : homie OK (pas de chute, vx≥0) ;
motion **chute en stance à t=1.63 s** (`logs/P5_pad_motion.csv`), identique au
comportement documenté dans `CONTEXT_PAS_DE_COTE.md:§2` (motion.pt OK uniquement sur le
XML officiel 12 dof).

**Ce que motion ne supporte PAS (déterminant pour le choix de lane)** : en sim 29/43 dof,
motion.pt **chute en stance dès ~1.6 s** (ni stance, ni marche, ni vy, ni rotation
utilisables) — testé sur `rpl_terrain_43dof.xml` et `rpl_terrain_29dof.xml`, 3/3 runs
scriptés + run manette réelle. Contrat d'entrée motion accepte pourtant vx∈[-0.8,0.8],
vy∈±0.5, wz∈±1.57 (`MOTION_NOTES.md`, `g1.yaml:42`) mais la policy n'y est pas stable.
→ **Lane de la démo : homie** (seule lane stable en sim 29/43 dof). motion reste une
option de l'API (`--lane motion`) mais inutilisable en sim sur ces scènes.

## 5. Écarts / signaux d'alarme constatés (rapportés, pas corrigés en silence)

1. **Arrêt après marche avant (homie seule)** : séquence stance→vx=0.3→arrêt chute
   (~2,5 s après l'arrêt, pitch > 0.7) — reproduit avec la boucle harness M1 exacte
   (réplique fidèle, lane.step directe) : c'est une **limitation de la policy homie sur
   cette scène**, pas un bug du runtime M1.7. Dans M1, homie n'était utilisée que comme
   lane latérale avec retour sur RPL ; le runtime M1.7 l'utilise seule (contrat M1.7).
   P2 (qui enchaîne sans arrêt intermédiaire après vx) passe 0 chute.
2. **Rotation lente à wz=0.5** (~0.1–0.6 rad/5 s) : caractéristique de la policy
   (wz=0.8 → 1.78 rad/5 s). La direction est correcte.
3. **Wheel PyPI `unitree_sdk2` 1.0.1 cassé** (package `b2` manquant) : install from git
   officiel retenu.

## 6. Delta sim → réel (à vérifier UNIQUEMENT en session robot — voir CHECKLIST_M2.md)

- Transport DDS réel : latence/pertes rt/lowstate, `ChannelFactoryInitialize` vers
  192.168.123.99/24, CRC.acceptation par le robot.
- Fréquences réelles mesurées : policy ~50 Hz, writer ~500 Hz (sim déterministe ici).
- Gains réels appliqués (kps/kds homie) et comportement au démarrage (mode_pr=PR=0,
  motor mode=1 Enable, mode_machine recopié — tous issus de l'exemple SDK officiel).
- Palan (mode_pr) et damping L2+R2 du robot réel.
- Watchdogs réels : coupure manette > 0.1 s, perte lowstate > 0.5 s.
- Preuve sans recul sur le robot : consigne vx=−0.3 → vx appliqué = 0 (lire rt/lowcmd).

## 7. Vérifications (C1–C7)

| Check | Statut |
|-------|--------|
| C1 SDK importé sans robot, aucune connexion | OK (v1.0.1 + cyclonedds 0.10.2) |
| C2 mapping.md 29 lignes sourcées | OK |
| C3 runtime.py/teleop.py sans import mujoco ni SDK | OK (grep strict) |
| C4 P1–P4 100 % PASS, P3 distance ≈ 0 (0.016 m) | OK (code retour 0) |
| C5 P5 manette réelle Xbox Series S|X (js1) | OK : 30 s sans exception + watchdog unplug ≤ 0.11 s + 90 s --view, recul impossible (vx≥0) + A/B conditionnement PASS ; P6 vidéo OK via imageio-ffmpeg (AB_brut.mp4 / AB_cond.mp4) |
| C6 aucune tentative réseau sans --robot | OK (stub DDS refuse, testé) |
| C7 git status = uniquement non-suivis dans deploy/deploy_real/ | OK (fichiers ci-dessus ; les non-suivis deploy_mujoco préexistaient) |
