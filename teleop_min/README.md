# teleop_min — téléopération G1 FastSAC (sim MuJoCo + réel DDS), dockerisée

Package minimal autonome (mission M-PACK v2), branche `dev/teleop_min_docker`.
Runner unique `run.py` pour les deux modes, policy FastSAC **100 % ONNX**
(onnxruntime — **aucun torch** dans le package), dockerisé selon le pattern
existant `deploy/deploy_mujoco/docker/` (base `ros:humble`, `network_mode: host`,
profil Fast DDS UDP-only monté, code en volume, `xvfb-run` par défaut).

## Contenu et provenance

Tous les fichiers portent leur provenance en en-tête (fichier source +
commit `c07d5fa` de `dev/deplacement_jambe`) :

| Fichier | Provenance |
|---|---|
| `policy_fastsac.py` | `deploy/deploy_real/policy_fastsac.py` — contrat ONNX 100 dims sourcé M-H, `default_dof_angles + clip(action,±100)×0.25`, kp/kd lus dans les métadonnées ONNX |
| `backend.py` / `runtime.py` | `deploy/deploy_real/` — interface backend-agnostique, writer 500 Hz, clamps `vx∈[0,0.5]`, `vy∈[-0.4,0.4]`, `wz∈[-0.8,0.8]` (pas de recul), watchdog manette 0.1 s |
| `adapter_mujoco.py` | `deploy/deploy_real/adapter_mujoco.py` — backend sim, scène sol plat embarquée (`scene/rpl_flat_43dof.xml` par défaut, `rpl_flat_29dof.xml` dispo via `--scene`) |
| `adapter_dds.py` | `deploy/deploy_real/adapter_dds.py` — backend réel SDK2 (import `unitree_sdk2py` local, `--robot` uniquement), voir `mapping.md` |
| `teleop.py`, `gamepad_conditioning.py` | `deploy/deploy_real/` — manette pygame + `--condition` |
| `gardien.py` | dérivé de `deploy/deploy_mujoco/controllers/locomotion.py` **sans torch**, OFF par défaut (`--gardian`) |
| `policies/fastsac_g1_29dof.onnx` | `deploy/deploy_mujoco/policies/fastsac_g1_29dof.onnx` |
| `mapping.md` | `deploy/deploy_real/mapping.md` |
| `docker/` | pattern `deploy/deploy_mujoco/docker/` (branche de sauvegarde `nom-de-ta-nouvelle-branche`) : `Dockerfile` (base `ros:humble`, **sans torch**), `compose.yaml` (service `g1_teleop`), `entrypoint.sh` et `fastdds_udp.xml` **identiques à la référence** |

## Commandes host (venv `~/rpl_deploy/venv` — chemin de démo officiel)

```bash
cd ~/rpl_teleop_min
~/rpl_deploy/venv/bin/pip install -r teleop_min/requirements.txt          # sim
~/rpl_deploy/venv/bin/pip install -r teleop_min/requirements-robot.txt    # + SDK Unitree 1.0.1 (--robot)

~/rpl_deploy/venv/bin/python teleop_min/run.py --sim --view --condition          # sim interactive + manette
~/rpl_deploy/venv/bin/python teleop_min/run.py --sim --pad script --script "30:0.5,0,0" --duration 30   # run scripté (gate G1)
~/rpl_deploy/venv/bin/python teleop_min/run.py --robot --iface eth0 --condition  # robot réel 192.168.123.99/24
```

## Docker (depuis la racine du worktree)

```bash
cd ~/rpl_teleop_min
docker build -f teleop_min/docker/Dockerfile -t g1_teleop:humble .

# sim headless par défaut (CMD = xvfb-run + enregistrement mp4) :
docker compose -f teleop_min/docker/compose.yaml up

# run scripté en conteneur (gate G2) :
docker compose -f teleop_min/docker/compose.yaml run --rm g1_teleop \
    xvfb-run -a python3 teleop_min/run.py --sim --pad script --script "30:0.5,0,0" --duration 30 \
    --log teleop_min/logs/G2.csv

# mode interactif sur l'écran du host (--view) — MODE ACTIF dans compose.yaml
# depuis M-FINAL (DISPLAY + /tmp/.X11-unix + .Xauthority, xvfb-run retiré du CMD) :
docker compose -f teleop_min/docker/compose.yaml run --rm g1_teleop \
    python3 teleop_min/run.py --sim --view --condition --duration 90
# variante headless (sous Xvfb), si besoin : ajouter xvfb-run -a devant la commande.

# robot réel (network host + DDS 0 déjà en place, manette js1 passée au
# container via devices:) — NON testé ici (pas de robot) :
docker compose -f teleop_min/docker/compose.yaml run --rm g1_teleop \
    python3 teleop_min/run.py --robot --iface eth0 --condition
```

Fallback sans manette dans le container : `PAD_ALLOW_NO_PAD=1` (déjà dans
`compose.yaml`) → stance (consignes zéro) au lieu du refus de démarrer.

## Gates (résultats)

| Gate | Résultat |
|---|---|
| G1 host `--sim`, 30 s à vx=0.5 | **PASS** — 0 chute, `dx=13.4029 m` (±0.02 % de 13.40 m) |
| G2 docker headless, même run | **PASS** — 0 chute, `dx=13.4029 m`, parité conteneur/hôte exacte |
| G3 interactif `--view` + manette Xbox (js1) 60 s | **PASS** — 0 chute sur 60 s (consignes au neutre, pas d'opérateur humain derrière la manette dans ce run) |
| G4 README + git status propre | **PASS** |

## Gates M-FINAL (2026-12-02, validation finale avec opérateur humain dans Docker)

Run scripté de référence : scène embarquée `rpl_flat_29dof.xml`, 30 s à vx=0.5,
`dx` attendu 12,82 m (±2 %). G3 : conteneur en mode host display (compose.yaml :
`DISPLAY` + `/tmp/.X11-unix` + `.Xauthority` actifs, `xvfb-run` retiré), opérateur
humain sur Xbox Series S|X (js1, lecture directe js_event dans le conteneur),
90 s en `--view --condition`, séquence : avant ~3 m → latéral → rotation complète
→ arrêt 10 s → tentative de recul.

| Gate | Résultat (2026-12-02) |
|---|---|
| G1 host `--sim` scripté 30 s vx=0.5, scène 29dof | **PASS** — 0 chute, `dx=12.8178 m` (±0.02 % de 12.82 m), log `logs/MFINAL_G1.csv` |
| G2 docker headless, même run | **PASS** — 0 chute, `dx=12.8178 m`, parité conteneur/hôte exacte (0.00 %), log `logs/MFINAL_G2.csv` |
| G3 docker host display, humain au stick, 90 s `--view --condition` | **PASS** — 0 chute (`z_min=0.650`, `rp_max=0.084`, 90.0 s, `fallen=False`) ; **2740 événements js1 kernel** reçus (axes 0/1/3/4), **182 changements de consigne** reçus par le runtime (corrélation événement↔consigne, `pad_alive=1` partout) ; avant `dx=+3.53 m`, latéral `dy=+1.30 m`, rotation **368°**, arrêt >10 s ; **`vx_cmd` min = +0.0000** (recul impossible, clamp vx∈[0,0.5] tenu), log `logs/MFINAL_G3.csv` |
| G4 README à jour + git status propre | **PASS** |

La référence `dx = 13.40 m` est mesurée avec la scène `rpl_flat_43dof.xml`
(scène par défaut) ; la scène `rpl_flat_29dof.xml` est embarquée et donne
`dx ≈ 12.82 m` sur le même run.

## Limites

- Mode `--robot` non testé (pas de robot disponible) : backend DDS + mapping.md repris tels quels du runtime validé P7.
- Le compose est en mode **host display actif** depuis M-FINAL (test G3 humain) : `xvfb-run` n'est plus dans le CMD ; pour un run headless, préfixer la commande de `xvfb-run -a`.

---

# Mission M-RPL — lane RPL (escaliers/terrain, sim uniquement) ajoutée en 100 % additif

Branche `dev/teleop_min_rpl` (basée sur `v0.1-stable`). Deux lanes coexistent,
switch à l'arrêt uniquement : `--lane fastsac` (défaut, inchangé) / `--lane rpl`.

## Lane RPL (`--lane rpl`, sim uniquement — jamais de `--robot`)

```bash
~/rpl_deploy/venv/bin/python teleop_min/run.py --sim --lane rpl --view --condition      # démo escaliers à la manette
~/rpl_deploy/venv/bin/python teleop_min/run.py --sim --lane rpl --pad script --script "30:0.6,0,0" --duration 30   # gate R1
# docker (image g1_teleop:rpl, opencv ajouté) :
docker run --rm --network host -v $PWD:/workspace/rpl_teleop_min -w /workspace/rpl_teleop_min \
    g1_teleop:rpl python3 teleop_min/run.py --sim --lane rpl --pad script --script "30:0.6,0,0" --duration 30
```

- Scène par défaut `--lane rpl` : `scene/rpl_terrain_29dof_demo4.xml` (parcours gauntlet M-D4,
  copie depuis `deploy/deploy_mujoco/scene/rpl_terrain_29dof_demo4.xml`, hackathon M-D4).
- Policy par défaut : `policies/rpl_holosoma_model_19999.onnx` (md5 `5aa61ebbeed1761d15047f78085af39e`,
  copie de `deploy/deploy_mujoco/policies/`).
- Clamps lane RPL : `vx ∈ [0, 0.6]` (avant uniquement), `vy = 0`, `wz = 0` forcés (RuntimeConfig lane rpl) ;
  `vy = 0` est aussi forcé dans la lane elle-même (contrat RPL).
- Gains PD : `RPL_KP`/`RPL_KD` de `policy_rpl.py` (source retenue = celle qui a produit les
  références mesurées M-D4 ; le doublon avec `configs/rpl_lane.yaml` est une dette documentée).
- **Pas de torch ajouté** : `rpl_lane.py` n'importe pas torch (vérifié) — la lane est portée telle quelle,
  seule dépendance nouvelle : `opencv-python-headless==5.1.0.95` (cv2.resize du depth, pin venv validé).
  La lane fastsac reste sans torch ni cv2 (import `policy_rpl` local au `--lane rpl`).

## Fichiers M-RPL et provenance

| Fichier | Provenance |
|---|---|
| `policy_rpl.py` | copie conforme de `deploy/deploy_mujoco/rpl_lane.py` @ `c07d5fa` (inchangé depuis `a7b4925`, diff vide vérifié) + classe `RplPolicy` ajoutée en fin de fichier (adaptateur interface runtime : reset/step/lane/spawn_mujoco, amorçage lane.step à t=0) |
| `policies/rpl_holosoma_model_19999.onnx` | `deploy/deploy_mujoco/policies/rpl_holosoma_model_19999.onnx` @ `c07d5fa` (md5 identique) |
| `scene/rpl_terrain_29dof_demo4.xml` | `deploy/deploy_mujoco/scene/rpl_terrain_29dof_demo4.xml`, hackathon M-D4, branche `dev/deplacement_jambe` @ `c07d5fa` (fichier non commité, md5 `a994cdf164f74ed7efe8323c6f3661ab`) |
| `run.py` | ajout `--lane {fastsac,rpl}` (défaut fastsac), scènes/policies par défaut par lane, clamps lane rpl, `MUJOCO_GL=egl` pré-posé pour rpl headless |
| `runtime.py` | UNE ligne neutre pour fastsac : flag `policy.tau_float64` -> couple PD en float64 (lane rpl = fidélité bit-à-bit au harness M-D4, qui écrit `d.ctrl` en float64 ; le cast float32 DDS fait diverger la policy RPL, chute mesurée à t≈17 s). Sans flag, float32 inchangé |
| `requirements.txt`, `docker/requirements-docker.txt` | + `opencv-python-headless==5.1.0.95` (lane rpl seule) |

Contrat RPL à la lettre (sourcé `policy_rpl.py` = `rpl_lane.py`) : obs 115×5 + depth 2×2592,
2 caméras torse `cam_front_depth`/`cam_back_depth` fovy 69° pitch ±15° (scène, `g1_29dof_freebase_local.xml:249-250`),
29 actions, `action_scale 0.25`, spawn (0, 0, 0.78). Gardien OFF par défaut (inchangé).

## Gates M-RPL (résultats)

| Gate | Résultat |
|---|---|
| R1 host scripté, scène gauntlet demo4, 3 runs 30 s vx=0.6 | **PASS** — 0 chute, `dx=12.7784 m` ×3 (critère ≥ 12.271 m ; référence M-D4 = 12.778 m, écart 0.003 %) |
| R2 host `--view --condition`, manette (événements kernel réels), montée des escaliers | **PASS** — 0 chute (`z_min=0.716`, `z` 0.78→1.89 haut des escaliers, `dx=+5.76 m`), **159 changements de consigne**, `pad_alive=1` 1137/1137, **`vx_cmd` min = 0.0000** (recul impossible) |
| R3 docker headless, même run scripté que R1 | **PASS** — 0 chute, `dx=12.8663 m` ×3, parité conteneur/hôte **0.69 %** (≤ ±2 %) |
| R4 docker host display, 60 s pilotage escaliers au stick | **PASS** — 0 chute (`z_min=0.637`, `dx=+5.54 m`), 1437 événements js1 kernel réels (fallback js_event), log `logs/R4.csv` |
| R5 README + git status propre + stable inchangée | **PASS** — `dev/teleop_min_docker` et `v0.1-stable` non touchés (diff vide) |

Opérateur R2/R4 : pas d'humain disponible dans la session — manette virtuelle uinput
(nommée Xbox, événements `/dev/input/jsX` réels au niveau kernel, lus par le chemin manette
standard `RealPadTeleop`/`JsRawTeleop`), séquence "avancer jusqu'en haut des escaliers puis stop".

## Limites M-RPL

- Lane RPL = **sim uniquement** (refusée avec `--robot`) : verdict caméra tête fermé par M1.5/M1.6.
- À la manette, `vx` est plafonné à 0.5 (`STICK_VX` de `teleop.py`, partagé fastsac) : la barrière
  gauntlet B1 (seuil 22 cm) n'est franchie qu'à vx=0.6 (protocole R1) ; à 0.5 la démo manette s'arrête
  en haut des escaliers (x≈6), 0 chute.
- Le run R4 s'est terminé par un segfault GLFW au teardown du viewer (après le `FIN`, stats écrites) —
  cosmétique, à investiguer si le mode `--view` en conteneur est réutilisé.
