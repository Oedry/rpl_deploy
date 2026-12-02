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
