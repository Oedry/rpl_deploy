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

# mode interactif sur l'écran du host (--view) : retirer `xvfb-run` de la
# commande et décommenter DISPLAY + /tmp/.X11-unix dans compose.yaml, puis :
docker compose -f teleop_min/docker/compose.yaml run --rm g1_teleop \
    python3 teleop_min/run.py --sim --view --condition --duration 60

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

La référence `dx = 13.40 m` est mesurée avec la scène `rpl_flat_43dof.xml`
(scène par défaut) ; la scène `rpl_flat_29dof.xml` est embarquée et donne
`dx ≈ 12.82 m` sur le même run.

## Limites

- Mode `--robot` non testé (pas de robot disponible) : backend DDS + mapping.md repris tels quels du runtime validé P7.
- `xvfb-run` (rendu logiciel) par défaut dans le container ; le mode `--view` sur écran host nécessite de décommenter `DISPLAY` + `/tmp/.X11-unix`.
