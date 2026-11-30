#!/usr/bin/env bash
# ============================================================
# m3_start.sh — démarre le système M3 (simulateur RPL + pont ROS 2)
#
# Usage :
#   scripts/m3_start.sh              # mode harnais headless (par défaut, 120 s)
#   scripts/m3_start.sh 300          # harnais headless de 300 s
#   M3_MODE=operator scripts/m3_start.sh   # run_sim.py complet (viewer X11)
#
# Prérequis : image Docker g1_scan:m2 (voir README_TEST_M3.md §2).
# Le conteneur est nommé m3_sim ; m3_stop.sh ne touche QUE les
# conteneurs préfixés m3_ — jamais un autre conteneur.
# ============================================================
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${M3_IMAGE:-g1_scan:m2}"
NAME="${M3_CONTAINER:-m3_sim}"
DURATION="${1:-120}"
ROS_DOMAIN="${ROS_DOMAIN_ID:-77}"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "[m3_start] ERREUR : image '$IMAGE' absente (docker pull ou build, voir README_TEST_M3.md)." >&2
    exit 1
fi

# Un seul conteneur de sim à la fois (règle projet : un job lourd à la fois)
if docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
    echo "[m3_start] ERREUR : le conteneur '$NAME' tourne déjà. scripts/m3_stop.sh d'abord." >&2
    exit 1
fi

# Un précédent '$NAME' arrêté (sortie propre du harnais) : on le supprime —
# il nous appartient (préfixe m3_), jamais un conteneur étranger.
docker rm "$NAME" >/dev/null 2>&1 || true

echo "[m3_start] Dépôt        : $REPO_DIR"
echo "[m3_start] Image        : $IMAGE"
echo "[m3_start] Conteneur    : $NAME (limité à 5 Go RAM)"

COMMON_ENV=(-e ROS_DOMAIN_ID="$ROS_DOMAIN"
            -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
            -e CYCLONEDDS_URI=/rpl/integration/config/cyclonedds.xml
            -e PAD_ROS2_BRIDGE=1
            --memory=5g --memory-swap=5g
            -v "$REPO_DIR:/rpl:rw")

if [[ "${M3_MODE:-headless}" == "operator" ]]; then
    # Chemin opérateur : run_sim.py complet (viewer MuJoCo, policy ONNX,
    # sans manette PAD_ALLOW_NO_PAD=1). Nécessite un serveur X sur :0.
    xhost +local:docker >/dev/null 2>&1 || true
    docker run -d --name "$NAME" --entrypoint /bin/bash \
        "${COMMON_ENV[@]}" \
        -e DISPLAY="${DISPLAY:-:0}" -e PAD_ALLOW_NO_PAD=1 \
        -e PAD_SCENE=/rpl/integration/mujoco/generated/rpl_terrain_29dof_m3.xml \
        -e MUJOCO_GL=egl --device /dev/dri \
        -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
        "$IMAGE" -c "source /opt/ros/humble/setup.bash && cd /rpl && \
            python3 integration/mujoco/make_m3_scene.py && \
            python3 deploy/deploy_mujoco/run_sim.py configs/rpl_lane.yaml --only locomotion"
else
    # Harnais headless : racine banc fixée, durée bornée (reproductible).
    docker run -d --name "$NAME" --entrypoint /bin/bash \
        "${COMMON_ENV[@]}" \
        -e MUJOCO_GL=egl --device /dev/dri \
        "$IMAGE" -c "source /opt/ros/humble/setup.bash && cd /rpl && \
            python3 integration/mujoco/make_m3_scene.py && \
            python3 integration/ros2/m3_headless_sim.py $DURATION"
fi

echo "[m3_start] Démarré. Suivre : docker logs -f $NAME"
echo "[m3_start] Vérifier :      scripts/m3_status.sh"
