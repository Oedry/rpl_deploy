#!/usr/bin/env bash
# ============================================================
# m4_start.sh — démarre la session M4 (harnais headless temps réel
# avec pont de commande M4 + watchdog).
#
# Usage :
#   scripts/m4_start.sh            # 120 s de simulation temps réel
#   scripts/m4_start.sh 300        # 300 s
#
# Prérequis : image g1_scan:m2 (README_TEST_M4.md §2).
# Le conteneur est nommé m4_sim ; m4_stop.sh ne touche QUE les
# conteneurs préfixés m4_ — jamais un conteneur étranger.
# ============================================================
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${M4_IMAGE:-g1_scan:m2}"
NAME="${M4_CONTAINER:-m4_sim}"
DURATION="${1:-120}"
ROS_DOMAIN="${ROS_DOMAIN_ID:-77}"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "[m4_start] ERREUR : image '$IMAGE' absente (voir README_TEST_M4.md §2)." >&2
    exit 1
fi
if docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
    echo "[m4_start] ERREUR : '$NAME' tourne déjà. scripts/m4_stop.sh d'abord." >&2
    exit 1
fi
docker rm "$NAME" >/dev/null 2>&1 || true

echo "[m4_start] Dépôt     : $REPO_DIR"
echo "[m4_start] Durée     : ${DURATION}s (temps réel)"
echo "[m4_start] Domaine   : ROS_DOMAIN_ID=$ROS_DOMAIN"

docker run -d --name "$NAME" \
    -v "$REPO_DIR":/workspace -w /workspace \
    -e MUJOCO_GL=egl -e PAD_ALLOW_NO_PAD=1 -e PAD_CMD_BRIDGE=1 -e M4_REALTIME=1 \
    -e ROS_DOMAIN_ID="$ROS_DOMAIN" -e ROS_LOCALHOST_ONLY=1 \
    --device /dev/dri -m 5g \
    --entrypoint /bin/bash "$IMAGE" \
    -c 'source /opt/ros/humble/setup.bash; mkdir -p /tmp/m4; python3 integration/ros2/m4_stab_sim.py '"$DURATION"' /tmp/m4/session.csv; echo "M4_SESSION_FINIE rc=$?"'

sleep 3
if ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
    echo "[m4_start] ERREUR : le conteneur s'est arrêté immédiatement. Logs :" >&2
    docker logs "$NAME" 2>&1 | tail -20 >&2
    exit 1
fi
echo "[m4_start] Session M4 démarrée : docker logs -f $NAME"
echo "[m4_start] Commandes    : scripts/m4_sendcmd.sh 0.2 0.0   (avancer)"
echo "[m4_start] Mode autonome: docker exec $NAME bash -c 'source /opt/ros/humble/setup.bash && ros2 topic pub --once /g1_pipeline/mission_mode std_msgs/msg/String \"{data: autonomous}\"'"
echo "[m4_start] Arrêt        : scripts/m4_stop.sh"
