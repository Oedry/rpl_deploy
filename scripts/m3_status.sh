#!/usr/bin/env bash
# ============================================================
# m3_status.sh — état du système M3 + vérification des flux ROS 2.
#
# Usage : scripts/m3_status.sh [durée_sonde_en_s]   (défaut 10)
# ============================================================
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAME="${M3_CONTAINER:-m3_sim}"
ROS_DOMAIN="${ROS_DOMAIN_ID:-77}"

echo "=== Conteneurs M3 ==="
docker ps -a --format '{{.Names}}\t{{.Status}}\t{{.Image}}' | grep '^m3_' || echo "(aucun)"

if ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
    echo "[m3_status] '$NAME' ne tourne pas. scripts/m3_start.sh pour démarrer."
    exit 1
fi

echo
echo "=== Derniers logs de '$NAME' ==="
docker logs "$NAME" --tail 5 2>&1 | grep -vE 'ALSA|amdgpu|libEGL' || true

echo
echo "=== Mémoire du conteneur ==="
docker stats "$NAME" --no-stream --format 'CPU={{.CPUPerc}}  MEM={{.MemUsage}}'

echo
DUR="${1:-10}"
echo "=== Sondes ROS 2 (${DUR} s max par flux) ==="
docker exec "$NAME" bash -c "source /opt/ros/humble/setup.bash && \
export ROS_DOMAIN_ID=$ROS_DOMAIN CYCLONEDDS_URI=/rpl/integration/config/cyclonedds.xml && \
timeout 40 python3 /rpl/integration/ros2/m3_probe.py --seconds $DUR"
