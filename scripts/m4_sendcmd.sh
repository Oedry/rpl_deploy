#!/usr/bin/env bash
# ============================================================
# m4_sendcmd.sh — envoie une commande autonome au G1 en simulation M4.
#
# Usage :
#   scripts/m4_sendcmd.sh 0.2 0.0        # vx=0.2 m/s, wz=0.0 rad/s, 3 s
#   scripts/m4_sendcmd.sh 0.0 0.3        # rotation wz=0.3
#   scripts/m4_sendcmd.sh 0.0 0.0        # arrêt (commandes nulles)
#   scripts/m4_sendcmd.sh 0.2 0.0 10     # 10 s
#
# La commande est publiée à 10 Hz (watchdog 0.5 s : il faut publier en
# continu pour rester en mode autonome actif).
# ============================================================
set -euo pipefail

NAME="${M4_CONTAINER:-m4_sim}"
VX="${1:-0.0}"
WZ="${2:-0.0}"
DUR="${3:-3}"
ROS_DOMAIN="${ROS_DOMAIN_ID:-77}"

if ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
    echo "[m4_sendcmd] ERREUR : '$NAME' ne tourne pas. scripts/m4_start.sh d'abord." >&2
    exit 1
fi

# passage en mode autonome (idempotent)
docker exec "$NAME" bash -c "source /opt/ros/humble/setup.bash && ros2 topic pub --once /g1_pipeline/mission_mode std_msgs/msg/String '{data: autonomous}'" >/dev/null

docker exec "$NAME" bash -c "source /opt/ros/humble/setup.bash && timeout ${DUR} ros2 topic pub --rate 10 /cmd_vel geometry_msgs/msg/Twist '{linear: {x: ${VX}, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: ${WZ}}}' >/dev/null"
echo "[m4_sendcmd] envoyé vx=${VX} wz=${WZ} pendant ${DUR}s (le robot décélère puis reste en stance si plus aucune commande n'arrive)"
