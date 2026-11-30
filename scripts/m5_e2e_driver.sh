#!/usr/bin/env bash
# ============================================================
# m5_e2e_driver.sh — pilote E2E mission (Test F M5), DANS le conteneur.
#
# Prérequis : exécuté dans le conteneur g1_scan:m2 avec :
#   - ROS Humble sourcé + workspace scanner buildé sourcé
#   - simulateur run_sim (ponts M3+M4) DÉJÀ démarré
#   - scan_manager DÉJÀ démarré
#
# Séquence : démarre m5_mission_node, envoie start, suit mission_state
# jusqu'à COMPLETED/ERROR/PAUSED (timeout configurable), affiche les
# transition du FSM. N'arrête PAS le simulateur.
# ============================================================
set -uo pipefail
cd /rpl

DURATION="${1:-600}"          # timeout total en secondes
POLL="${2:-10}"               # intervalle de sondage

python3 integration/ros2/m5_mission_node.py \
    --config integration/config/mission_m5.yaml > /tmp/mission.log 2>&1 &
MISSION_PID=$!
sleep 8

ros2 topic pub --once /g1_pipeline/mission_cmd std_msgs/msg/String \
    "{data: \"{\\\"cmd\\\":\\\"start\\\",\\\"x\\\":${TARGET_X:--0.5},\\\"y\\\":${TARGET_Y:-1.0},\\\"z\\\":0.2,\\\"bounding_radius\\\":${TARGET_R:-0.45},\\\"view_count\\\":4}\"}" \
    >/dev/null 2>&1

DEADLINE=$(( $(date +%s) + DURATION ))
LAST=""
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
    S=$(timeout 4 ros2 topic echo --once /g1_pipeline/mission_state 2>/dev/null \
        | grep -o '"state": "[A-Z_]*"' | head -1)
    if [ -n "$S" ] && [ "$S" != "$LAST" ]; then
        echo "$(date +%H:%M:%S) $S"
        LAST="$S"
    fi
    case "$S" in
        *COMPLETED*|*ERROR*|*PAUSED*) break ;;
    esac
    sleep "$POLL"
done
echo "MISSION_POLL_END state=$S"

kill "$MISSION_PID" 2>/dev/null
wait "$MISSION_PID" 2>/dev/null
echo "--- mission.log (dernières lignes) :"
tail -30 /tmp/mission.log
echo "--- scan_manager events :"
timeout 4 ros2 topic echo --once /scan/view_event 2>/dev/null | head -20 || echo "(aucun event)"
