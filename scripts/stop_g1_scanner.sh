#!/usr/bin/env bash
# ============================================================
# stop_g1_scanner.sh — arrêt global propre du système intégré (M5).
#
# Ordre :
#   1. mission : safe-stop (annulation goal + stance) via mission_cmd
#   2. arrêt des composants scanner/UI (SIGTERM, puis SIGKILL après grâce)
#   3. arrêt du simulateur (conteneur entier)
#   4. vérification qu'aucun processus orphelin ne subsiste
#
# Ne touche QU'AU conteneur $NAME (défaut g1_scanner) — jamais à un
# autre conteneur ou processus utilisateur.
# ============================================================
set -uo pipefail

NAME="${NAME:-g1_scanner}"
UI_PORT="${UI_PORT:-8090}"

log() { echo "[stop_g1_scanner] $*"; }

if ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
    log "conteneur $NAME absent (déjà arrêté) — rien à faire"
    exit 0
fi

# 1. demande d'arrêt de mission (safe-stop côté FSM, stance avant extinction)
log "demande d'arrêt sûr de la mission en cours..."
docker exec "$NAME" bash -c \
    'source /opt/ros/humble/setup.bash && timeout 8 ros2 topic pub --once /g1_pipeline/mission_cmd std_msgs/msg/String "{data: \"{\\\"cmd\\\":\\\"safe_stop\\\"}\"}"' \
    >/dev/null 2>&1 || log "(mission_cmd non acquittée — poursuite de l'arrêt)"
sleep 4

# 2. arrêt des composants python (SIGTERM puis SIGKILL localisés)
log "arrêt des composants scanner/UI..."
docker exec "$NAME" bash -c '
for pat in "g1_recon.operator_ui" "m5_mission_node" "g1_recon.scan_manager" "ros2 bag record"; do
    pkill -TERM -f "$pat" 2>/dev/null || true
done
sleep 3
for pat in "g1_recon.operator_ui" "m5_mission_node" "g1_recon.scan_manager" "ros2 bag record"; do
    pkill -KILL -f "$pat" 2>/dev/null || true
done' || true
sleep 2

# 3. arrêt du conteneur (simulateur inclus)
log "arrêt du simulateur (conteneur $NAME)..."
docker stop -t 10 "$NAME" >/dev/null || true
docker rm -f "$NAME" >/dev/null 2>&1 || true

# 4. vérification
if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
    log "ERREUR : le conteneur $NAME subsiste"
    exit 1
fi
if curl -sf -o /dev/null --max-time 2 "http://127.0.0.1:${UI_PORT}/status" 2>/dev/null; then
    log "AVERTISSEMENT : le port ${UI_PORT} répond encore (processus hors conteneur ?)"
else
    log "port ${UI_PORT} libre"
fi
log "arrêt terminé — aucun processus orphelin du système M5."
