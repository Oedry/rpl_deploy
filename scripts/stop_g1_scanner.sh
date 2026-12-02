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
IMAGE="${IMAGE:-g1_scan:m2}"
UI_PORT="${UI_PORT:-8090}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OWNER_LABEL="io.rpl.g1-scanner.workspace"

log() { echo "[stop_g1_scanner] $*"; }

is_legacy_container_for_this_worktree() {
    local image mounts
    image="$(docker inspect --format '{{.Config.Image}}' "$NAME")" || return 1
    [[ "$image" == "$IMAGE" ]] || return 1
    mounts="$(docker inspect --format \
        '{{range .Mounts}}{{.Source}}=>{{.Destination}};{{end}}' "$NAME")" \
        || return 1
    [[ "$mounts" == *"$REPO_DIR=>/rpl;"* ]]
}

command -v docker >/dev/null || {
    log "ERREUR : docker requis"
    exit 1
}

if ! docker inspect "$NAME" >/dev/null 2>&1; then
    log "conteneur $NAME absent — rien à faire"
    exit 0
fi

OWNER="$(docker inspect --format \
    '{{ index .Config.Labels "io.rpl.g1-scanner.workspace" }}' "$NAME")" || {
    log "ERREUR : impossible de vérifier le propriétaire du conteneur $NAME"
    exit 1
}
if [[ "$OWNER" != "$REPO_DIR" ]]; then
    if [[ -z "$OWNER" ]] && is_legacy_container_for_this_worktree; then
        log "ancien conteneur reconnu par son image et son montage exact sur /rpl"
    else
        log "ERREUR : conteneur $NAME non géré par cette worktree ($OWNER) — refus de l'arrêter"
        exit 1
    fi
fi

if ! docker ps --format '{{.Names}}' | grep -Fxq "$NAME"; then
    log "suppression du conteneur arrêté $NAME de cette worktree"
    docker rm "$NAME" >/dev/null || {
        log "ERREUR : impossible de supprimer le conteneur arrêté $NAME"
        exit 1
    }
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
for pat in "[g]1_recon.operator_ui" "[m]5_mission_node" "[g]1_recon.scan_manager"; do
    pkill -TERM -f "$pat" 2>/dev/null || true
done
sleep 3
for pat in "[g]1_recon.operator_ui" "[m]5_mission_node" "[g]1_recon.scan_manager"; do
    pkill -KILL -f "$pat" 2>/dev/null || true
done' || true
sleep 2

# 3. arrêt du conteneur (simulateur inclus)
log "arrêt du simulateur (conteneur $NAME)..."
docker stop -t 10 "$NAME" >/dev/null || {
    log "ERREUR : docker n'a pas arrêté le conteneur $NAME"
    exit 1
}
docker rm "$NAME" >/dev/null || {
    log "ERREUR : impossible de supprimer le conteneur arrêté $NAME"
    exit 1
}

# 4. vérification
if docker inspect "$NAME" >/dev/null 2>&1; then
    log "ERREUR : le conteneur $NAME subsiste"
    exit 1
fi
if curl -sf -o /dev/null --max-time 2 "http://127.0.0.1:${UI_PORT}/status" 2>/dev/null; then
    log "AVERTISSEMENT : le port ${UI_PORT} répond encore (processus hors conteneur ?)"
else
    log "port ${UI_PORT} libre"
fi
log "arrêt terminé — aucun processus orphelin du système M5."
