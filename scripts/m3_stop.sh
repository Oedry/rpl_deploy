#!/usr/bin/env bash
# ============================================================
# m3_stop.sh — arrête PROPREMENT les composants M3.
#
# N'agit QUE sur les conteneurs du projet préfixés « m3_ » :
# jamais un conteneur étranger (g1_scan, utbm-*, etc.).
# ============================================================
set -uo pipefail

M3_PREFIXES="^m3_(sim|test|op|base|stab|lidar)"

mapfile -t RUNNING < <(docker ps --format '{{.Names}}' | grep -E "$M3_PREFIXES" || true)
mapfile -t EXITED  < <(docker ps -a --format '{{.Names}}\t{{.Status}}' | grep -E "$M3_PREFIXES" | grep Exited | cut -f1 || true)

if [[ ${#RUNNING[@]} -eq 0 && ${#EXITED[@]} -eq 0 ]]; then
    echo "[m3_stop] Aucun conteneur M3 à arrêter."
    exit 0
fi

for c in "${RUNNING[@]}"; do
    echo "[m3_stop] Arrêt de '$c' (docker stop, SIGTERM puis SIGKILL)…"
    docker stop -t 10 "$c"
done

for c in "${RUNNING[@]}" "${EXITED[@]}"; do
    docker rm "$c" >/dev/null 2>&1 && echo "[m3_stop] Conteneur '$c' supprimé."
done

echo "[m3_stop] État restant :"
docker ps -a --format '  {{.Names}}\t{{.Status}}' | grep -E "$M3_PREFIXES" || echo "  (aucun conteneur M3)"
