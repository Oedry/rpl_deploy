#!/usr/bin/env bash
# ============================================================
# m4_stop.sh — arrêt propre de la session M4.
# Ne touche QUE les conteneurs préfixés m4_ (jamais un conteneur étranger).
#
# Usage : scripts/m4_stop.sh
# ============================================================
set -uo pipefail

NAME="${M4_CONTAINER:-m4_sim}"

if docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
    echo "[m4_stop] arrêt de $NAME ..."
    docker stop -t 10 "$NAME" >/dev/null
fi
docker rm "$NAME" >/dev/null 2>&1 || true

restants=$(docker ps -a --format '{{.Names}}' | grep '^m4_' || true)
if [ -n "$restants" ]; then
    echo "[m4_stop] AVERTISSEMENT : conteneurs m4_ restants : $restants"
else
    echo "[m4_stop] propre : aucun conteneur m4_ restant."
fi
