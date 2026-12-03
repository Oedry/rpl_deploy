#!/usr/bin/env bash
# =============================================================================
# validate_pipeline.sh — validation automatisée de la pipeline G1 MuJoCo/ROS 2
#
# Lecture seule : n'exécute que des commandes d'inspection (ros2 topic list/hz,
# tf2_echo, node list, echo --field, docker logs) via docker exec dans les
# containers DÉJÀ en cours d'exécution. Ne démarre, n'arrête et ne modifie
# rien. Si un test ne peut pas être fait sans risque, il est reporté
# NOT TESTED.
#
# Usage :
#   bash reconstruction/tools/validate_pipeline.sh
#
# Variables d'environnement optionnelles :
#   SIM_CONTAINER  (défaut g1_simulation)
#   REC_CONTAINER  (défaut g1_reconstruction)
#   ROS_DOMAIN_ID  (défaut 0)
#   RATE_WINDOW_S  durée de mesure des fréquences (défaut 8 s)
# =============================================================================

set -u

SIM_CONTAINER="${SIM_CONTAINER:-g1_simulation}"
REC_CONTAINER="${REC_CONTAINER:-g1_reconstruction}"
ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
RATE_WINDOW_S="${RATE_WINDOW_S:-8}"

TOPICS_REQUIRED=(
    /g1/mid360/points
    /g1/d435i/color/image_raw
    /g1/d435i/depth/image_raw
    /g1/d435i/color/camera_info
)

TF_PAIRS=(
    "base_link torso_link"
    "torso_link mid360_link"
    "torso_link d435_link"
    "d435_link d435_color_optical_frame"
)

PASS=0; WARN=0; FAIL=0; NOTEST=0
SUMMARY=()

report() { # report <STATUS> <label> <detail>
    local status="$1" label="$2" detail="${3:-}"
    case "$status" in
        PASS)  PASS=$((PASS+1));  echo "[PASS] $label ${detail}"; SUMMARY+=("[PASS] $label ${detail}") ;;
        WARN)  WARN=$((WARN+1));  echo "[WARN] $label ${detail}"; SUMMARY+=("[WARN] $label ${detail}") ;;
        FAIL)  FAIL=$((FAIL+1));  echo "[FAIL] $label ${detail}"; SUMMARY+=("[FAIL] $label ${detail}") ;;
        *)     NOTEST=$((NOTEST+1)); echo "[NOT TESTED] $label ${detail}"; SUMMARY+=("[NOT TESTED] $label ${detail}") ;;
    esac
}

ros_in() { # ros_in <container> <ros2 command...>
    local container="$1"; shift
    docker exec "$container" bash -c \
        "source /opt/ros/humble/setup.bash >/dev/null 2>&1; \
         [ -f /workspace/ros2_ws/install/setup.bash ] && source /workspace/ros2_ws/install/setup.bash >/dev/null 2>&1; \
         export ROS_DOMAIN_ID=${ROS_DOMAIN_ID}; $*"
}

# -----------------------------------------------------------------------------
# 1. Docker
# -----------------------------------------------------------------------------
if ! command -v docker >/dev/null 2>&1; then
    report FAIL "Docker" "(docker introuvable sur le host)"
    echo
    echo "Résultat global: FAIL"
    exit 1
fi

resolve_container() { # resolve_container <nom de base> -> nom réel du container actif
    local base="$1"
    # 1. nom littéral en cours d'exécution (docker compose up / container_name)
    if docker ps --format '{{.Names}}' | grep -qx "$base"; then
        echo "$base"
        return 0
    fi
    # 2. containers générés par `docker compose run --rm <base>` :
    #    noms du type docker-<base>-run-<hash>. En cas de candidats multiples,
    #    sélection déterministe : celui démarré le plus récemment
    #    (State.StartedAt ISO, tri lexicographique -> dernier = plus récent).
    local cands
    cands="$(docker ps --format '{{.Names}}' | grep -E "^docker-${base}-run-[0-9a-f]+$" || true)"
    if [ -n "$cands" ]; then
        echo "$cands" | while read -r c; do
            docker inspect -f '{{.State.StartedAt}} {{.Name}}' "$c" 2>/dev/null
        done | sort | tail -1 | sed 's/^[^ ]* //; s#^/##'
        return 0
    fi
    return 1
}

SIM_RUNNING=false
REC_RUNNING=false

if RESOLVED="$(resolve_container "$SIM_CONTAINER")"; then
    SIM_CONTAINER="$RESOLVED"
    SIM_RUNNING=true
else
    report FAIL "Docker" "($SIM_CONTAINER absent ou arrêté)"
fi

if RESOLVED="$(resolve_container "$REC_CONTAINER")"; then
    REC_CONTAINER="$RESOLVED"
    REC_RUNNING=true
else
    report WARN "Docker" "($REC_CONTAINER absent ou arrêté — TF/projection non testables)"
fi

if $SIM_RUNNING; then
    report PASS "Docker" "($SIM_CONTAINER actif)"
fi
if $REC_RUNNING; then
    report PASS "Docker" "($REC_CONTAINER actif)"
fi

if ! $SIM_RUNNING && ! $REC_RUNNING; then
    echo
    echo "Résultat global: FAIL (aucun container ROS 2 disponible)"
    exit 1
fi

# Container de référence pour le graphe ROS 2 (les deux sont en network host)
GRAPH_CONTAINER="$SIM_CONTAINER"
$REC_RUNNING && GRAPH_CONTAINER="$REC_CONTAINER"

# -----------------------------------------------------------------------------
# 2. Graphe ROS 2 : topics requis
# -----------------------------------------------------------------------------
TOPIC_LIST="$(ros_in "$GRAPH_CONTAINER" 'timeout 10 ros2 topic list 2>/dev/null' || true)"

for t in "${TOPICS_REQUIRED[@]}"; do
    if echo "$TOPIC_LIST" | grep -qx "$t"; then
        report PASS "topic $t"
    else
        report FAIL "topic $t" "(absent du graphe)"
    fi
done

# -----------------------------------------------------------------------------
# 3-4. Fréquences LiDAR / caméra
# -----------------------------------------------------------------------------
# ros2 topic hz ne se termine pas seul : fenêtre courte via timeout, on
# récupère le dernier "average rate". Aucune valeur imposée (la sim peut
# publier plus lentement que le nominal) : > 0.5 Hz = PASS, sinon WARN.
measure_rate() { # measure_rate <label> <topic>
    local label="$1" topic="$2"
    if ! $SIM_RUNNING; then
        report NOTEST "$label" "($SIM_CONTAINER non actif)"
        return
    fi
    local out rate
    out="$(ros_in "$SIM_CONTAINER" \
        "timeout ${RATE_WINDOW_S} ros2 topic hz '$topic' --window 10 2>/dev/null" || true)"
    rate="$(echo "$out" | grep -oE 'average rate: [0-9]+\.[0-9]+' | tail -1 | grep -oE '[0-9]+\.[0-9]+' || true)"
    if [ -z "$rate" ]; then
        report WARN "$label" "(aucun message reçu en ${RATE_WINDOW_S} s)"
    elif awk "BEGIN{exit !($rate > 0.5)}"; then
        report PASS "$label" ": ${rate} Hz"
    else
        report WARN "$label" ": ${rate} Hz (< 0.5 Hz)"
    fi
}

echo "--- mesure des fréquences (${RATE_WINDOW_S} s par topic) ---"
measure_rate "MID360 rate" "/g1/mid360/points"
measure_rate "D435i RGB rate" "/g1/d435i/color/image_raw"

# -----------------------------------------------------------------------------
# 5. Chaîne TF
# -----------------------------------------------------------------------------
if $SIM_RUNNING || $REC_RUNNING; then
    TF_OK=true
    for pair in "${TF_PAIRS[@]}"; do
        parent="$(echo "$pair" | awk '{print $1}')"
        child="$(echo "$pair" | awk '{print $2}')"
        out="$(ros_in "$GRAPH_CONTAINER" \
            "timeout 5 ros2 run tf2_ros tf2_echo '$parent' '$child' 2>&1" || true)"
        if echo "$out" | grep -q "Translation"; then
            report PASS "TF $parent -> $child"
        else
            report FAIL "TF $parent -> $child" "(transform introuvable)"
            TF_OK=false
        fi
    done
    $TF_OK && report PASS "TF chain" "(4 transforms vérifiées)"
fi

# -----------------------------------------------------------------------------
# 6. Node de projection
# -----------------------------------------------------------------------------
NODE_LIST="$(ros_in "$GRAPH_CONTAINER" 'timeout 10 ros2 node list 2>/dev/null' || true)"
if echo "$NODE_LIST" | grep -q "lidar_projection_debug"; then
    report PASS "lidar_projection_debug" "(node actif)"
    PROJECTION_RUNNING=true
else
    report WARN "lidar_projection_debug" "(non lancé — démarrer avec : projection_debug:=true)"
    PROJECTION_RUNNING=false
fi

# -----------------------------------------------------------------------------
# 7. Overlay
# -----------------------------------------------------------------------------
OVERLAY_OK=false
if echo "$TOPIC_LIST" | grep -qx "/g1/d435i/lidar_overlay"; then
    out="$(ros_in "$GRAPH_CONTAINER" \
        "timeout ${RATE_WINDOW_S} ros2 topic hz /g1/d435i/lidar_overlay --window 5 2>/dev/null" || true)"
    rate="$(echo "$out" | grep -oE 'average rate: [0-9]+\.[0-9]+' | tail -1 | grep -oE '[0-9]+\.[0-9]+' || true)"
    if [ -n "$rate" ] && awk "BEGIN{exit !($rate > 0.1)}"; then
        report PASS "lidar_overlay" ": ${rate} Hz"
        OVERLAY_OK=true
    else
        report WARN "lidar_overlay" "(topic présent mais aucun message reçu)"
    fi
else
    if $PROJECTION_RUNNING; then
        report FAIL "lidar_overlay" "(node actif mais topic absent)"
    else
        report WARN "lidar_overlay" "(topic absent — node de projection non lancé)"
    fi
fi

# -----------------------------------------------------------------------------
# 8. Qualité de projection (lecture des logs du node, 60 dernières secondes)
# -----------------------------------------------------------------------------
if $PROJECTION_RUNNING && $REC_RUNNING; then
    LOGS="$(docker logs "$REC_CONTAINER" --since 60s 2>&1 || true)"
    PROJ_LINE="$(echo "$LOGS" | grep -oE '[0-9]+/[0-9]+ points projetés' | tail -1 || true)"
    ANG_LINE="$(echo "$LOGS" | grep 'Angular distribution' | tail -1 || true)"

    if [ -n "$PROJ_LINE" ]; then
        projected="${PROJ_LINE%%/*}"; projected="${projected//[^0-9]/}"
        front="${PROJ_LINE##*/}";    front="${front//[^0-9]/}"
        if [ -n "$ANG_LINE" ]; then
            zline="$(echo "$ANG_LINE" | grep -oE 'Z>0=[0-9]+/[0-9]+' | tail -1)"
            total="${zline##*/}"
            if [ -n "$total" ] && [ "$total" -gt 0 ] 2>/dev/null; then
                ratio="$(awk "BEGIN{printf \"%.1f\", 100.0*$projected/$total}")"
                report PASS "projection" ": $projected/$total points (${ratio}%), $front dans le frame caméra (Z>0)"
            else
                report PASS "projection" ": $projected/$front points projetés"
            fi
        else
            report PASS "projection" ": $projected/$front points projetés"
        fi
    else
        report NOTEST "projection" "(aucun log 'points projetés' dans les 60 dernières secondes — le node logue à chaque frame sync)"
    fi
else
    report NOTEST "projection" "(node de projection non actif)"
fi

# -----------------------------------------------------------------------------
# 9. Validité du nuage (width du dernier PointCloud2, lecture seule)
# -----------------------------------------------------------------------------
if $SIM_RUNNING; then
    width="$(ros_in "$SIM_CONTAINER" \
        "timeout 15 ros2 topic echo /g1/mid360/points --once --field width 2>/dev/null" || true)"
    width="$(echo "$width" | grep -oE '[0-9]+' | tail -1 || true)"
    if [ -n "$width" ] && [ "$width" -gt 0 ] 2>/dev/null; then
        report PASS "LiDAR point count" ": $width points"
    elif [ -n "$width" ]; then
        report WARN "LiDAR point count" ": nuage vide (width=0)"
    else
        report NOTEST "LiDAR point count" "(aucun message en 15 s)"
    fi
else
    report NOTEST "LiDAR point count" "($SIM_CONTAINER non actif)"
fi

# -----------------------------------------------------------------------------
# 10. Rapport final
# -----------------------------------------------------------------------------
echo
echo "============================== RÉSUMÉ =============================="
for line in "${SUMMARY[@]}"; do
    echo "$line"
done
echo "===================================================================="
echo "PASS: $PASS  WARN: $WARN  FAIL: $FAIL  NOT TESTED: $NOTEST"

if [ "$FAIL" -gt 0 ]; then
    echo "Résultat global: FAIL"
    exit 1
elif [ "$WARN" -gt 0 ]; then
    echo "Résultat global: WARN"
    exit 0
else
    echo "Résultat global: PASS"
    exit 0
fi
