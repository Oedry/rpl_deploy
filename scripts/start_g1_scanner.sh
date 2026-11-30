#!/usr/bin/env bash
# ============================================================
# start_g1_scanner.sh — lancement global du système intégré (M5).
#
# Démarre, dans l'ordre, DANS UN SEUL conteneur Docker :
#   1. simulateur RPL (run_sim : MuJoCo + policy ONNX + locomotion native
#      + pont M3 état/caméras + pont M4 commande)
#   2. scan_manager (serveur d'action scan_object_exec)
#   3. m5_mission_node (façade /scan_object + FSM + reconstruction)
#   4. UI opérateur G1 Scanner (HTTP, port 8090)
#
# Chaque étape est vérifiée avant de passer à la suivante. Les PID des
# composants internes sont journalisés ; l'arrêt se fait par
# stop_g1_scanner.sh (qui ne touche QUE ce conteneur).
#
# Usage :
#   ./scripts/start_g1_scanner.sh              # viewer MuJoCo (X11 requis)
#   HEADLESS=1 ./scripts/start_g1_scanner.sh   # sans viewer (rendu EGL seul)
# Variables utiles :
#   ROS_DOMAIN_ID (défaut 77), UI_PORT (défaut 8090), DURATION_SIM (défaut 0 = illimité)
# ============================================================
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-g1_scan:m2}"
NAME="${NAME:-g1_scanner}"
ROS_DOMAIN="${ROS_DOMAIN_ID:-77}"
UI_PORT="${UI_PORT:-8090}"
HEADLESS="${HEADLESS:-0}"

log() { echo "[start_g1_scanner] $*"; }
die() { echo "[start_g1_scanner] ERREUR: $*" >&2; exit 1; }

command -v docker >/dev/null || die "docker requis"
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image $IMAGE absente (docker build ou docker pull)"

if docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
    log "conteneur $NAME déjà actif — arrêt préalable propre"
    "$(dirname "${BASH_SOURCE[0]}")/stop_g1_scanner.sh" || true
fi
docker rm -f "$NAME" >/dev/null 2>&1 || true

ENV_ARGS=(
    -e ROS_DOMAIN_ID="$ROS_DOMAIN" -e ROS_LOCALHOST_ONLY=1
    -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
    -e CYCLONEDDS_URI=/rpl/integration/config/cyclonedds.xml
    -e PAD_ALLOW_NO_PAD=1 -e PAD_ROS2_BRIDGE=1 -e PAD_CMD_BRIDGE=1
    -e PAD_WATCHDOG_TIMEOUT_S=5.0 -e PAD_WZ_MAX_RAD_S=0.4
    -e PAD_SCENE=/rpl/integration/mujoco/generated/rpl_terrain_29dof_m3.xml
    -e RPL_OBSTACLES_JSON=/rpl/integration/mujoco/generated/rpl_obstacles.json
    -e G1_SCANNER_ROOT=/rpl/integration/scanner
    -e G1_SCAN_ACTION=scan_object_exec
    -e PYTHONDONTWRITEBYTECODE=1
    -e PYTHONPATH=/rpl/integration/scanner/ros_ws/src/g1_recon:/rpl/integration/scanner/ros_ws/install/g1_interfaces/local/lib/python3.10/dist-packages
    -e ROSBAG2_STORAGE_DEFAULT_OVERLAY='{"max_bagfile_size": 0}'
    --memory=6g
    -v "$REPO_DIR:/rpl:rw"
)

if [[ "$HEADLESS" == "1" ]]; then
    log "mode headless (viewer MuJoCo sous Xvfb, rendu EGL seul)"
    ENV_ARGS+=(-e MUJOCO_GL=egl --device /dev/dri)
    SIM_PREFIX="xvfb-run -a"
else
    log "mode opérateur (viewer MuJoCo sur DISPLAY=${DISPLAY:-:0})"
    xhost +local:docker >/dev/null 2>&1 || true
    ENV_ARGS+=(-e MUJOCO_GL=egl --device /dev/dri
               -e DISPLAY="${DISPLAY:-:0}"
               -v /tmp/.X11-unix:/tmp/.X11-unix:rw)
    SIM_PREFIX=""
fi

# Manette : la locomotion native (locomotion.py, pygame) lit /dev/input.
# Sans passthrough, PAD_ALLOW_NO_PAD=1 garde un démarrage sans manette.
# Le comportement de la manette est celui de la référence dev/mujoco,
# inchangé — seul l'accès matériel est transmis au conteneur.
if [[ -d /dev/input ]]; then
    log "passthrough manette : /dev/input"
    ENV_ARGS+=(--device /dev/input)
else
    log "pas de /dev/input sur l'hôte — manette indisponible (mode sans manette)"
fi

log "démarrage du conteneur $NAME (image $IMAGE, ROS_DOMAIN_ID=$ROS_DOMAIN)"
docker run -d --name "$NAME" --entrypoint /bin/bash "${ENV_ARGS[@]}" \
    -p "127.0.0.1:${UI_PORT}:8090" \
    "$IMAGE" -c 'sleep infinity' >/dev/null || die "échec docker run"

exec_in() { docker exec "$NAME" bash -c "source /opt/ros/humble/setup.bash && source /rpl/integration/scanner/ros_ws/install/setup.bash && cd /rpl && $*"; }
wait_for() { # wait_for <description> <timeout_s> <commande de test>
    local desc="$1" tmo="$2" cmd="$3" t0
    t0=$(date +%s)
    while :; do
        if bash -c "$cmd" >/dev/null 2>&1; then log "OK : $desc"; return 0; fi
        if ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
            die "$desc — conteneur mort. Logs : docker logs $NAME"
        fi
        if (( $(date +%s) - t0 > tmo )); then
            log "ÉCHEC : $desc après ${tmo}s — logs simulateur :"
            docker exec "$NAME" tail -20 /tmp/g1_sim.log 2>/dev/null || true
            die "$desc"
        fi
        sleep 2
    done
}

# ---- 1. simulateur RPL (run_sim = MuJoCo + ONNX + ponts M3 + M4)
log "démarrage du simulateur RPL (scène rpl_terrain_29dof_m3, ponts M3+M4)..."
docker exec -d "$NAME" bash -c \
    "source /opt/ros/humble/setup.bash && cd /rpl && \
     python3 integration/mujoco/make_m3_scene.py && \
     python3 integration/mujoco/verify_generated_scene.py && \
     $SIM_PREFIX python3 deploy/deploy_mujoco/run_sim.py configs/rpl_lane.yaml --only locomotion \
     > /tmp/g1_sim.log 2>&1"
wait_for "scène MuJoCo chargée et pont M3 actif" 120 \
    "docker exec $NAME grep -q 'pont ROS 2 actif' /tmp/g1_sim.log"
wait_for "pont M4 (commande) actif" 30 \
    "docker exec $NAME grep -q 'pont de commande actif' /tmp/g1_sim.log"
wait_for "simulation prête (boucle physique en cours)" 60 \
    "docker exec $NAME grep -q 'Simulation prête' /tmp/g1_sim.log"

# ---- 2. scan_manager (action déplacée : la façade M5 sert /scan_object)
log "démarrage du scan_manager (action scan_object_exec)..."
docker exec -d "$NAME" bash -c \
    'source /opt/ros/humble/setup.bash && source /rpl/integration/scanner/ros_ws/install/setup.bash && \
     cd /rpl && python3 -m g1_recon.scan_manager > /tmp/g1_scanmgr.log 2>&1'
wait_for "scan_manager actif" 60 \
    "docker exec $NAME bash -c 'source /opt/ros/humble/setup.bash && source /rpl/integration/scanner/ros_ws/install/setup.bash && ros2 node list 2>/dev/null | grep -q scan_manager'"

# ---- 3. orchestrateur de mission (façade /scan_object + FSM M5)
log "démarrage de l'orchestrateur de mission (façade /scan_object)..."
docker exec -d "$NAME" bash -c \
    'source /opt/ros/humble/setup.bash && source /rpl/integration/scanner/ros_ws/install/setup.bash && \
     cd /rpl && python3 integration/ros2/m5_mission_node.py \
     --config integration/config/mission_m5.yaml > /tmp/g1_mission.log 2>&1'
wait_for "orchestrateur de mission prêt (FSM IDLE)" 60 \
    "docker exec $NAME grep -q 'orchestrateur de mission prêt' /tmp/g1_mission.log"

# ---- 4. UI opérateur (HTTP :8090, page console G1 Scanner)
log "démarrage de l'UI opérateur (port ${UI_PORT})..."
docker exec -d "$NAME" bash -c \
    'source /opt/ros/humble/setup.bash && source /rpl/integration/scanner/ros_ws/install/setup.bash && \
     cd /rpl && python3 -m g1_recon.operator_ui > /tmp/g1_ui.log 2>&1'
wait_for "UI opérateur répond sur :${UI_PORT}" 60 \
    "docker exec $NAME curl -sf -o /dev/null http://127.0.0.1:8090/status"

# ---- 5. vérification des flux de perception (réception réelle)
wait_for "flux RGB reçu par l'UI" 120 \
    "docker exec $NAME bash -c 'source /opt/ros/humble/setup.bash && timeout 30 ros2 topic echo --once /camera/color/camera_info --field width 2>/dev/null | grep -q 1280'"

log ""
log "Système démarré :"
log "  UI opérateur   : http://127.0.0.1:${UI_PORT}/"
log "  conteneur      : $NAME (arrêt : ./scripts/stop_g1_scanner.sh)"
log "  logs           : docker exec $NAME sh -c 'tail /tmp/g1_*.log'"
log "  viewer MuJoCo  : fenêtre run_sim sur DISPLAY=${DISPLAY:-:0} (sauf HEADLESS=1)"

# Ouverture automatique du navigateur si disponible, sinon URL affichée.
UI_URL="http://127.0.0.1:${UI_PORT}/"
BROWSER="$(command -v xdg-open || command -v gio || true)"
if [[ -n "$BROWSER" && -n "${DISPLAY:-}" ]]; then
    log "ouverture de l'interface : $UI_URL"
    nohup "$BROWSER" "$UI_URL" >/dev/null 2>&1 &
else
    log "ouvrez l'interface dans un navigateur : $UI_URL"
fi
