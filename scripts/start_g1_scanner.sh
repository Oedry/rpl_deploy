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
# Le réseau host permet au publisher ROS 2 Leap lancé sur l'hôte de joindre
# le simulateur ; l'UI reste liée à 127.0.0.1.
#
# Usage :
#   ./scripts/start_g1_scanner.sh              # viewer MuJoCo (X11 requis)
#   HEADLESS=1 ./scripts/start_g1_scanner.sh   # sans viewer (rendu EGL seul)
# Variables utiles :
#   ROS_DOMAIN_ID (défaut 77), UI_PORT (défaut 8090), DURATION_SIM (défaut 0 = illimité)
# ============================================================
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${IMAGE:-g1_scan:m2}"
NAME="${NAME:-g1_scanner}"
ROS_DOMAIN="${ROS_DOMAIN_ID:-77}"
UI_PORT="${UI_PORT:-8090}"
HEADLESS="${HEADLESS:-0}"
OWNER_LABEL="io.rpl.g1-scanner.workspace"
CONTAINER_STARTED=0

log() { echo "[start_g1_scanner] $*"; }
die() { echo "[start_g1_scanner] ERREUR: $*" >&2; exit 1; }

is_legacy_container_for_this_worktree() {
    local image mounts
    image="$(docker inspect --format '{{.Config.Image}}' "$NAME")" || return 1
    [[ "$image" == "$IMAGE" ]] || return 1
    mounts="$(docker inspect --format \
        '{{range .Mounts}}{{.Source}}=>{{.Destination}};{{end}}' "$NAME")" \
        || return 1
    [[ "$mounts" == *"$REPO_DIR=>/rpl;"* ]]
}

cleanup_on_failure() {
    local rc=$?
    trap - EXIT
    if (( rc != 0 && CONTAINER_STARTED )); then
        log "échec du démarrage — nettoyage du conteneur créé par ce script"
        NAME="$NAME" IMAGE="$IMAGE" UI_PORT="$UI_PORT" "$SCRIPT_DIR/stop_g1_scanner.sh" \
            || log "ERREUR : nettoyage incomplet du conteneur $NAME"
    fi
    exit "$rc"
}
trap cleanup_on_failure EXIT

command -v docker >/dev/null || die "docker requis"
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image $IMAGE absente (docker build ou docker pull)"

if docker inspect "$NAME" >/dev/null 2>&1; then
    OWNER="$(docker inspect --format \
        '{{ index .Config.Labels "io.rpl.g1-scanner.workspace" }}' "$NAME")" \
        || die "impossible de vérifier le propriétaire du conteneur $NAME"
    if [[ "$OWNER" != "$REPO_DIR" ]]; then
        if [[ -z "$OWNER" ]] && is_legacy_container_for_this_worktree; then
            log "ancien conteneur reconnu par son image et son montage exact sur /rpl"
        else
            die "conteneur $NAME non géré par cette worktree ($OWNER) — refus de le supprimer"
        fi
    fi
    if docker ps --format '{{.Names}}' | grep -Fxq "$NAME"; then
        log "conteneur $NAME de cette worktree déjà actif — arrêt préalable"
        NAME="$NAME" IMAGE="$IMAGE" UI_PORT="$UI_PORT" "$SCRIPT_DIR/stop_g1_scanner.sh" \
            || die "échec de l'arrêt préalable du conteneur $NAME"
    else
        log "suppression de l'ancien conteneur arrêté $NAME de cette worktree"
        docker rm "$NAME" >/dev/null \
            || die "impossible de supprimer l'ancien conteneur $NAME"
    fi
fi

ENV_ARGS=(
    -e ROS_DOMAIN_ID="$ROS_DOMAIN" -e ROS_LOCALHOST_ONLY=1
    -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
    -e CYCLONEDDS_URI=/rpl/integration/config/cyclonedds.xml
    -e OMP_NUM_THREADS=1 -e ORT_NUM_THREADS=1
    -e PAD_ALLOW_NO_PAD=1 -e PAD_ROS2_BRIDGE=1 -e PAD_CMD_BRIDGE=1
    -e PAD_WATCHDOG_TIMEOUT_S=5.0 -e PAD_WZ_MAX_RAD_S=0.4
    -e PAD_SCENE=/rpl/deploy/deploy_mujoco/scene/rico_scene_g1_43dof_static.xml
    -e G1_SCENE_XML=/rpl/deploy/deploy_mujoco/scene/rico_scene_g1_43dof_static.xml
    -e PAD_MANIP_LOCK=0
    -e G1_OPERATOR_UI_PORT="$UI_PORT"
    -e RPL_OBSTACLES_JSON=
    -e G1_SCANNER_ROOT=/rpl/integration/scanner
    -e G1_SCAN_ACTION=scan_object_exec
    -e PYTHONDONTWRITEBYTECODE=1
    -e PYTHONPATH=/rpl/integration/scanner/ros_ws/src/g1_recon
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
docker run -d --name "$NAME" --label "$OWNER_LABEL=$REPO_DIR" \
    --network host --entrypoint /bin/bash "${ENV_ARGS[@]}" \
    "$IMAGE" -c 'sleep infinity' >/dev/null || die "échec docker run"
CONTAINER_STARTED=1
log "réseau host ROS 2 actif ; interface HTTP limitée à 127.0.0.1"

ROS_OVERLAY=/tmp/g1_scanner_ros_ws/install

log "vérification de la compatibilité setuptools / packaging..."

docker exec "$NAME" bash -c '
    set -e
    source /opt/ros/humble/setup.bash

    echo "Python :"
    python3 --version

    echo "Dépendances actuelles :"
    python3 -m pip show setuptools packaging || true

    if ! python3 -c "
import inspect
from packaging.utils import canonicalize_version
assert \"strip_trailing_zero\" in inspect.signature(canonicalize_version).parameters
"; then
        echo "Packaging incompatible : installation de packaging==24.2"
        python3 -m pip install --no-cache-dir packaging==24.2
    fi

    python3 -c "
import inspect
import packaging
import setuptools
from packaging.utils import canonicalize_version

print(\"setuptools:\", setuptools.__version__)
print(\"packaging:\", packaging.__version__)
print(\"signature:\", inspect.signature(canonicalize_version))

assert \"strip_trailing_zero\" in inspect.signature(canonicalize_version).parameters
print(\"Compatibilité packaging validée.\")
"
' || die "impossible de corriger ou vérifier packaging dans le conteneur"

log "construction de l'overlay ROS 2 depuis la worktree montée..."

docker exec "$NAME" bash -c \
    'source /opt/ros/humble/setup.bash && cd /rpl/integration/scanner/ros_ws && \
     colcon --log-base /tmp/g1_scanner_ros_ws/log build --base-paths src \
       --packages-select g1_interfaces \
       --build-base /tmp/g1_scanner_ros_ws/build \
       --install-base /tmp/g1_scanner_ros_ws/install \
       --symlink-install' \
    || die "échec de construction de l'overlay ROS 2"

exec_in() { docker exec "$NAME" bash -c "source /opt/ros/humble/setup.bash && source $ROS_OVERLAY/setup.bash && cd /rpl && $*"; }
wait_for() { # wait_for <description> <timeout_s> <commande de test>
    local desc="$1" tmo="$2" cmd="$3" t0 last_error=""
    t0=$(date +%s)
    while :; do
        if last_error="$(bash -c "$cmd" 2>&1)"; then
            log "OK : $desc"
            return 0
        fi
        if ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
            log "dernier échec de la sonde : ${last_error:-aucune sortie}"
            docker logs --tail 80 "$NAME" 2>&1 || true
            die "$desc — conteneur mort"
        fi
        if (( $(date +%s) - t0 > tmo )); then
            log "ÉCHEC : $desc après ${tmo}s"
            log "dernier échec de la sonde : ${last_error:-aucune sortie}"
            docker exec "$NAME" bash -c '
                for f in /tmp/g1_sim.log /tmp/g1_scanmgr.log /tmp/g1_mission.log /tmp/g1_ui.log; do
                    printf "\n--- %s ---\n" "$f"
                    if test -r "$f"; then tail -n 60 "$f"; else echo "journal absent"; fi
                done' 2>&1 || true
            docker logs --tail 80 "$NAME" 2>&1 || true
            die "$desc"
        fi
        sleep 2
    done
}

# ---- 1. simulateur RPL (run_sim = MuJoCo + ONNX + ponts M3 + M4)
log "démarrage du simulateur G1 sur RICO (43 DoF + mains Leap, ponts M3+M4)..."
docker exec -d "$NAME" bash -c \
    "source /opt/ros/humble/setup.bash && source $ROS_OVERLAY/setup.bash && cd /rpl && \
     $SIM_PREFIX python3 deploy/deploy_mujoco/run_sim.py configs/rpl_lane_43dof.yaml --only all \
     > /tmp/g1_sim.log 2>&1"
wait_for "scène MuJoCo chargée et pont M3 actif" 120 \
    "docker exec $NAME grep -q 'pont ROS 2 actif' /tmp/g1_sim.log"
wait_for "configuration 43 DoF et scène RICO actives" 30 \
    "docker exec $NAME grep -Fq 'configs/rpl_lane_43dof.yaml' /tmp/g1_sim.log && docker exec $NAME grep -Fq 'rico_scene_g1_43dof_static.xml' /tmp/g1_sim.log"
wait_for "14 actionneurs des mains indexés" 30 \
    "docker exec $NAME grep -Fq '14 actionneurs de doigts Dex3-1 indexés.' /tmp/g1_sim.log"
wait_for "contrôleur Leap initialisé" 30 \
    "docker exec $NAME grep -Fq 'En écoute sur /leap_motion/{left,right}/{fingers,wrist_pose}' /tmp/g1_sim.log"
wait_for "pont M4 (commande) actif" 30 \
    "docker exec $NAME grep -q 'pont de commande actif' /tmp/g1_sim.log"
wait_for "simulation prête (boucle physique en cours)" 60 \
    "docker exec $NAME grep -q 'Simulation prête' /tmp/g1_sim.log"

# ---- 2. scan_manager (action déplacée : la façade M5 sert /scan_object)
log "démarrage du scan_manager (action scan_object_exec)..."
docker exec -d "$NAME" bash -c \
    "source /opt/ros/humble/setup.bash && source $ROS_OVERLAY/setup.bash && \
     cd /rpl && python3 -m g1_recon.scan_manager > /tmp/g1_scanmgr.log 2>&1"
wait_for "scan_manager actif" 60 \
    "docker exec $NAME bash -c 'source /opt/ros/humble/setup.bash && source $ROS_OVERLAY/setup.bash && ros2 node list 2>/dev/null | grep -q scan_manager'"

# ---- 3. orchestrateur de mission (façade /scan_object + FSM M5)
log "démarrage de l'orchestrateur de mission (façade /scan_object)..."
docker exec -d "$NAME" bash -c \
    "source /opt/ros/humble/setup.bash && source $ROS_OVERLAY/setup.bash && \
     cd /rpl && python3 integration/ros2/m5_mission_node.py \
     --config integration/config/mission_m5.yaml > /tmp/g1_mission.log 2>&1"
wait_for "orchestrateur de mission prêt (FSM IDLE)" 60 \
    "docker exec $NAME grep -q 'orchestrateur de mission prêt' /tmp/g1_mission.log"

# ---- 4. UI opérateur (HTTP :8090, page console G1 Scanner)
log "démarrage de l'UI opérateur (port ${UI_PORT})..."
docker exec -d "$NAME" bash -c \
    "source /opt/ros/humble/setup.bash && source $ROS_OVERLAY/setup.bash && \
     cd /rpl && python3 -m g1_recon.operator_ui > /tmp/g1_ui.log 2>&1"
wait_for "UI opérateur répond depuis l'hôte sur :${UI_PORT} avec un JSON valide" 60 \
    "python3 '$SCRIPT_DIR/check_g1_scanner_http.py' status --url 'http://127.0.0.1:${UI_PORT}'"

# ---- 5. vérification des flux de perception (réception réelle)
wait_for "flux caméra complet reçu et vivant dans l'UI" 120 \
    "python3 '$SCRIPT_DIR/check_g1_scanner_http.py' camera --url 'http://127.0.0.1:${UI_PORT}'"
wait_for "flux MJPEG fournit une frame JPEG complète" 60 \
    "python3 '$SCRIPT_DIR/check_g1_scanner_http.py' mjpeg --url 'http://127.0.0.1:${UI_PORT}'"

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
