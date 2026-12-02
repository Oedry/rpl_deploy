# teleop_min — image g1_teleop:humble (mission M-PACK v2).
# Calqué sur deploy/deploy_mujoco/docker/Dockerfile (branche de sauvegarde
# nom-de-ta-nouvelle-branche @ 140ec89) : MÊME base ros:humble, MÊMES dépendances
# système, MÊME entrypoint. DIFFÉRENCE : SANS torch (règle absolue M-PACK) —
# fastsac tourne en ONNX (onnxruntime), le torch CPU de la référence est retiré.
FROM ros:humble

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

# Dépendances système (identiques à la référence) + git pour le SDK Unitree :
#   - tf2_ros / sensor_msgs_py : conservés pour la convention ROS 2 du host
#   - xvfb + mesa : rendu logiciel (llvmpipe) sous xvfb-run, viewer GLFW sous X11
#   - libglib/libx : pygame (manette) et rendu
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip \
    git \
    ros-humble-tf2-ros \
    ros-humble-sensor-msgs-py \
    xvfb \
    libgl1 \
    libglx-mesa0 \
    libegl1 \
    libosmesa6 \
    libglib2.0-0 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Requirements teleop_min SANS torch (numpy/mujoco/onnxruntime/pygame pins = venv
# validé) + SDK Unitree unitree_sdk2py v1.0.1 (même pin que le venv, mode --robot).
COPY teleop_min/docker/requirements-docker.txt /tmp/requirements.txt
RUN pip3 install --no-cache-dir -r /tmp/requirements.txt

COPY teleop_min/docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENV ROS_DOMAIN_ID=0

# Le code du worktree est monté en volume (voir compose.yaml), pas copié :
# /workspace/rpl_teleop_min -> racine du worktree (contient teleop_min/, deploy/, ...)
WORKDIR /workspace/rpl_teleop_min

ENTRYPOINT ["/entrypoint.sh"]
# CMD par défaut : sim headless sous Xvfb avec enregistrement mp4.
# Mode interactif host (--view) : remplacer par
#   python3 teleop_min/run.py --sim --view
# et décommenter DISPLAY + /tmp/.X11-unix dans compose.yaml.
CMD ["xvfb-run", "-a", "python3", "teleop_min/run.py", "--sim", "--record", "teleop_min/logs/docker_run.mp4"]
