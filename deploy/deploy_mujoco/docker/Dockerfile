FROM ros:humble

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

# Dépendances système + ROS 2 pour le bridge ros2_sensors.py :
#   - tf2_ros / sensor_msgs_py (TransformBroadcaster, create_cloud_xyz32)
#   - xvfb + mesa : le viewer GLFW de mujoco.viewer.launch_passive a besoin
#     d'un affichage ; Xvfb fournit un display virtuel (rendu logiciel llvmpipe)
#   - libglib/libx : opencv-python et pygame
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip \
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

# torch CPU d'abord (requirements.txt ne l'épingle pas sur la roue CPU) ;
# ensuite -r requirements.txt verra torch>=2.0 déjà satisfait.
COPY deploy/deploy_mujoco/docker/requirements-docker.txt /tmp/requirements.txt
RUN pip3 install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip3 install --no-cache-dir -r /tmp/requirements.txt

COPY deploy/deploy_mujoco/docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENV ROS_DOMAIN_ID=0

# Le code du projet est monté en volume (voir compose.yaml), pas copié :
# /workspace/rpl_deploy  ->  racine du dépôt (contient legged_gym/, deploy/, ...)
WORKDIR /workspace/rpl_deploy/deploy/deploy_mujoco

ENTRYPOINT ["/entrypoint.sh"]
CMD ["xvfb-run", "-a", "python3", "run_sim.py", "configs/rpl_lane_43dof.yaml", "--only", "locomotion"]
