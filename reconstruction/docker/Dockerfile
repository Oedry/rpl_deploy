FROM osrf/ros:humble-desktop-full

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

# Dépendances système et ROS 2
RUN apt-get update && apt-get install -y \
    python3-pip \
    python3-colcon-common-extensions \
    ros-humble-tf2-ros \
    ros-humble-tf2-sensor-msgs \
    ros-humble-cv-bridge \
    ros-humble-message-filters \
    libgl1-mesa-glx \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Installation d'Open3D et NumPy (compatible ROS 2 Humble)
RUN pip3 install --no-cache-dir \
    "numpy<2.0" \
    open3d==0.18.0 \
    pyyaml

WORKDIR /workspace

# Entrypoint automatique sourçant ROS 2 et le workspace local
RUN echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc && \
    echo "[ -f /workspace/ros2_ws/install/setup.bash ] && source /workspace/ros2_ws/install/setup.bash" >> ~/.bashrc

COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]