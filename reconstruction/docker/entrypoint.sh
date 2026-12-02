#!/bin/bash
set -e

source /opt/ros/humble/setup.bash

cd /workspace/ros2_ws
if [ ! -d "install" ]; then
    colcon build --symlink-install
fi
source /workspace/ros2_ws/install/setup.bash

exec "$@"