from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    config_arg = DeclareLaunchArgument(
        'config_path', default_value='/workspace/config/real.yaml'
    )
    use_rgbd_arg = DeclareLaunchArgument(
        'use_rgbd', default_value='true'
    )

    config_path = LaunchConfiguration('config_path')
    use_rgbd = LaunchConfiguration('use_rgbd')

    return LaunchDescription([
        config_arg,
        use_rgbd_arg,
        Node(
            package='g1_reconstruction',
            executable='pointcloud_node',
            name='pointcloud_node',
            parameters=[{'config_path': config_path}],
            output='screen',
        ),
        Node(
            package='g1_reconstruction',
            executable='rgbd_node',
            name='rgbd_node',
            parameters=[{'config_path': config_path}],
            condition=IfCondition(use_rgbd),
            output='screen',
        ),
        Node(
            package='g1_reconstruction',
            executable='fusion_node',
            name='fusion_node',
            parameters=[{'config_path': config_path, 'use_rgbd': use_rgbd}],
            output='screen',
        ),
        Node(
            package='g1_reconstruction',
            executable='reconstruction_node',
            name='reconstruction_node',
            parameters=[{'config_path': config_path}],
            output='screen',
        ),
    ])