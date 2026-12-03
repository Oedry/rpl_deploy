from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    config_arg = DeclareLaunchArgument(
        'config_path', default_value='/workspace/config/mujoco.yaml'
    )
    # use_sim_time : false par défaut (comportement inchangé). true = tous les
    # noeuds utilisent /clock (publiée par la sim avec SIM_USE_SIM_TIME=1).
    use_sim_time_arg = DeclareLaunchArgument(
        'use_sim_time', default_value='false',
        description="Utiliser l'horloge de simulation (/clock) dans tous les noeuds"
    )
    use_rgbd_arg = DeclareLaunchArgument(
        'use_rgbd', default_value='false', description='Activer la D435i en plus du MID360'
    )
    projection_debug_arg = DeclareLaunchArgument(
        'projection_debug', default_value='false',
        description='Node de debug : projette les points LiDAR dans l\'image caméra'
    )

    config_path = LaunchConfiguration('config_path')
    use_sim_time = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    use_rgbd = LaunchConfiguration('use_rgbd')
    projection_debug = LaunchConfiguration('projection_debug')

    return LaunchDescription([
        config_arg,
        use_sim_time_arg,
        use_rgbd_arg,
        projection_debug_arg,
        Node(
            package='g1_reconstruction',
            executable='pointcloud_node',
            name='pointcloud_node',
            parameters=[{'config_path': config_path, 'use_sim_time': use_sim_time}],
            output='screen',
        ),
        Node(
            package='g1_reconstruction',
            executable='rgbd_node',
            name='rgbd_node',
            parameters=[{'config_path': config_path, 'use_sim_time': use_sim_time}],
            condition=IfCondition(use_rgbd),
            output='screen',
        ),
        Node(
            package='g1_reconstruction',
            executable='lidar_projection_debug',
            name='lidar_projection_debug',
            parameters=[{'config_path': config_path, 'use_sim_time': use_sim_time}],
            condition=IfCondition(projection_debug),
            output='screen',
        ),
        Node(
            package='g1_reconstruction',
            executable='fusion_node',
            name='fusion_node',
            parameters=[{'config_path': config_path, 'use_sim_time': use_sim_time, 'use_rgbd': use_rgbd}],
            output='screen',
        ),
        Node(
            package='g1_reconstruction',
            executable='reconstruction_node',
            name='reconstruction_node',
            parameters=[{'config_path': config_path, 'use_sim_time': use_sim_time}],
            output='screen',
        ),
    ])