"""PC view of the real robot's ROS topics; no hardware driver on the PC."""
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    config=Path(get_package_share_directory('snoopdog_bringup'))/'config/real.rviz'
    return LaunchDescription([
        DeclareLaunchArgument('teleop',default_value='false'),
        Node(package='rviz2',executable='rviz2',arguments=['-d',str(config)],output='screen',parameters=[{'use_sim_time':False}]),
        Node(package='snoopdog_teleop',executable='teleop_node',namespace='snoopdog',output='screen',parameters=[{'use_sim_time':False}],condition=IfCondition(LaunchConfiguration('teleop'))),
    ])
