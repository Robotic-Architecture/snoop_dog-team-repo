from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
from pathlib import Path
from snoop_bringup.project_env import project_environment


def generate_launch_description():
    urdf=(Path(get_package_share_directory('snoop_description'))/'urdf/snoop.urdf').read_text()
    return LaunchDescription([
        DeclareLaunchArgument('namespace',default_value='snoop'),
        Node(package='robot_state_publisher',executable='robot_state_publisher',
             namespace=LaunchConfiguration('namespace'),
             parameters=[{'robot_description':urdf,
                          'frame_prefix':[LaunchConfiguration('namespace'),'/']}],output='screen'),
        Node(package='snoop_bringup',executable='state_bridge',namespace=LaunchConfiguration('namespace'),
             name='state_bridge',output='screen',additional_env=project_environment()),
    ])
