"""Gazebo arena with a simulated front camera; no hardware connection."""
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from snoop_bringup.project_env import project_environment


def start(context):
    share=Path(get_package_share_directory('snoop_bringup'))
    gzshare=Path(get_package_share_directory('ros_gz_sim'))
    description=(Path(get_package_share_directory('snoop_description'))/'urdf/snoop.urdf').read_text()
    headless=LaunchConfiguration('headless').perform(context).lower() in ('true','1','yes')
    gz_args=('-s -r --headless-rendering ' if headless else '-r ')+str(share/'worlds/arena_quadruped.sdf')
    gazebo=IncludeLaunchDescription(PythonLaunchDescriptionSource(str(gzshare/'launch/gz_sim.launch.py')),
                                    launch_arguments={'gz_args':gz_args}.items())
    bridge=Node(package='ros_gz_bridge',executable='parameter_bridge',output='screen',arguments=[
        '/snoop/camera/image@sensor_msgs/msg/Image[gz.msgs.Image',
        '/snoop/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
        '/model/snoop/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry',
        '/model/snoop/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V',
        '/world/snoop_arena/model/snoop/joint_state@sensor_msgs/msg/JointState[gz.msgs.Model',
        '/snoop/motor_targets@actuator_msgs/msg/Actuators]gz.msgs.Actuators',
        '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'],remappings=[('/model/snoop/tf','/tf'),
        ('/world/snoop_arena/model/snoop/joint_state','/snoop/gazebo_joint_states')])
    publisher=Node(package='robot_state_publisher',executable='robot_state_publisher',namespace='snoop',
                   parameters=[{'robot_description':description,'frame_prefix':'snoop/','use_sim_time':True}])
    joints=Node(package='snoop_bringup',executable='quadruped_controller',namespace='snoop',
                parameters=[{'use_sim_time':True}],additional_env=project_environment())
    rviz=Node(package='rviz2',executable='rviz2',arguments=['-d',str(share/'config/arena.rviz')],
              parameters=[{'use_sim_time':True}],condition=IfCondition(LaunchConfiguration('rviz')))
    return [gazebo,bridge,publisher,joints,rviz]


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument('headless',default_value='false'),
                              DeclareLaunchArgument('rviz',default_value='false'),OpaqueFunction(function=start)])
