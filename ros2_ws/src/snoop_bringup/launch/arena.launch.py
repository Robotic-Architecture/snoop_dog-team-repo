"""Gazebo arena with a simulated front camera; no hardware connection."""
import os
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, SetEnvironmentVariable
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
    namespace=LaunchConfiguration('namespace').perform(context).strip('/')
    if not namespace:
        raise ValueError('namespace must not be empty')
    prefix='/'+namespace
    canonical=namespace!='snoop'
    gz_args=('-s -r --headless-rendering ' if headless else '-r ')+str(share/'worlds/arena_quadruped.sdf')
    gazebo=IncludeLaunchDescription(PythonLaunchDescriptionSource(str(gzshare/'launch/gz_sim.launch.py')),
                                    launch_arguments={'gz_args':gz_args}.items())
    bridge=Node(package='ros_gz_bridge',executable='parameter_bridge',output='screen',arguments=[
        '/snoop/camera/image@sensor_msgs/msg/Image[gz.msgs.Image',
        '/snoop/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
        '/model/snoop/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry',
        '/snoop/imu@sensor_msgs/msg/Imu[gz.msgs.IMU',
        '/world/snoop_arena/model/snoop/joint_state@sensor_msgs/msg/JointState[gz.msgs.Model',
        '/snoop/motor_targets@actuator_msgs/msg/Actuators]gz.msgs.Actuators',
        '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'],remappings=[
        ('/world/snoop_arena/model/snoop/joint_state',prefix+'/gazebo_joint_states'),
        ('/snoop/motor_targets',prefix+'/motor_targets'),
        ('/snoop/imu',prefix+'/imu/data_raw'),
        ('/snoop/camera/image',prefix+'/camera/front/sim_raw'),
        ('/snoop/camera/camera_info',prefix+('/camera/front/camera_info' if canonical else '/camera/camera_info'))])
    publisher=Node(package='robot_state_publisher',executable='robot_state_publisher',namespace=namespace,
                   parameters=[{'robot_description':description,'frame_prefix':'snoop/','use_sim_time':True}])
    remappings=[('/snoop/cmd_vel',prefix+'/cmd_vel'),('/snoop/motor_targets',prefix+'/motor_targets'),
                ('/snoop/joint_states',prefix+'/joint_states'),('/snoop/gazebo_joint_states',prefix+'/gazebo_joint_states')]
    remappings += [('/snoop/motor_%d/cmd_pos'%i,prefix+'/motor_%d/cmd_pos'%i) for i in range(12)]
    joints=Node(package='snoop_bringup',executable='quadruped_controller',namespace=namespace,
                remappings=remappings,parameters=[{'use_sim_time':True}],additional_env=project_environment())
    rviz=Node(package='rviz2',executable='rviz2',arguments=['-d',str(share/'config/arena.rviz')],
              parameters=[{'use_sim_time':True}],condition=IfCondition(LaunchConfiguration('rviz')))
    arena=Node(package='snoop_bringup',executable='arena_markers',output='screen',parameters=[{'use_sim_time':True}])
    localization=Node(package='snoop_bringup',executable='tag_localization',namespace=namespace,
        remappings=[('camera/front/image_raw',prefix+'/camera/front/image_raw'),
                    ('camera/front/camera_info',prefix+('/camera/front/camera_info' if canonical else '/camera/camera_info'))],
        parameters=[{'use_sim_time':True, 'tag_size_m':.08}])
    gate=Node(package='snoop_bringup',executable='camera_gate',namespace=namespace,output='screen',parameters=[{'use_sim_time':True}])
    root=project_environment()['PYTHONPATH'].split(os.pathsep)[0]
    resource_path=os.pathsep.join(filter(None, (root, os.environ.get('GZ_SIM_RESOURCE_PATH', ''))))
    return [SetEnvironmentVariable('GZ_SIM_RESOURCE_PATH', resource_path),gazebo,bridge,publisher,joints,arena,gate,localization,rviz]


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument('headless',default_value='false'),
                              DeclareLaunchArgument('rviz',default_value='false'),
                              DeclareLaunchArgument('namespace',default_value='snoop'),OpaqueFunction(function=start)])
