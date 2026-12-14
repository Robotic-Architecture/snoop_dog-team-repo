"""Start one backend and interface-only higher-level nodes; no real actuation."""
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def start(context):
    backend=LaunchConfiguration('backend').perform(context)
    if backend not in ('real','gazebo'):
        raise ValueError('backend must be real or gazebo')
    simulated=backend=='gazebo'
    mission=LaunchConfiguration('mission').perform(context)
    mission_enabled=mission in ('open_loop','replay')
    line_mode=mission in ('line_preview','line_follow')
    enable_rviz=LaunchConfiguration('rviz').perform(context).lower() in ('true','1','yes')
    components={
        'snoopdog_perception':['aruco_detector'],
        'snoopdog_localization':['aruco_localizer','state_estimator'],
        'snoopdog_navigation':['path_follower','open_loop_controller'],
        'snoopdog_control':['command_mux','locomotion_controller'],
        'snoopdog_turret':['turret_controller'],
        'snoopdog_engagement':['engagement_manager'],
        'snoopdog_mission':['mission_manager'],
        'snoopdog_safety':['safety_supervisor'],
        'snoopdog_teleop':['teleop_node'],
        'snoopdog_hardware':['camera_turret'],
    }
    if mission_enabled:
        # The timed mission neither detects markers nor estimates localization.
        components.pop('snoopdog_perception')
        components.pop('snoopdog_localization')
    if line_mode:
        components['snoopdog_perception']=['line_follower']
        components.pop('snoopdog_localization')
    if simulated:
        components['snoopdog_simulation']=['gazebo_backend']
    else:
        components['snoopdog_hardware'] += ['wavego_driver','camera_front','peripheral_driver']
    nodes=[]
    for package,names in components.items():
        for name in names:
            params={'use_sim_time':simulated}
            if name=='open_loop_controller':
                params.update({'enabled':mission_enabled, **{key:float(LaunchConfiguration(key).perform(context)) for key in (
                    'side_length','side_width','linear_speed','angular_speed','translation_duration','rotation_duration','translation_time_factor','rotation_time_factor','settle_duration','startup_duration')}})
                if mission=='replay':
                    params['sequence_file']=LaunchConfiguration('sequence_file').perform(context)
                    if not params['sequence_file']:
                        raise ValueError('mission:=replay requires sequence_file')
            elif name=='command_mux':
                params['enable_open_loop']=mission_enabled
                params['enable_navigation']=mission=='line_follow'
            elif name=='wavego_driver':
                params['enabled']=LaunchConfiguration('hardware_enabled').perform(context).lower() in ('true','1','yes')
                params['serial_port']=LaunchConfiguration('serial_port').perform(context)
            elif name=='camera_front':
                params['enabled']=line_mode
            elif name=='line_follower':
                params['motion_enabled']=mission=='line_follow'
                params['target_x']=float(LaunchConfiguration('line_target_x').perform(context))
                params['search_timeout']=float(LaunchConfiguration('line_search_timeout').perform(context))
                for key in ('correction_deadband', 'correction_duration', 'correction_interval', 'missing_tolerance'):
                    params[key]=float(LaunchConfiguration('line_'+key).perform(context))
            nodes.append(Node(package=package,executable=name,namespace='snoopdog',output='screen',parameters=[params]))
    if simulated and mission=='open_loop':
        nodes.append(Node(package='snoopdog_navigation',executable='square_observer',namespace='snoopdog',output='screen',
                          parameters=[{'use_sim_time':True, 'side_length':float(LaunchConfiguration('side_length').perform(context)), 'side_width':float(LaunchConfiguration('side_width').perform(context)),
                                       'report_path':LaunchConfiguration('report_path').perform(context)}]))
    if simulated:
        # Gazebo is resolved only on this branch: no Gazebo dependency on the Pi.
        share=Path(get_package_share_directory('snoop_bringup'))
        gui=LaunchConfiguration('gazebo_gui').perform(context).lower() in ('true','1','yes')
        nodes.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(str(share/'launch/arena.launch.py')),
            launch_arguments={'headless':'false' if gui else 'true','rviz':'false','namespace':'snoopdog'}.items()))
    else:
        urdf=(Path(get_package_share_directory('snoop_description'))/'urdf/snoop.urdf').read_text()
        nodes.append(Node(package='robot_state_publisher',executable='robot_state_publisher',namespace='snoopdog',
                          parameters=[{'robot_description':urdf,'frame_prefix':'snoop/','use_sim_time':False}],output='screen'))
    rviz=Path(get_package_share_directory('snoopdog_bringup'))/'config/snoopdog.rviz'
    if enable_rviz:
        nodes.append(Node(package='rviz2',executable='rviz2',arguments=['-d',str(rviz)],
                          parameters=[{'use_sim_time':simulated}]))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('backend',default_value='gazebo',choices=['real','gazebo']),
        DeclareLaunchArgument('mission',default_value='none',choices=['none','open_loop','replay','line_preview','line_follow']),
        DeclareLaunchArgument('line_target_x',default_value='0.22'),
        DeclareLaunchArgument('line_search_timeout',default_value='15.0'),
        DeclareLaunchArgument('line_correction_deadband',default_value='0.06'),
        DeclareLaunchArgument('line_correction_duration',default_value='0.18'),
        DeclareLaunchArgument('line_correction_interval',default_value='1.0'),
        DeclareLaunchArgument('line_missing_tolerance',default_value='0.90'),
        DeclareLaunchArgument('sequence_file',default_value=''),
        DeclareLaunchArgument('hardware_enabled',default_value='false'),
        DeclareLaunchArgument('serial_port',default_value='/dev/ttyAMA0'),
        DeclareLaunchArgument('side_length',default_value='1.56'),
        DeclareLaunchArgument('side_width',default_value='0.98'),
        DeclareLaunchArgument('linear_speed',default_value='0.1'),
        DeclareLaunchArgument('angular_speed',default_value='0.8'),
        DeclareLaunchArgument('translation_duration',default_value='0.0'),
        DeclareLaunchArgument('rotation_duration',default_value='0.0'),
        DeclareLaunchArgument('translation_time_factor',default_value='0.8'),
        DeclareLaunchArgument('rotation_time_factor',default_value='0.713014'),
        DeclareLaunchArgument('settle_duration',default_value='0.5'),
        DeclareLaunchArgument('startup_duration',default_value='3.0'),
        DeclareLaunchArgument('report_path',default_value=''),
        DeclareLaunchArgument('rviz',default_value='true'),
        DeclareLaunchArgument('gazebo_gui',default_value='true'),
        OpaqueFunction(function=start)])
