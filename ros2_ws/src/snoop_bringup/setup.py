from setuptools import setup
package_name='snoop_bringup'
setup(name=package_name, version='0.0.1', packages=[package_name],
      data_files=[('share/ament_index/resource_index/packages',['resource/'+package_name]),
                  ('share/'+package_name,['package.xml']),
                  ('share/'+package_name+'/launch',['launch/simulation.launch.py','launch/arena.launch.py']),
                  ('share/'+package_name+'/worlds',['worlds/arena.sdf','worlds/arena_quadruped.sdf']),
                  ('share/'+package_name+'/config',['config/arena.rviz'])],
      install_requires=['setuptools'], zip_safe=True,
      maintainer='SnoopDog project',maintainer_email='maintainer@example.invalid',
      description='Simulation-only Snoop state bridge',license='MIT',
      entry_points={'console_scripts':['state_bridge = snoop_bringup.state_bridge:main',
                                       'arena_joint_states = snoop_bringup.arena_joint_states:main',
                                       'quadruped_controller = snoop_bringup.quadruped_controller:main',
                                       'arena_markers = snoop_bringup.arena_markers:main',
                                       'camera_gate = snoop_bringup.camera_gate:main', 'tag_localization = snoop_bringup.tag_localization:main']})
