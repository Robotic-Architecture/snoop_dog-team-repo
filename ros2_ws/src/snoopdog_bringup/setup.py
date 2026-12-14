from setuptools import setup
name='snoopdog_bringup'
setup(name=name,version='0.1.0',packages=[name],
      data_files=[('share/ament_index/resource_index/packages',['resource/'+name]),
                  ('share/'+name,['package.xml']),
                  ('share/'+name+'/launch',['launch/snoopdog.launch.py','launch/real_view.launch.py']),
                  ('share/'+name+'/config',['config/snoopdog.rviz','config/real.rviz'])],
      install_requires=['setuptools'],zip_safe=True,maintainer='SnoopDog team',
      maintainer_email='maintainer@example.invalid',description='Backend selection for SnoopDog',license='MIT')
