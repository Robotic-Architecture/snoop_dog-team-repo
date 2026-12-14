from setuptools import setup
name='snoopdog_simulation'
setup(name=name, version='0.1.0', packages=[name], data_files=[('share/ament_index/resource_index/packages',['resource/'+name]),('share/'+name,['package.xml']),('share/'+name+'/config',['config/default.yaml'])], install_requires=['setuptools'], zip_safe=True, maintainer='SnoopDog team', maintainer_email='maintainer@example.invalid', description='SnoopDog simulation architecture placeholders', license='MIT', entry_points={'console_scripts':['gazebo_backend = snoopdog_simulation.gazebo_backend:main']})
