from setuptools import setup
name='snoopdog_perception'
setup(name=name, version='0.1.0', packages=[name], data_files=[('share/ament_index/resource_index/packages',['resource/'+name]),('share/'+name,['package.xml']),('share/'+name+'/config',['config/default.yaml'])], install_requires=['setuptools'], zip_safe=True, maintainer='SnoopDog team', maintainer_email='maintainer@example.invalid', description='SnoopDog perception architecture placeholders', license='MIT', entry_points={'console_scripts':['aruco_detector = snoopdog_perception.aruco_detector:main']})
