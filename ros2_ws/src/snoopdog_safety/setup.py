from setuptools import setup
name='snoopdog_safety'
setup(name=name, version='0.1.0', packages=[name], data_files=[('share/ament_index/resource_index/packages',['resource/'+name]),('share/'+name,['package.xml']),('share/'+name+'/config',['config/default.yaml'])], install_requires=['setuptools'], zip_safe=True, maintainer='SnoopDog team', maintainer_email='maintainer@example.invalid', description='SnoopDog safety architecture placeholders', license='MIT', entry_points={'console_scripts':['safety_supervisor = snoopdog_safety.safety_supervisor:main']})
