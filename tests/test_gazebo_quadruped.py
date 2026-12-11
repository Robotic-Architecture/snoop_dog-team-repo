import xml.etree.ElementTree as ET
import numpy as np
import mujoco

from simulation.build_model import ROOT
from simulation.build_gazebo_quadruped import OUT


def test_gazebo_robot_has_articulated_legs_and_four_closed_loops():
    world=ET.parse(OUT).getroot().find('world')
    robot=world.find("model[@name='snoop']")
    joints=robot.findall('joint')
    assert len([j for j in joints if j.get('name','').startswith('motor_')])==12
    assert not any('wheel' in j.get('name','') for j in joints)
    assert world.find('physics/dart/solver/solver_type').text=='pgs'
    loops=[p for p in robot.findall('plugin') if p.get('name')=='gz::sim::systems::DetachableJoint']
    assert len(loops)==4
    controllers=[p for p in robot.findall('plugin') if p.get('name')=='gz::sim::systems::JointPositionController']
    assert len(controllers)==12
    assert {p.findtext('topic') for p in controllers}=={'/snoop/motor_targets'}
    assert {int(p.findtext('actuator_number')) for p in controllers}==set(range(12))
    assert all(p.findtext('use_actuator_msg')=='true' for p in controllers)
    for i in range(4):
        a=robot.find(f"link[@name='leg{i}_closure_dummy']/pose")
        b=robot.find(f"link[@name='leg{i}_closure_tip']/pose")
        np.testing.assert_allclose(np.fromstring(a.text,sep=' '),np.fromstring(b.text,sep=' '),atol=1e-10)


def test_gazebo_link_poses_match_mujoco_nominal_geometry():
    robot=ET.parse(OUT).getroot().find("world/model[@name='snoop']")
    model=mujoco.MjModel.from_xml_path(str(ROOT/'assets/robots/snoop/snoop.xml'))
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    origin=data.body('base').xpos.copy()
    for i in range(1,model.nbody):
        name=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,i)
        point=np.fromstring(robot.find(f"link[@name='{name}']/pose").text,sep=' ')[:3]
        np.testing.assert_allclose(point,data.xpos[i]-origin,atol=1e-9)
