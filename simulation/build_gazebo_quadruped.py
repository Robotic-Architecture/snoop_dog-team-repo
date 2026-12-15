"""Experimental articulated Gazebo quadruped generated from the Snoop MJCF.

Each closed linkage is represented by a revolute dummy plus a runtime weld.
Masses, geometry and actuator parameters inherit the provisional MJCF, not a
physical identification of this particular robot.
"""
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from simulation.build_model import ROOT, SERVO_STALL_TORQUE_NM, SERVO_POSITION_KP, SERVO_POSITION_KD
from simulation.build_gazebo_arena import WORLD, SPAWN_XY, SPAWN_YAW, child, pose

OUT=ROOT/'ros2_ws/src/snoop_bringup/worlds/arena_quadruped.sdf'


def transform(p, rotation):
    return pose((*p,*Rotation.from_matrix(rotation).as_euler('xyz')))


def add_inertia(link, mass, inertia, position=(0,0,0), quaternion=(1,0,0,0)):
    element=child(link,'inertial');child(element,'mass',float(mass))
    w,x,y,z=quaternion
    child(element,'pose',pose((*position,*Rotation.from_quat([x,y,z,w]).as_euler('xyz'))))
    matrix=child(element,'inertia')
    for key,value in [('ixx',inertia[0]),('iyy',inertia[1]),('izz',inertia[2]),('ixy',0),('ixz',0),('iyz',0)]:
        child(matrix,key,float(value))


def add_joint(robot,name,parent,link,axis,lower=-1e16,upper=1e16,effort=None):
    joint=child(robot,'joint',name=name,type='revolute')
    child(joint,'parent',parent);child(joint,'child',link)
    child(joint,'pose','0 0 0 0 0 0',relative_to=link)
    spec=child(joint,'axis');child(spec,'xyz',pose(axis))
    limits=child(spec,'limit');child(limits,'lower',lower);child(limits,'upper',upper)
    if effort is not None:child(limits,'effort',effort)
    dynamics=child(spec,'dynamics');child(dynamics,'damping','.01')


def build():
    document=ET.parse(WORLD);world=document.getroot().find('world')
    old=world.find("model[@name='snoop']");world.remove(old)
    # DART's default Dantzig solver locks this planar closed-chain model.
    # PGS preserves the loop mobility; parameters remain provisional.
    physics=child(world,'physics',name='closed_chain',type='dart')
    # Small, lightweight links driven by torque-limited servos need a finer
    # integration step than the default 1 ms used for the arena proxy.
    child(physics,'max_step_size','.0002')
    solver=child(child(physics,'dart'),'solver');child(solver,'solver_type','pgs')
    source=mujoco.MjModel.from_xml_path(str(ROOT/'assets/robots/snoop/snoop.xml'))
    data=mujoco.MjData(source);mujoco.mj_forward(source,data)
    base_id=source.body('base').id;base_origin=data.xpos[base_id].copy()
    robot=child(world,'model',name='snoop');child(robot,'pose',pose((*SPAWN_XY,base_origin[2],0,0,SPAWN_YAW)))
    for bid in range(1,source.nbody):
        name=mujoco.mj_id2name(source,mujoco.mjtObj.mjOBJ_BODY,bid)
        link=child(robot,'link',name=name)
        rotation=data.xmat[bid].reshape(3,3)
        child(link,'pose',transform(data.xpos[bid]-base_origin,rotation))
        add_inertia(link,source.body_mass[bid],source.body_inertia[bid],source.body_ipos[bid],source.body_iquat[bid])
        for gid in range(source.ngeom):
            if source.geom_bodyid[gid]!=bid:continue
            xyz=rotation.T@(data.geom_xpos[gid]-data.xpos[bid])
            orient=rotation.T@data.geom_xmat[gid].reshape(3,3)
            size=source.geom_size[gid];kind=source.geom_type[gid]
            for tag in ('visual','collision'):
                if bid==base_id and tag=='visual':
                    continue
                elem=child(link,tag,name=f'{tag}_{gid}');child(elem,'pose',transform(xyz,orient))
                geometry=child(elem,'geometry')
                if kind==mujoco.mjtGeom.mjGEOM_BOX:child(child(geometry,'box'),'size',pose(2*size))
                elif kind==mujoco.mjtGeom.mjGEOM_SPHERE:child(child(geometry,'sphere'),'radius',size[0])
                elif kind==mujoco.mjtGeom.mjGEOM_CAPSULE:
                    capsule=child(geometry,'capsule');child(capsule,'radius',size[0]);child(capsule,'length',2*size[1])
                else:raise ValueError(f'unsupported geom {kind}')
                if tag=='visual':
                    material=child(elem,'material');color=' '.join(map(str,source.geom_rgba[gid]))
                    child(material,'ambient',color);child(material,'diffuse',color)
        if bid==base_id:
            # Local classic-WAVEGO body mesh is a visual approximation only.
            ref=ROOT/'assets/meshes/wavego_base_link.STL'
            visual=child(link,'visual',name='classic_wavego_body');child(visual,'pose','0 0 -.024 0 0 0')
            mesh=child(child(visual,'geometry'),'mesh');child(mesh,'uri','file://assets/meshes/'+ref.name)
            material=child(visual,'material');child(material,'ambient','.4 .43 .48 1');child(material,'diffuse','.6 .64 .7 1')
        if bid!=base_id:
            jid=source.body_jntadr[bid]
            jname=mujoco.mj_id2name(source,mujoco.mjtObj.mjOBJ_JOINT,jid)
            parent=mujoco.mj_id2name(source,mujoco.mjtObj.mjOBJ_BODY,source.body_parentid[bid])
            lower,upper=source.jnt_range[jid] if source.jnt_limited[jid] else (-1e16,1e16)
            # WAVEGO Pro wiki stall figure selected by the user; not a
            # continuous rating or an identified servo model.
            add_joint(robot,jname,parent,name,source.jnt_axis[jid],lower,upper,
                      SERVO_STALL_TORQUE_NM if jname.startswith('motor_') else None)
    for leg in range(4):
        knee=data.site(f'shank_knee_{leg}').xpos-base_origin
        rot=data.body(f'leg{leg}_shank').xmat.reshape(3,3)
        for suffix in ('dummy','tip'):
            name=f'leg{leg}_closure_{suffix}';link=child(robot,'link',name=name)
            child(link,'pose',transform(knee,rot));add_inertia(link,.00001,[1e-9]*3)
        add_joint(robot,f'leg{leg}_closure_hinge',f'leg{leg}_rod',f'leg{leg}_closure_dummy',(0,1,0))
        fixed=child(robot,'joint',name=f'leg{leg}_closure_tip_fixed',type='fixed')
        child(fixed,'parent',f'leg{leg}_shank');child(fixed,'child',f'leg{leg}_closure_tip')
        joint=child(robot,'plugin',filename='gz-sim-detachable-joint-system',name='gz::sim::systems::DetachableJoint')
        child(joint,'parent_link',f'leg{leg}_closure_tip');child(joint,'child_model','snoop');child(joint,'child_link',f'leg{leg}_closure_dummy')
    for i in range(12):
        controller=child(robot,'plugin',filename='gz-sim-joint-position-controller-system',name='gz::sim::systems::JointPositionController')
        child(controller,'joint_name',f'motor_{i}');child(controller,'topic','/snoop/motor_targets')
        # Send one complete target vector, as the servo bus sync-write does.
        child(controller,'use_actuator_msg','true');child(controller,'actuator_number',str(i))
        # A provisional numerical servo response, still awaiting identification.
        child(controller,'p_gain',str(SERVO_POSITION_KP));child(controller,'i_gain','0');child(controller,'d_gain',str(SERVO_POSITION_KD))
        child(controller,'cmd_max',str(SERVO_STALL_TORQUE_NM));child(controller,'cmd_min',str(-SERVO_STALL_TORQUE_NM))
    joint_states=child(robot,'plugin',filename='gz-sim-joint-state-publisher-system',name='gz::sim::systems::JointStatePublisher')
    child(joint_states,'update_rate','100')
    odom=child(robot,'plugin',filename='gz-sim-odometry-publisher-system',name='gz::sim::systems::OdometryPublisher')
    child(odom,'odom_frame','snoop/odom');child(odom,'robot_base_frame','snoop/base_link');child(odom,'dimensions','3')
    base=robot.find("link[@name='base']")
    imu=child(base,'sensor',name='imu',type='imu');child(imu,'always_on','true');child(imu,'update_rate','100');child(imu,'topic','/snoop/imu');child(imu,'imu')
    camera=child(base,'sensor',name='front_camera',type='camera');child(camera,'pose','.105 0 .015 0 0 0')
    child(camera,'topic','/snoop/camera/image');child(camera,'always_on','true');child(camera,'update_rate','20')
    cam=child(camera,'camera');child(cam,'horizontal_fov','1.3962634')
    image=child(cam,'image');child(image,'width','640');child(image,'height','480');child(image,'format','R8G8B8')
    clip=child(cam,'clip');child(clip,'near','.02');child(clip,'far','5')
    ET.indent(document.getroot(),space='  ');document.write(OUT,encoding='unicode',xml_declaration=True)
    return OUT


if __name__=='__main__':print(build())
