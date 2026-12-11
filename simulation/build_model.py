"""Generate a provisional closed-chain MuJoCo model from stock linkage geometry.

This is not a measured WAVEGO Pro digital twin: body dimensions, inertia,
mounting, motors and collisions are placeholders. Never deploy from this model.
"""
from pathlib import Path
import math
import xml.etree.ElementTree as ET

from simulation.geometry import BACK, FORE, RADIANS_PER_TICK
from simulation.telemetry import SIGNS
import yaml

ROOT = Path(__file__).resolve().parents[1]
# T705 returned these nominal targets with the recorded calibration, 2026-12-09.
NOMINAL = (467,540,709,358,467,439,517,455,333,689,642,526)
WIGGLE = (2,3,8,9)
# Shared *provisional* simulation parameters, not measured on Snoop. The user
# selected the WAVEGO Pro wiki's 5.2 kgf.cm stall figure; the separate SC09
# product page lists 2.3 kgf.cm. Neither is a continuous rating.
SERVO_STALL_TORQUE_NM = .5099458
SERVO_POSITION_KP = 10.
SERVO_POSITION_KD = .03
SERVO_NO_LOAD_RAD_S = 10.47


def quat_y(theta):
    return f'{math.cos(theta/2):.12g} 0 {math.sin(theta/2):.12g} 0'


def quat_x(theta):
    return f'{math.cos(theta/2):.12g} {math.sin(theta/2):.12g} 0 0'


def generate():
    cal = yaml.safe_load((ROOT/'calibration/servos.yaml').read_text())
    z = cal['zero_ticks']
    q = [SIGNS[i]*(NOMINAL[i]-z[i])*RADIANS_PER_TICK for i in range(12)]
    model = ET.Element('mujoco', model='snoop_provisional_closed_chain')
    ET.SubElement(model, 'compiler', angle='radian', autolimits='true')
    ET.SubElement(model, 'option', timestep='.002', gravity='0 0 -9.81', integrator='implicitfast')
    default=ET.SubElement(model,'default')
    ET.SubElement(default,'joint', damping='.01', armature='.0001')
    # Robot links collide with terrain; self-collisions are deliberately
    # disabled pending measured geometry and validated exclusion pairs.
    ET.SubElement(default,'geom', friction='.8 .01 .001', condim='3',contype='2',conaffinity='1')
    world=ET.SubElement(model,'worldbody')
    ET.SubElement(world,'geom',name='ground',type='plane',size='2 2 .1',rgba='.35 .35 .35 1',contype='1',conaffinity='2')
    base=ET.SubElement(world,'body',name='base',pos='0 0 .104')
    ET.SubElement(base,'freejoint',name='root')
    # 0.37 + four 0.046 kg legs = 0.554 kg, a classic WAVEGO model
    # reference, explicitly not a Snoop measurement.
    ET.SubElement(base,'geom',name='body',type='box',size='.065 .035 .018',mass='.37',rgba='.2 .3 .4 1')
    ET.SubElement(base,'site',name='imu',size='.002')
    equal=ET.SubElement(model,'equality'); motor_joints={}
    # Locations and left/right mounting are provisional, not verified on Snoop.
    for leg,(x,y) in enumerate(((.055,.035),(-.055,.035),(.055,-.035),(-.055,-.035))):
        side=1 if y>0 else -1
        hip=ET.SubElement(base,'body',name=f'leg{leg}_hip',pos=f'{x} {y} 0',
                          quat=quat_x(side*q[WIGGLE[leg]]))
        wig=f'motor_{WIGGLE[leg]}'
        ET.SubElement(hip,'joint',name=wig,type='hinge',axis=f'{side} 0 0',range='-.5 .5')
        motor_joints[WIGGLE[leg]]=wig
        ET.SubElement(hip,'geom',type='sphere',size='.009',mass='.015')
        f,b=q[FORE[leg]],q[BACK[leg]]
        # Circle intersection on the stock nominal branch, coordinates x/down.
        ax,ay=-.0061-.04*math.sin(f),.04*math.cos(f)
        bx,by=.0061+.04*math.sin(b),.04*math.cos(b)
        dx,dy=bx-ax,by-ay; r=math.hypot(dx,dy)
        along=(.04**2-.0398153**2+r*r)/(2*r)
        h=math.sqrt(.04**2-along**2)
        kx,ky=ax+along*dx/r-h*dy/r,ay+along*dy/r+h*dx/r
        rod_angle=math.atan2(-(kx-ax),ky-ay)
        shank_angle=math.atan2(-(kx-bx),ky-by)
        lateral=side*.01915
        # Firmware linkage x points toward the front of the robot.  The
        # analytical linkage coordinates above use the opposite x direction;
        # reflect the mechanism when placing it in the ROS +x-forward frame.
        fore=ET.SubElement(hip,'body',name=f'leg{leg}_fore',pos=f'.0061 {lateral} 0',quat=quat_y(-f))
        j=f'motor_{FORE[leg]}'; motor_joints[FORE[leg]]=j
        ET.SubElement(fore,'joint',name=j,type='hinge',axis='0 -1 0',range='-.8 .8')
        ET.SubElement(fore,'geom',type='capsule',fromto='0 0 0 0 0 -.04',size='.003',mass='.006')
        rod=ET.SubElement(fore,'body',name=f'leg{leg}_rod',pos='0 0 -.04',quat=quat_y(f-rod_angle))
        ET.SubElement(rod,'joint',name=f'passive_{leg}_rod',type='hinge',axis='0 -1 0')
        ET.SubElement(rod,'geom',type='capsule',fromto='0 0 0 0 0 -.04',size='.0025',mass='.004')
        ET.SubElement(rod,'site',name=f'rod_knee_{leg}',pos='0 0 -.04',size='.001')
        back=ET.SubElement(hip,'body',name=f'leg{leg}_back',pos=f'-.0061 {lateral} 0',quat=quat_y(b))
        j=f'motor_{BACK[leg]}'; motor_joints[BACK[leg]]=j
        ET.SubElement(back,'joint',name=j,type='hinge',axis='0 1 0',range='-.8 .8')
        ET.SubElement(back,'geom',type='capsule',fromto='0 0 0 0 0 -.04',size='.003',mass='.006')
        shank=ET.SubElement(back,'body',name=f'leg{leg}_shank',pos='0 0 -.04',quat=quat_y(-shank_angle-b))
        ET.SubElement(shank,'joint',name=f'passive_{leg}_shank',type='hinge',axis='0 -1 0')
        ET.SubElement(shank,'geom',type='capsule',fromto='0 0 0 0 0 -.0715903',size='.003',mass='.008')
        ET.SubElement(shank,'geom',type='capsule',fromto='0 0 -.0715903 -.0308076 0 -.0715903',size='.003',mass='.004')
        ET.SubElement(shank,'site',name=f'shank_knee_{leg}',pos='0 0 -.0398153',size='.001')
        ET.SubElement(shank,'geom',name=f'foot_{leg}',type='sphere',pos='-.0308076 0 -.0715903',size='.006',mass='.003',rgba='.1 .1 .1 1')
        ET.SubElement(equal,'connect',name=f'loop_{leg}',site1=f'rod_knee_{leg}',site2=f'shank_knee_{leg}',solref='.004 1')
    actuators=ET.SubElement(model,'actuator')
    for i in range(12):
        # Simulation envelope covers the nominal stock gait; it is not an
        # identified mechanical or hardware command limit.
        limit='.35' if i in WIGGLE else '.6'
        ET.SubElement(actuators,'position',name=f'actuator_{i}',joint=motor_joints[i],
                      kp=str(SERVO_POSITION_KP),kv=str(SERVO_POSITION_KD),
                      ctrllimited='true',ctrlrange=f'-{limit} {limit}',forcelimited='true',
                      forcerange=f'-{SERVO_STALL_TORQUE_NM} {SERVO_STALL_TORQUE_NM}')
    sensors=ET.SubElement(model,'sensor')
    ET.SubElement(sensors,'gyro',name='gyro',site='imu')
    ET.SubElement(sensors,'accelerometer',name='accelerometer',site='imu')
    out=ROOT/'assets/robots/snoop/snoop.xml'
    ET.indent(model,space='  ')
    ET.ElementTree(model).write(out,encoding='unicode',xml_declaration=False)
    return out


if __name__ == '__main__':
    print(generate())
