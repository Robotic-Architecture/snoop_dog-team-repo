"""Generate a visualization-only URDF tree from the provisional MJCF model.

URDF cannot encode the four closed loops. Passive angles must come from the
simulation; this is not a hardware collision or dynamics model.
"""
from pathlib import Path
import math
import xml.etree.ElementTree as ET
import yaml
import numpy as np

from simulation.build_model import ROOT, NOMINAL
from simulation.geometry import RADIANS_PER_TICK
from simulation.telemetry import SIGNS


def generate():
    model=ET.parse(ROOT/'assets/robots/snoop/snoop.xml').getroot()
    base=model.find('./worldbody/body[@name="base"]')
    if base is None:raise ValueError('missing MJCF base')
    cal=yaml.safe_load((ROOT/'calibration/servos.yaml').read_text())
    qref=np.asarray(SIGNS)*(np.asarray(NOMINAL)-np.asarray(cal['zero_ticks']))*RADIANS_PER_TICK
    robot=ET.Element('robot',name='snoop_provisional')

    def add_visual(link, body):
        name=body.attrib['name']
        visual=ET.SubElement(link,'visual');geometry=ET.SubElement(visual,'geometry')
        if name=='base':
            ET.SubElement(geometry,'box',size='.13 .07 .036')
        elif name.endswith('_hip'):
            ET.SubElement(geometry,'sphere',radius='.009')
        else:
            length=.0715903 if name.endswith('_shank') else .04
            ET.SubElement(visual,'origin',xyz=f'0 0 {-length/2}',rpy='0 0 0')
            ET.SubElement(geometry,'cylinder',radius='.003',length=str(length))
        if name.endswith('_shank'):
            leg=name.removeprefix('leg').split('_')[0]
            source_foot=body.find(f"geom[@name='foot_{leg}']")
            if source_foot is None:raise ValueError(f'missing foot geometry for {name}')
            foot=ET.SubElement(link,'visual')
            ET.SubElement(foot,'origin',xyz=source_foot.attrib['pos'],rpy='0 0 0')
            ET.SubElement(ET.SubElement(foot,'geometry'),'sphere',radius=source_foot.attrib['size'])

    ET.SubElement(robot,'link',name='base_link')
    add_visual(robot.find("./link[@name='base_link']"),base)

    def visit(body,parent):
        name=body.attrib['name']; joint=body.find('joint')
        if joint is None:raise ValueError(f'joint missing: {name}')
        link=ET.SubElement(robot,'link',name=name);add_visual(link,body)
        axis=np.fromstring(joint.attrib['axis'],sep=' ')
        quat=np.fromstring(body.attrib.get('quat','1 0 0 0'),sep=' ')
        # Generated body rotations are about one principal axis, X or Y.
        roll=2*math.atan2(quat[1],quat[0]); pitch=2*math.atan2(quat[2],quat[0])
        jname=joint.attrib['name']
        if jname.startswith('motor_'):
            value=qref[int(jname.split('_')[1])]
            if axis[0]: roll-=float(axis[0])*value
            else: pitch-=float(axis[1])*value
        element=ET.SubElement(robot,'joint',name=jname,type='continuous')
        ET.SubElement(element,'parent',link=parent);ET.SubElement(element,'child',link=name)
        ET.SubElement(element,'origin',xyz=body.attrib.get('pos','0 0 0'),rpy=f'{roll:.12g} {pitch:.12g} 0')
        ET.SubElement(element,'axis',xyz=joint.attrib['axis'])
        for child in body.findall('body'):visit(child,name)
    for child in base.findall('body'):visit(child,'base_link')
    out=ROOT/'ros2_ws/src/snoop_description/urdf/snoop.urdf'
    ET.indent(robot,space='  ');ET.ElementTree(robot).write(out,encoding='unicode')
    return out


if __name__=='__main__':print(generate())
