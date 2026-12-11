import unittest
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
import yaml
from scipy.spatial.transform import Rotation
from simulation.build_model import ROOT, NOMINAL
from simulation.geometry import RADIANS_PER_TICK
from simulation.telemetry import SIGNS


class UrdfMappingTests(unittest.TestCase):
    def test_tree_matches_mjcf_frames(self):
        model=mujoco.MjModel.from_xml_path(str(ROOT/'assets/robots/snoop/snoop.xml'))
        data=mujoco.MjData(model)
        urdf=ET.parse(ROOT/'ros2_ws/src/snoop_description/urdf/snoop.urdf').getroot()
        cal=yaml.safe_load((ROOT/'calibration/servos.yaml').read_text())
        qref=np.asarray(SIGNS)*(np.asarray(NOMINAL)-np.asarray(cal['zero_ticks']))*RADIANS_PER_TICK
        # Nonzero angles exercise offsets and axes, not just the reference pose.
        for name in [j.attrib['name'] for j in urdf.findall('joint')]:
            i=model.joint(name).id
            data.qpos[model.jnt_qposadr[i]]=0.01*np.sin(i)
        mujoco.mj_forward(model,data)
        transforms={'base_link':(np.eye(3),np.zeros(3))}
        pending=list(urdf.findall('joint'))
        while pending:
            count=len(pending)
            for joint in pending[:]:
                parent=joint.find('parent').attrib['link']
                if parent not in transforms:continue
                child=joint.find('child').attrib['link']; name=joint.attrib['name']
                origin=joint.find('origin').attrib; xyz=np.fromstring(origin['xyz'],sep=' ')
                rpy=np.fromstring(origin['rpy'],sep=' '); axis=np.fromstring(joint.find('axis').attrib['xyz'],sep=' ')
                jid=model.joint(name).id; angle=float(data.qpos[model.jnt_qposadr[jid]])
                if name.startswith('motor_'):angle+=qref[int(name.split('_')[1])]
                rp,pp=transforms[parent]
                rot=rp@Rotation.from_euler('xyz',rpy).as_matrix()@Rotation.from_rotvec(axis*angle).as_matrix()
                pos=pp+rp@xyz
                transforms[child]=(rot,pos); pending.remove(joint)
                expected_pos=data.body(child).xpos-data.body('base').xpos
                np.testing.assert_allclose(pos,expected_pos,atol=1e-10)
                np.testing.assert_allclose(rot,data.body(child).xmat.reshape(3,3),atol=1e-10)
            self.assertLess(len(pending),count,'URDF cycle or missing parent')
        self.assertEqual(len(transforms),21)
        # Foot visuals must match the geometry, not only the parent link frame.
        for leg in range(4):
            name=f'leg{leg}_shank';rot,pos=transforms[name]
            visuals=urdf.findall(f"link[@name='{name}']/visual")
            visual=next((v for v in visuals if v.find('geometry/sphere') is not None),None)
            self.assertIsNotNone(visual)
            local=np.fromstring(visual.find('origin').attrib['xyz'],sep=' ')
            foot=pos+rot@local
            expected=data.geom(f'foot_{leg}').xpos-data.body('base').xpos
            np.testing.assert_allclose(foot,expected,atol=1e-10)
