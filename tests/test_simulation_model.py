import unittest
from pathlib import Path
import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from simulation.geometry import BACK, FORE, RADIANS_PER_TICK
from simulation.telemetry import SIGNS
from simulation.build_model import ROOT, NOMINAL
from simulation.kinematics import passive_angles

MODEL = Path(__file__).resolve().parents[1] / 'assets/robots/snoop/snoop.xml'


class ProvisionalModelTests(unittest.TestCase):
    def test_structure_and_nominal_loop(self):
        model = mujoco.MjModel.from_xml_path(str(MODEL)); data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        self.assertEqual((model.nu, model.neq, model.njnt), (12, 4, 21))
        self.assertEqual([model.actuator(i).name for i in range(12)], [f'actuator_{i}' for i in range(12)])
        self.assertTrue(np.all(model.actuator_forcelimited))
        self.assertTrue(np.all(model.actuator_ctrllimited))
        for i in range(4):
            self.assertLess(np.linalg.norm(data.site(f'rod_knee_{i}').xpos-data.site(f'shank_knee_{i}').xpos), 1e-8)

    def test_static_rollout_without_optimization(self):
        model = mujoco.MjModel.from_xml_path(str(MODEL)); data = mujoco.MjData(model)
        for _ in range(30000):
            mujoco.mj_step(model, data)
        self.assertAlmostEqual(data.time, 60., places=6)
        self.assertTrue(np.isfinite(data.qpos).all())
        self.assertTrue(np.isfinite(data.qvel).all())
        self.assertTrue(all(w.number == 0 for w in data.warning))
        self.assertGreater(data.qpos[2], .09)
        for i in range(4):
            self.assertLess(np.linalg.norm(data.site(f'rod_knee_{i}').xpos-data.site(f'shank_knee_{i}').xpos), .0002)

    def test_links_can_contact_ground_in_a_fallen_configuration(self):
        model=mujoco.MjModel.from_xml_path(str(MODEL));data=mujoco.MjData(model)
        cal=yaml.safe_load((ROOT/'calibration/servos.yaml').read_text())
        nominal=np.asarray(SIGNS)*(np.asarray(NOMINAL)-np.asarray(cal['zero_ticks']))*RADIANS_PER_TICK
        rng=np.random.default_rng(42);offset=rng.uniform(-.3,.3,12)
        for j in range(12):data.qpos[model.jnt_qposadr[model.joint(f'motor_{j}').id]]=offset[j]
        for leg in range(4):
            f,b=nominal[FORE[leg]],nominal[BACK[leg]];r0,s0=passive_angles(f,b)
            f1,b1=f+offset[FORE[leg]],b+offset[BACK[leg]];r1,s1=passive_angles(f1,b1)
            data.qpos[model.jnt_qposadr[model.joint(f'passive_{leg}_rod').id]]=(r1-f1)-(r0-f)
            data.qpos[model.jnt_qposadr[model.joint(f'passive_{leg}_shank').id]]=(s1+b1)-(s0+b)
        quat=Rotation.from_euler('xyz',rng.uniform(-np.pi,np.pi,3)).as_quat()
        data.qpos[3:7]=quat[[3,0,1,2]];data.qpos[2]=rng.uniform(.02,.12)
        mujoco.mj_forward(model,data)
        ground=model.geom('ground').id
        link_contacts=[]
        for contact in data.contact[:data.ncon]:
            if ground not in (contact.geom1,contact.geom2):continue
            other=contact.geom2 if contact.geom1==ground else contact.geom1
            name=model.geom(other).name
            if not name or (name!='body' and not name.startswith('foot_')):link_contacts.append(other)
        self.assertTrue(link_contacts,'leg links must be able to touch ground')
