import unittest
import numpy as np
import mujoco
import yaml
from simulation.geometry import planar_forward, RADIANS_PER_TICK, FORE, BACK
from simulation.telemetry import SIGNS
from simulation.kinematics import planar_inverse, passive_angles
from simulation.build_model import ROOT, NOMINAL


class KinematicsGridTests(unittest.TestCase):
    def test_nominal_hip_rotation_reproduces_stock_foot_coordinates(self):
        model=mujoco.MjModel.from_xml_path(str(ROOT/'assets/robots/snoop/snoop.xml'))
        data=mujoco.MjData(model)
        mujoco.mj_forward(model,data)
        for leg in range(4):
            foot=data.geom(f'foot_{leg}').xpos-data.body(f'leg{leg}_hip').xpos
            side=1 if leg<2 else -1
            # Stock standMassCenter uses 25 mm lateral and 95 mm down;
            # calibrated servo targets are quantized to encoder ticks.
            self.assertAlmostEqual(side*foot[1],.025,delta=.0003)
            self.assertAlmostEqual(foot[2],-.095,delta=.0003)

    def test_inverse_forward_stock_workspace(self):
        for x in np.linspace(-.025,.025,11):
            for y in np.linspace(.08,.11,7):
                f,b=planar_inverse(float(x),float(y));p=planar_forward(f,b)
                self.assertAlmostEqual(p.x,x,places=9);self.assertAlmostEqual(p.y,y,places=9)
        for x,y in [(0,0),(float('nan'),.1),(0,.3)]:
            with self.assertRaises(ValueError):planar_inverse(x,y)

    def test_mujoco_closed_linkage_matches_fk_at_multiple_angles(self):
        model=mujoco.MjModel.from_xml_path(str(ROOT/'assets/robots/snoop/snoop.xml'))
        data=mujoco.MjData(model)
        cal=yaml.safe_load((ROOT/'calibration/servos.yaml').read_text())
        nominal=np.asarray(SIGNS)*(np.asarray(NOMINAL)-np.asarray(cal['zero_ticks']))*RADIANS_PER_TICK
        for leg in range(4):
            f0,b0=nominal[FORE[leg]],nominal[BACK[leg]]
            r0,s0=passive_angles(f0,b0)
            for df,db in [(-.12,-.08),(-.05,.05),(0,0),(.07,-.04),(.1,.1)]:
                f,b=f0+df,b0+db; rod,shank=passive_angles(f,b)
                data.qpos[model.jnt_qposadr[model.joint(f'motor_{FORE[leg]}').id]]=df
                data.qpos[model.jnt_qposadr[model.joint(f'motor_{BACK[leg]}').id]]=db
                data.qpos[model.jnt_qposadr[model.joint(f'passive_{leg}_rod').id]]=(rod-f)-(r0-f0)
                data.qpos[model.jnt_qposadr[model.joint(f'passive_{leg}_shank').id]]=(shank+b)-(s0+b0)
                mujoco.mj_forward(model,data)
                self.assertLess(np.linalg.norm(data.site(f'rod_knee_{leg}').xpos-data.site(f'shank_knee_{leg}').xpos),1e-9)
                hip=data.body(f'leg{leg}_hip')
                foot=hip.xmat.reshape(3,3).T@(data.geom(f'foot_{leg}').xpos-hip.xpos)
                pose=planar_forward(f,b)
                self.assertAlmostEqual(foot[0],pose.x,places=9)
                self.assertAlmostEqual(foot[2],-pose.y,places=9)
