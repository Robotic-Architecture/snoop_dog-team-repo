import math
import numpy as np
import yaml
import mujoco

from simulation.geometry import RADIANS_PER_TICK
from simulation.telemetry import SIGNS
from simulation.build_model import NOMINAL, ROOT
from simulation.stock_gait import foot, targets
from simulation.snoop_env import SnoopEnv


def test_foot_cycle_landmarks():
    np.testing.assert_allclose(foot(0,0,.016,.025),(.041,.086,.025))
    np.testing.assert_allclose(foot(.75,0,.016,.025),(-.009,.086,.025))
    np.testing.assert_allclose(foot(1,0,.016,.025),(.041,.086,.025))


def test_all_stock_gait_targets_fit_simulation_command_envelope():
    zero=yaml.safe_load((ROOT/'calibration/servos.yaml').read_text())['zero_ticks']
    model=mujoco.MjModel.from_xml_path(str(ROOT/'assets/robots/snoop/snoop.xml'))
    env=SnoopEnv()
    for forward,turn in [(1,0),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1),(0,-1),(0,1)]:
        for phase in np.linspace(0,1,101):
            ticks=np.array(targets(float(phase),forward,turn,zero))
            delta=np.array(SIGNS)*(ticks-np.array(NOMINAL))*RADIANS_PER_TICK
            assert np.all(np.abs(delta)<=env.action_scale+1e-12)
            assert np.all(delta>=model.actuator_ctrlrange[:,0])
            assert np.all(delta<=model.actuator_ctrlrange[:,1])


def test_full_stock_forward_gait_moves_toward_front_without_falling():
    # This is a simulation regression, not evidence that these provisional
    # masses or actuator gains have been identified on the physical robot.
    zero=yaml.safe_load((ROOT/'calibration/servos.yaml').read_text())['zero_ticks']
    model=mujoco.MjModel.from_xml_path(str(ROOT/'assets/robots/snoop/snoop.xml'))
    data=mujoco.MjData(model)
    for _ in range(500):
        mujoco.mj_step(model,data)
    initial_x=data.qpos[0]
    min_height=data.qpos[2]
    for step in range(1500):
        phase=(step*model.opt.timestep/.4)%1.
        ticks=np.asarray(targets(phase,1,0,zero))
        data.ctrl[:]=np.asarray(SIGNS)*(ticks-np.asarray(NOMINAL))*RADIANS_PER_TICK
        mujoco.mj_step(model,data)
        min_height=min(min_height,data.qpos[2])
    assert data.qpos[0]-initial_x>.1
    assert min_height>.08


def test_stock_forward_gait_through_rl_environment():
    # No learning: check the real 20 Hz action path, including slew limiting.
    env=SnoopEnv(task='walk',horizon=100)
    env.reset(seed=1)
    initial_x=env.data.qpos[0]
    min_height=env.data.qpos[2]
    for step in range(60):
        ticks=np.asarray(targets((step*.05/.4)%1.,1,0,env.calibration.zero))
        angles=np.asarray(SIGNS)*(ticks-np.asarray(NOMINAL))*RADIANS_PER_TICK
        _,_,terminated,truncated,info=env.step(angles/env.action_scale)
        min_height=min(min_height,env.data.qpos[2])
        assert info['observation_valid'] and not (terminated or truncated)
    assert env.data.qpos[0]-initial_x>.1
    assert min_height>.08


def test_stock_gait_with_provisional_servo_envelope():
    env=SnoopEnv(task='walk',horizon=100,servo_envelope=True,sensor_timing=True)
    env.reset(seed=1);initial_x=env.data.qpos[0];min_height=env.data.qpos[2]
    for step in range(60):
        ticks=np.asarray(targets((step*.05/.4)%1.,1,0,env.calibration.zero))
        angles=np.asarray(SIGNS)*(ticks-np.asarray(NOMINAL))*RADIANS_PER_TICK
        _,_,terminated,truncated,info=env.step(angles/env.action_scale)
        min_height=min(min_height,env.data.qpos[2])
        assert info['observation_valid'] and not (terminated or truncated)
    assert env.data.qpos[0]-initial_x>.1
    assert min_height>.08


def test_trot_criterion_is_reachable_by_stock_gait_without_learning():
    env=SnoopEnv(task='trot',horizon=100,servo_envelope=True,sensor_timing=True)
    try:
        env.reset(seed=1);env.command[:]=[.1,0.,0.]
        success=False
        for step in range(60):
            ticks=np.asarray(targets((step*.05/.4)%1.,1,0,env.calibration.zero))
            angles=np.asarray(SIGNS)*(ticks-np.asarray(NOMINAL))*RADIANS_PER_TICK
            _,_,terminated,truncated,info=env.step(angles/env.action_scale)
            success=success or info['is_success']
            assert info['observation_valid'] and not (terminated or truncated)
        assert success and info['trot_transitions']>=4 and info['trot_progress_m']>=.05
    finally:env.close()
