import numpy as np
import yaml
import pytest

from simulation.geometry import FORE, BACK, RADIANS_PER_TICK, planar_forward
from simulation.telemetry import SIGNS
from simulation.build_model import NOMINAL
from simulation.planar_workspace import project_path
from simulation.snoop_env import SnoopEnv


def test_projection_stops_before_planar_closure_margin():
    zero=yaml.safe_load(open('calibration/servos.yaml'))['zero_ticks']
    anchor=np.asarray(NOMINAL,dtype=int)
    target=anchor.copy();target[FORE[0]]+=120
    projected,clipped=project_path(anchor,target,np.asarray(zero))
    assert clipped
    assert anchor[0] < projected[0] < target[0]
    for ticks in (anchor,projected):
        q=(np.asarray(ticks)-zero)*np.asarray(SIGNS)*RADIANS_PER_TICK
        assert 5 <= planar_forward(q[FORE[0]],q[BACK[0]]).separation*1000 <= 75
    assert project_path(anchor,anchor,np.asarray(zero))==(tuple(anchor),False)
    with pytest.raises(ValueError):
        project_path([0]*11,target,np.asarray(zero))


def test_guarded_simulation_retains_valid_observations():
    env=SnoopEnv(task='trot',workspace_guard=True,sensor_timing=True,imu_average=True)
    try:
        env.reset(seed=8)
        for _ in range(10):
            obs,_,terminated,_,info=env.step(np.ones(12))
            assert info['observation_valid'] and np.isfinite(obs).all()
            if terminated: break
    finally:
        env.close()


def test_target_slew_limit_is_applied_in_tick_space():
    env=SnoopEnv(task='trot',max_step_ticks=20)
    try:
        env.reset(seed=8)
        previous=np.zeros(12)
        for action in (np.ones(12),-np.ones(12),np.ones(12)):
            env.step(action)
            current=np.rint(env.data.ctrl/env.tick).astype(int)
            assert np.max(np.abs(current-previous))<=20
            previous=current.copy()
    finally:
        env.close()
