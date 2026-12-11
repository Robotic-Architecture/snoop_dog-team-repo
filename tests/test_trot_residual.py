import numpy as np
import pytest
from simulation.snoop_env import SnoopEnv
from simulation.trot_residual import TrotResidual
from training.evaluate_ppo import evaluate


def test_zero_residual_retains_working_forward_reference():
    env=TrotResidual(SnoopEnv(task='trot',horizon=100,servo_envelope=True,sensor_timing=True))
    try:
        obs,_=env.reset(seed=10)
        assert obs.shape==(47,)
        np.testing.assert_allclose(obs[-5:-2],[.1,0.,0.])
        start=env.unwrapped.data.qpos[0]
        success=False
        for _ in range(60):
            obs,reward,terminated,truncated,info=env.step(np.zeros(12))
            success |= info['is_success']
            assert np.isfinite(obs).all() and np.isfinite(reward)
            assert not (terminated or truncated)
        assert success and env.unwrapped.data.qpos[0]-start>.1
        assert info['trot_transitions']>=4
    finally:env.close()


def test_residual_changes_commands_and_phase_is_visible():
    env=TrotResidual(SnoopEnv(task='trot'))
    try:
        obs,_=env.reset(seed=1)
        np.testing.assert_allclose(obs[-2:],[0,1])
        reference=env.reference_action()
        obs,_,_,_,_=env.step(np.ones(12))
        assert np.any(np.abs(env.unwrapped.previous_action-reference)>.1)
        np.testing.assert_allclose(obs[-2:],[np.sqrt(.5),np.sqrt(.5)],atol=1e-6)
        with pytest.raises(ValueError):env.step(np.full(12,np.nan))
    finally:env.close()


def test_evaluation_accepts_residual_controller_without_learning():
    class ZeroPolicy:
        def predict(self,obs,deterministic=True):
            assert obs.shape==(47,)
            return np.zeros(12),None
    report=evaluate(ZeroPolicy(),'trot',episodes=1,horizon=60,controller='trot-residual',servo_envelope=True)
    assert report['successes']==1
    assert report['episodes'][0]['displacement_m'][0]>.1


def test_straight_controller_observes_and_penalizes_heading_error():
    import mujoco
    from simulation.trot_residual import TrotResidualStraight
    env=TrotResidualStraight(SnoopEnv(task='trot',horizon=100,servo_envelope=True))
    try:
        obs,_=env.reset(seed=1)
        assert obs.shape==(49,)
        np.testing.assert_allclose(obs[-2:],[0,1],atol=1e-6)
        env.unwrapped.data.qpos[3:7]=[np.sqrt(.5),0,0,np.sqrt(.5)]
        mujoco.mj_forward(env.unwrapped.model,env.unwrapped.data)
        np.testing.assert_allclose(env.heading_error(),np.pi/2,atol=1e-6)
        obs,reward,_,_,info=env.step(np.zeros(12))
        assert info['reward_terms']['heading_penalty'] < -1.
        assert np.isclose(reward,sum(info['reward_terms'].values()))
        assert obs.shape==(49,)
    finally:env.close()
