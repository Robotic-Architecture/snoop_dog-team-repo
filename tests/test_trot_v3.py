import numpy as np
import pytest
from simulation.snoop_env import SnoopEnv
from simulation.trot_residual import TrotOmniFootspace, TrotOmniCorrected
from simulation.walk_reward import walking_reward_v3


def reward(velocity,command):
    return walking_reward_v3(velocity,0.,command,1.,.1,0.,[0.,0.],0.,0.)


def test_small_commands_reward_motion_and_stop_remains_neutral():
    command=[0.,.03,0.]
    follow=reward([0.,.03],command)
    still=reward([0.,0.],command)
    backward=reward([0.,-.03],command)
    assert sum(follow.values())>sum(still.values())>sum(backward.values())
    assert follow['progress']>0 and still['progress']==0 and backward['progress']<0
    assert reward([.03,0.],[0.,0.,0.])['progress']==0
    assert sum(reward([0.,0.],[0.,0.,0.]).values())>sum(reward([.03,0.],[0.,0.,0.]).values())


def test_v3_footspace_continuous_reachable_preserves_full_forward():
    a=TrotOmniFootspace(SnoopEnv(task='trot',walk_reward='tracking_v3'))
    b=TrotOmniCorrected(SnoopEnv(task='trot'))
    try:
        a.reset(seed=1);b.reset(seed=1)
        rng=np.random.default_rng(42)
        for _ in range(500):
            a.env.command[:]=rng.uniform([-.15,-.1,-.3],[.15,.1,.3]);a.phase=float(rng.random())
            action=a.reference_action()
            assert np.isfinite(action).all() and np.max(np.abs(action))<=1.
        for phase in np.linspace(0,.99,20):
            a.phase=b.phase=float(phase);a.env.command[:]=b.env.command[:]=[.1,0,0]
            np.testing.assert_array_equal(a.reference_action(),b.reference_action())
    finally:a.close();b.close()


def test_v3_reward_terms_and_stationary_observation_are_finite():
    env=TrotOmniFootspace(SnoopEnv(task='trot',walk_reward='tracking_v3',servo_envelope=True),stage='lateral')
    try:
        obs,info=env.reset(seed=3)
        assert info['walk_reward']=='tracking_v3'
        env.target_command=np.array([0.,.03,0.]);env.next_command_step=1000
        for _ in range(60):
            obs,r,term,trunc,info=env.step(np.zeros(12))
            assert np.isfinite(obs).all() and np.isfinite(r) and not(term or trunc)
        assert 'foot_slip_penalty' in info['reward_terms']
        assert info['reward_terms']['foot_slip_penalty']<=0
    finally:env.close()


def test_v3_action_uses_command_shown_in_previous_observation():
    env=TrotOmniFootspace(SnoopEnv(task='trot',walk_reward='tracking_v3'),stage='lateral')
    try:
        obs,_=env.reset(seed=5)
        env.target_command=np.array([0.,.03,0.]);env.next_command_step=1000
        for _ in range(12):
            observed=obs[42:45].copy()
            obs,_,_,_,info=env.step(np.zeros(12))
            np.testing.assert_allclose(info['command'],observed,atol=1e-7)
            np.testing.assert_allclose(obs[42:45],env.env.command,atol=1e-7)
    finally:env.close()


def test_v3_actor_heading_uses_integrated_estimate_not_simulator_heading():
    import mujoco
    env=TrotOmniFootspace(SnoopEnv(task='trot',walk_reward='tracking_v3'),stage='forward')
    try:
        obs,_=env.reset(seed=5)
        before=env._heading_observation(obs[:47])[-2:].copy()
        env.env.data.qpos[3:7]=[np.sqrt(.5),0,0,np.sqrt(.5)]
        mujoco.mj_forward(env.env.model,env.env.data)
        assert abs(env.heading_error())>1.
        np.testing.assert_array_equal(env._heading_observation(obs[:47])[-2:],before)
    finally:env.close()


def test_simulated_imu_average_matches_physics_substeps():
    import mujoco
    from unittest.mock import patch
    env=SnoopEnv(task='trot',imu_average=True)
    try:
        env.reset(seed=1)
        original=mujoco.mj_step
        acc=[];gyro=[]
        def capture(model,data,*args,**kwargs):
            result=original(model,data,*args,**kwargs)
            acc.append(data.sensor('accelerometer').data.copy())
            gyro.append(data.sensor('gyro').data.copy())
            return result
        with patch('simulation.snoop_env.mujoco.mj_step',side_effect=capture):
            env.step(np.zeros(12))
        assert len(acc)==env.frame_skip
        np.testing.assert_allclose(env._imu_average_sample[0],np.mean(acc,axis=0))
        np.testing.assert_allclose(env._imu_average_sample[1],np.mean(gyro,axis=0))
    finally:env.close()


def test_continuous_curriculum_samples_both_lateral_directions_and_stop():
    env=TrotOmniFootspace(SnoopEnv(task='trot',walk_reward='tracking_v3'),stage='lateral-continuous')
    try:
        env.reset(seed=3)
        samples=[]
        for _ in range(1000):
            env._choose_command();samples.append(env.target_command.copy())
        commands=np.asarray(samples)
        assert np.any(commands[:,1]>.01) and np.any(commands[:,1]<-.01)
        assert np.any(np.linalg.norm(commands,axis=1)==0.)
        assert np.any(np.all(commands==[.1,0.,0.],axis=1))
        assert len(np.unique(commands[:,1]))>50
    finally:env.close()


def test_focused_curriculum_weights_known_weak_directions_and_forward():
    env=TrotOmniFootspace(SnoopEnv(task='trot',walk_reward='tracking_v3'),stage='focus-v3')
    try:
        env.reset(seed=13)
        commands=[]
        for _ in range(5000):
            env._choose_command();commands.append(env.target_command.copy())
        c=np.asarray(commands)
        forward=np.mean((c[:,0]>0)&(c[:,1]==0)&(c[:,2]==0))
        left=np.mean((c[:,0]==0)&(c[:,1]>0));right=np.mean((c[:,0]==0)&(c[:,1]<0))
        turn_right=np.mean(c[:,2]<0);turn_left=np.mean(c[:,2]>0)
        assert .37<forward<.43 and left>right*1.5 and turn_right>turn_left*2.
        assert np.any((c[:,0]>0)&(np.abs(c[:,1])>0)) and np.any(np.linalg.norm(c,axis=1)==0.)
    finally:env.close()


@pytest.mark.parametrize('direction',[1.,-1.])
def test_slow_lateral_reference_beats_standing_in_simulation(direction):
    env=TrotOmniFootspace(SnoopEnv(task='trot',horizon=160,walk_reward='tracking_v3',
                                   servo_envelope=True,imu_average=True),stage='lateral-continuous')
    try:
        env.reset(seed=1)
        env.target_command=np.array([0.,.03*direction,0.]);env.next_command_step=1000
        rewards=[];headings=[]
        for i in range(160):
            _,r,terminated,_,info=env.step(np.zeros(12))
            assert not terminated
            if i>=40:rewards.append(r);headings.append(abs(info['heading_error_rad']))
        stationary=sum(walking_reward_v3([0.,0.],0.,[0.,.03*direction,0.],1.,.1,0.,[0.,0.],0.,0.).values())
        assert np.mean(rewards)>stationary
        assert env.env.data.qpos[1]*direction>.1
        assert np.degrees(np.mean(headings))<20.
    finally:env.close()


def test_averaged_imu_heading_estimator_tracks_forward_reference():
    import mujoco
    env=TrotOmniFootspace(SnoopEnv(task='trot',horizon=160,walk_reward='tracking_v3',
                                   servo_envelope=True,imu_average=True,sensor_noise=True),stage='forward')
    try:
        env.reset(seed=1);env.target_command=np.array([.1,0.,0.]);env.next_command_step=1000
        for _ in range(160):
            _,_,terminated,_,_=env.step(np.zeros(12))
            assert not terminated
        rot=env.env.data.body('base').xmat.reshape(3,3)
        true_yaw=np.arctan2(rot[1,0],rot[0,0])
        error=np.arctan2(np.sin(env.estimated_yaw-true_yaw),np.cos(env.estimated_yaw-true_yaw))
        assert abs(np.degrees(error))<10.
    finally:env.close()


def test_reward_component_callback_aggregates_rollout_without_optimizing():
    from types import SimpleNamespace
    from training.train_ppo import RewardTermsCallback
    values={}
    logger=SimpleNamespace(record=lambda key,value:values.update({key:value}))
    callback=RewardTermsCallback();callback.model=SimpleNamespace(logger=logger)
    callback.locals={'infos':[{'reward_terms':{'progress':.2,'linear_tracking':1.}},
                              {'reward_terms':{'progress':.4,'linear_tracking':.8}}]}
    assert callback._on_step()
    callback._on_rollout_end()
    assert values['reward_terms/progress']==pytest.approx(.3)
    assert values['reward_terms/linear_tracking']==pytest.approx(.9)
    assert callback.totals=={} and callback.counts=={}
