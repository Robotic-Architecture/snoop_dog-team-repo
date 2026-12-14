import unittest
from unittest.mock import patch
import numpy as np
import mujoco
from gymnasium.utils.env_checker import check_env
from simulation.snoop_env import SnoopEnv, TASKS
from simulation.observations import Observations
from simulation.sensor_noise import ACCEL_STD_M_S2, GYRO_STD_RAD_S, SERVO_OFFSETS_US, IMU_OFFSET_US
from simulation.telemetry import SIGNS
from simulation.build_model import NOMINAL
from simulation.servo_model import torque_speed_limits
from simulation.walk_reward import walking_reward_terms, diagonal_support


class SnoopEnvTests(unittest.TestCase):
    def test_api_checker(self):
        check_env(SnoopEnv(), skip_render_check=True)

    def test_seed_reset_randomization_and_rollout(self):
        a=SnoopEnv(task='walk', randomize=True, horizon=20)
        b=SnoopEnv(task='walk', randomize=True, horizon=20)
        oa,ia=a.reset(seed=27); ob,ib=b.reset(seed=27)
        np.testing.assert_array_equal(oa,ob); self.assertEqual(ia,ib)
        for _ in range(20):
            action=np.full(12,.1,dtype=np.float32)
            oa,ra,ta,xa,_=a.step(action); ob,rb,tb,xb,_=b.step(action)
            np.testing.assert_allclose(oa,ob,atol=1e-6)
            self.assertEqual((ra,ta,xa),(rb,tb,xb))
            self.assertTrue(np.isfinite(oa).all())
            if ta or xa: break
        a.reset(seed=27); self.assertTrue(np.all(a.previous_action==0))

    def test_action_and_termination(self):
        e=SnoopEnv(horizon=2); o,_=e.reset(seed=1)
        self.assertEqual(o.shape,(45,)); self.assertEqual(o.dtype,np.float32)
        with self.assertRaises(ValueError):e.step([float('nan')]*12)
        _,_,_,truncated,_=e.step(np.zeros(12));self.assertFalse(truncated)
        _,_,_,truncated,_=e.step(np.zeros(12));self.assertTrue(truncated)

    def test_action_rate_limit_is_respected_after_tick_quantization(self):
        e=SnoopEnv(horizon=20); e.reset(seed=1)
        previous=np.zeros(12)
        for action in (np.ones(12),-np.ones(12),np.ones(12)):
            e.step(action)
            target=e.data.ctrl.copy()
            self.assertTrue(np.all(np.abs(target-previous)<=e.max_target_change+1e-12))
            np.testing.assert_allclose(target/e.tick,np.rint(target/e.tick),atol=1e-12)
            previous=target

    def test_all_task_resets_and_getup_is_not_immediately_terminated(self):
        for task in TASKS:
            e=SnoopEnv(task=task,horizon=10)
            obs,_=e.reset(seed=9)
            self.assertTrue(np.isfinite(obs).all(), task)
            obs,reward,terminated,_,_=e.step(np.zeros(12))
            self.assertTrue(np.isfinite(obs).all(), task)
            self.assertTrue(np.isfinite(reward), task)
            if task=='getup': self.assertFalse(terminated)

    def test_sim_samples_match_independent_host_observation_pipeline(self):
        e=SnoopEnv(task='stand'); e.reset(seed=4)
        host=Observations(e.calibration,e.nominal_ticks,reference_ticks=e.nominal_ticks)
        for i in range(5):
            state=e._sample(t_us=i*50000,static=True);state['seq']=i
            host.update(state,np.zeros(12),e.command)
        for _ in range(10):
            obs,_,terminated,truncated,info=e.step(np.full(12,.05,dtype=np.float32))
            self.assertTrue(info['observation_valid'])
            state=e._sample(t_us=200000+round(e.data.time*1e6))
            state['seq']=(e.sample_seq-1)&0xffffffff
            expected=host.update(state,e.previous_action,e.command)
            np.testing.assert_allclose(obs,expected,rtol=0,atol=1e-6)
            self.assertFalse(terminated or truncated)

    def test_jump_requires_takeoff_flight_and_landing(self):
        # A synthetic upward velocity exercises the event detector only; it
        # does not demonstrate that the robot actuators can produce a jump.
        env=SnoopEnv(task='jump',horizon=30)
        env.reset(seed=1)
        for _ in range(10):
            _,_,_,_,info=env.step(np.zeros(12))
            self.assertFalse(info['is_success'])
        self.assertFalse(env.jump_flight)
        env.reset(seed=1)
        env.data.qpos[2]=.15
        mujoco.mj_forward(env.model,env.data)
        for _ in range(10):
            _,_,_,_,info=env.step(np.zeros(12))
            self.assertFalse(info['is_success'])
        self.assertFalse(env.jump_flight)  # dropping is not a jump
        env.reset(seed=1)
        env.data.qvel[2]=1.2
        saw_landing=False
        for _ in range(15):
            _,_,terminated,_,info=env.step(np.zeros(12))
            if env.jump_landed and not saw_landing:
                saw_landing=True
                self.assertFalse(info['is_success'])
            if info['success_hold_steps'] < 6:
                self.assertFalse(info['is_success'])
            if terminated:
                break
        self.assertTrue(env.jump_takeoff and env.jump_flight and env.jump_landed)
        self.assertTrue(info['is_success'])
        self.assertGreaterEqual(sum(info['foot_contacts']),2)

    def test_balance_contact_feedback_identifies_all_feet_on_ground(self):
        for task in ('front_balance','hind_balance'):
            env=SnoopEnv(task=task,horizon=30)
            env.reset(seed=1)
            for _ in range(10):
                _,_,_,_,info=env.step(np.zeros(12))
            self.assertEqual(info['foot_contacts'],[True]*4)
            self.assertFalse(info['is_success'])

    def test_optional_stationary_sensor_noise_is_seeded_and_has_measured_scale(self):
        a=SnoopEnv(sensor_noise=True);b=SnoopEnv(sensor_noise=True)
        try:
            oa,ia=a.reset(seed=19);ob,ib=b.reset(seed=19)
            np.testing.assert_array_equal(oa,ob)
            self.assertTrue(ia['sensor_noise'] and ib['sensor_noise'])
            samples=[]
            for i in range(1500):
                left=a._sample(t_us=i*50000,static=True)
                right=b._sample(t_us=i*50000,static=True)
                np.testing.assert_array_equal(left['acc'],right['acc'])
                np.testing.assert_array_equal(left['gyro'],right['gyro'])
                samples.append(left['acc']+left['gyro'])
            std=np.std(samples,axis=0)
            np.testing.assert_allclose(std[:3],ACCEL_STD_M_S2,rtol=.1)
            np.testing.assert_allclose(std[3:],GYRO_STD_RAD_S,rtol=.1)
        finally:
            a.close();b.close()

    def test_sequential_measurement_uses_measured_offsets_and_sample_times(self):
        env=SnoopEnv(sensor_timing=True);env.reset(seed=19)
        try:
            # Synthetic constant angular velocity provides an independent
            # expected position at each servo's actual sampling instant.
            times=np.arange(-5,1)*env.model.opt.timestep
            velocity=np.linspace(.5,2.,12)
            env._position_history=(times,np.outer(times,velocity))
            state=env._sample(t_us=200000)
            expected_q=-velocity*(IMU_OFFSET_US-SERVO_OFFSETS_US)*1e-6
            expected=np.floor(np.asarray(NOMINAL)+np.asarray(SIGNS)*expected_q/env.tick+.5).astype(int)
            np.testing.assert_array_equal(state['p'],expected)
            np.testing.assert_array_equal(state['p_us'],SERVO_OFFSETS_US)
            self.assertEqual(state['t_us']+state['imu_us'],200000)
            for task in ('stand','jump'):
                timed=SnoopEnv(task=task,sensor_timing=True)
                try:
                    timed.reset(seed=1)
                    obs,_,_,_,info=timed.step(np.zeros(12))
                    self.assertTrue(info['observation_valid'])
                    self.assertTrue(np.isfinite(obs).all())
                    self.assertEqual(timed._position_history[1].shape,(6,12))
                finally:timed.close()
        finally:env.close()

    def test_mixed_randomization_probability_endpoints(self):
        nominal=SnoopEnv(randomize=True,randomization_probability=0.)
        randomized=SnoopEnv(randomize=True,randomization_probability=1.)
        try:
            _,a=nominal.reset(seed=19);_,b=randomized.reset(seed=19)
            self.assertFalse(a['randomization']['active'])
            self.assertEqual(a['randomization']['mass_scale'],1.)
            self.assertTrue(b['randomization']['active'])
            self.assertNotEqual(b['randomization']['mass_scale'],1.)
        finally:
            nominal.close();randomized.close()

    def test_window_timing_profile_preserves_full_acquisition_history(self):
        from simulation.sensor_noise import WINDOW_SERVO_OFFSETS_US, WINDOW_IMU_OFFSET_US
        env=SnoopEnv(sensor_timing=True,timing_profile='window-disarmed',imu_average=True)
        try:
            env.reset(seed=19)
            env.step(np.zeros(12))
            times,history=env._position_history
            self.assertLessEqual(times[0],-(WINDOW_IMU_OFFSET_US-WINDOW_SERVO_OFFSETS_US.min())*1e-6)
            self.assertEqual(len(history),env.history_steps+1)
            velocity=np.linspace(.5,2.,12)
            env._position_history=(times,np.outer(times,velocity))
            state=env._sample(t_us=200000)
            expected_q=-velocity*(WINDOW_IMU_OFFSET_US-WINDOW_SERVO_OFFSETS_US)*1e-6
            expected=np.floor(np.asarray(NOMINAL)+np.asarray(SIGNS)*expected_q/env.tick+.5).astype(int)
            np.testing.assert_array_equal(state['p'],expected)
            np.testing.assert_array_equal(state['p_us'],WINDOW_SERVO_OFFSETS_US)
        finally:
            env.close()

    def test_optional_torque_speed_envelope_limits_driving_torque(self):
        lower,upper=torque_speed_limits(np.array([-10.,0.,10.]),.2,10.)
        np.testing.assert_allclose(lower,[0.,-.2,-.2])
        np.testing.assert_allclose(upper,[.2,.2,0.])
        env=SnoopEnv(sensor_timing=True,servo_envelope=True)
        try:
            env.reset(seed=1)
            obs,_,_,_,info=env.step(np.full(12,.5))
            self.assertTrue(info['observation_valid'])
            self.assertTrue(np.isfinite(obs).all())
            self.assertEqual(env._position_history[1].shape,(6,12))
            self.assertTrue(np.all(env.model.actuator_forcerange[:,1]<=env._stall_torque+1e-12))
            self.assertTrue(np.any(env.model.actuator_forcerange[:,1]<env._stall_torque))
        finally:env.close()

    def test_reward_uses_true_orientation_not_a_misleading_imu_estimate(self):
        env=SnoopEnv(task='getup');obs,_=env.reset(seed=1)
        try:
            misleading=obs.copy();misleading[3:6]=[0.,0.,-1.]
            with patch.object(env,'_observation',return_value=misleading):
                _,_,_,_,info=env.step(np.zeros(12))
            self.assertLess(info['reward_terms']['upright'],-.8)
        finally:env.close()

    def test_biped_walk_samples_nonzero_motion_command(self):
        env=SnoopEnv(task='biped_walk')
        try:
            for seed in range(10):
                env.reset(seed=seed)
                self.assertGreaterEqual(abs(env.command[0]),.05)
                self.assertEqual(env.biped_progress_m,0.)
        finally:env.close()

    def test_biped_progress_does_not_count_four_legged_motion(self):
        env=SnoopEnv(task='biped_walk');env.reset(seed=1)
        try:
            start=env.data.qpos[0]
            env.data.qvel[0]=1. if env.command[0]>0 else -1.
            _,_,_,_,info=env.step(np.zeros(12))
            self.assertGreater(abs(env.data.qpos[0]-start),.01)
            self.assertEqual(info['biped_progress_m'],0.)
            self.assertFalse(info['is_success'])
        finally:env.close()

    def test_walking_reward_prefers_tracking_over_standing_or_wrong_direction(self):
        command=np.array([.1,0.,0.])
        def score(v,height=.1,turn=0.):
            return sum(walking_reward_terms(np.array(v),turn,command,1.,height,0.,np.zeros(2),0.,0.).values())
        self.assertGreater(score([.1,0.]),score([0.,0.]))
        self.assertGreater(score([0.,0.]),score([-.1,0.]))
        self.assertGreater(score([.1,0.],height=.1),score([.1,0.],height=.066))
        self.assertGreater(score([.1,0.],turn=0.),score([.1,0.],turn=.3))

    def test_new_walking_commands_cover_motion_and_stop(self):
        env=SnoopEnv(task='walk',walk_reward='tracking_v2')
        try:
            commands=[]
            for seed in range(80):
                _,info=env.reset(seed=seed)
                self.assertEqual(info['walk_reward'],'tracking_v2')
                commands.append(env.command.copy())
            commands=np.asarray(commands)
            self.assertTrue(np.any(np.all(commands==0.,axis=1)))
            self.assertTrue(np.any(commands[:,0]>.05) and np.any(commands[:,0]<-.05))
            self.assertTrue(np.any(commands[:,1]>.04) and np.any(commands[:,1]<-.04))
            self.assertTrue(np.any(np.abs(commands[:,2])>.09))
        finally:env.close()

    def test_trot_requires_alternating_diagonal_support(self):
        self.assertEqual(diagonal_support([True,False,False,True]),1)
        self.assertEqual(diagonal_support([False,True,True,False]),2)
        for contacts in ([True]*4,[False]*4,[True,True,False,False]):
            self.assertEqual(diagonal_support(contacts),0)
        env=SnoopEnv(task='trot',walk_reward='legacy',horizon=30)
        try:
            obs,info=env.reset(seed=1)
            self.assertEqual(obs.shape,(45,))
            self.assertEqual(info['walk_reward'],'tracking_v2')
            for _ in range(10):
                _,_,_,_,info=env.step(np.zeros(12))
                self.assertFalse(info['is_success'])
            self.assertEqual(info['trot_transitions'],0)
        finally:env.close()
def test_optional_action_delay_applies_old_target_before_new_target():
    import numpy as np
    from simulation.snoop_env import SnoopEnv

    movements = []
    for delay in (0., 40.):
        env = SnoopEnv(task='trot', action_delay_ms=delay)
        try:
            env.reset(seed=1)
            before = env.data.qpos[env.qaddr].copy()
            action = np.zeros(12)
            action[0] = .5
            env.step(action)
            movements.append(abs(float(env.data.qpos[env.qaddr][0]-before[0])))
            assert env.data.ctrl[0] > 0
        finally:
            env.close()
    assert movements[1] < movements[0]*.5


def test_action_delay_jitter_is_seeded_and_bounded():
    from simulation.snoop_env import SnoopEnv

    env = SnoopEnv(task='trot', action_delay_ms=38., action_delay_jitter_ms=4.)
    try:
        _, first = env.reset(seed=42)
        _, repeated = env.reset(seed=42)
        assert first['action_delay_ms'] == repeated['action_delay_ms']
        assert 34 <= first['action_delay_ms'] <= 42
    finally:
        env.close()
