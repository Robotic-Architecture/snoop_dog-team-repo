"""Provisional Gymnasium environment; simulation only, never commands hardware."""
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import yaml

from simulation.observations import Calibration, Observations
from simulation.telemetry import SIGNS
from simulation.build_model import NOMINAL, ROOT, WIGGLE, SERVO_NO_LOAD_RAD_S
from simulation.sensor_noise import (add_stationary_noise, SERVO_OFFSETS_US, IMU_OFFSET_US,
                                     WINDOW_SERVO_OFFSETS_US, WINDOW_IMU_OFFSET_US)
from simulation.servo_model import torque_speed_limits
from simulation.planar_workspace import project_path
from simulation.walk_reward import walking_reward_terms, walking_reward_v3, diagonal_support

MODEL = Path(__file__).resolve().parents[1] / 'assets/robots/snoop/snoop.xml'
TASKS = ('stand', 'walk', 'trot', 'push_recovery', 'getup', 'hind_balance', 'front_balance', 'biped_walk', 'jump')


class SnoopEnv(gym.Env):
    """20 Hz control over a provisional closed-chain model.

    Actor observation: gyro, projected gravity, motor displacement, motor
    velocity, applied action, commanded vx/vy/yaw rate. Ground truth velocity is
    used only to compute reward and is never part of the actor observation.
    """
    metadata = {'render_modes': []}

    def __init__(self, task='stand', randomize=False, horizon=500, model_path=MODEL,
                 servo_path=ROOT/'calibration/servos.yaml', imu_path=ROOT/'calibration/imu.yaml',
                 sensor_noise=False, sensor_timing=False, servo_envelope=False, walk_reward='legacy',
                 imu_average=False, timing_profile='legacy', workspace_guard=False,
                 randomization_probability=1., max_step_ticks=None, action_delay_ms=0., action_delay_jitter_ms=0.):
        if task not in TASKS:
            raise ValueError(f'task must be one of {TASKS}')
        if not isinstance(horizon, int) or horizon <= 0:
            raise ValueError('horizon must be a positive integer')
        if walk_reward not in ('legacy','tracking_v2','tracking_v3'):
            raise ValueError('unknown walk reward version')
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        if self.model.nu != 12 or self.model.neq != 4:
            raise ValueError('unexpected model topology')
        self.data = mujoco.MjData(self.model)
        self.task, self.randomize, self.horizon = task, bool(randomize), horizon
        if not 0. <= randomization_probability <= 1.:
            raise ValueError('randomization_probability must be in [0, 1]')
        self.randomization_probability=float(randomization_probability)
        self.sensor_noise=bool(sensor_noise)
        self.sensor_timing=bool(sensor_timing)
        self.workspace_guard=bool(workspace_guard)
        if timing_profile not in ('legacy','window-disarmed'):
            raise ValueError('unknown timing profile')
        self.timing_profile=timing_profile
        self.servo_offsets_us=(SERVO_OFFSETS_US if timing_profile=='legacy' else WINDOW_SERVO_OFFSETS_US).copy()
        self.imu_offset_us=IMU_OFFSET_US if timing_profile=='legacy' else WINDOW_IMU_OFFSET_US
        self.servo_envelope=bool(servo_envelope)
        # Optional 50 ms IMU averaging approximates high-rate acquisition.
        # Firmware has an opt-in window, qualified only with motors disarmed;
        # equivalence during real motion remains unverified.
        self.imu_average=bool(imu_average)
        self._imu_average_sample=None
        self.walk_reward=('tracking_v2' if task=='trot' and walk_reward=='legacy' else walk_reward)
        self._position_history=None
        self._reward_velocity_world=np.zeros(2,dtype=float)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(45,), dtype=np.float32)
        self.action_space = spaces.Box(-1., 1., shape=(12,), dtype=np.float32)
        self.frame_skip = 25
        period_ms = self.frame_skip*self.model.opt.timestep*1000.
        if (not np.isfinite(action_delay_ms) or not np.isfinite(action_delay_jitter_ms) or
                action_delay_jitter_ms < 0 or action_delay_ms-action_delay_jitter_ms < 0 or
                action_delay_ms+action_delay_jitter_ms >= period_ms-self.model.opt.timestep*500.):
            raise ValueError('action delay must be nonnegative and shorter than one control period')
        self.action_delay_ms = float(action_delay_ms)
        self.action_delay_jitter_ms = float(action_delay_jitter_ms)
        self.action_delay_substeps = int(round(self.action_delay_ms/(self.model.opt.timestep*1000.)))
        if self.action_delay_substeps >= self.frame_skip:
            raise ValueError('rounded action delay must be shorter than one control period')
        self.history_steps=int(np.ceil((self.imu_offset_us-int(self.servo_offsets_us.min())) /
                                       (self.model.opt.timestep*1e6)))
        if not 1<=self.history_steps<=self.frame_skip:
            raise ValueError('timing profile exceeds control period')
        # Mathematical coverage of the stock gait, not measured safe limits.
        self.action_scale = np.array([.35 if i in WIGGLE else .6 for i in range(12)])
        # This is a target slew bound, not an identified motor speed model.
        # The previous 0.04 rad per step prevented the stock gait itself.
        self.max_target_change = SERVO_NO_LOAD_RAD_S * self.frame_skip * self.model.opt.timestep
        self.tick = 5*np.pi/(3*1024)
        if max_step_ticks is not None:
            if type(max_step_ticks) is not int or max_step_ticks < 1:
                raise ValueError('max_step_ticks must be a positive integer')
            self.max_target_change=min(self.max_target_change,max_step_ticks*self.tick)
        self.max_step_ticks=max_step_ticks
        ids = [self.model.joint(f'motor_{i}').id for i in range(12)]
        self.qaddr = np.array([self.model.jnt_qposadr[i] for i in ids])
        self.vaddr = np.array([self.model.jnt_dofadr[i] for i in ids])
        self.mass0 = self.model.body_mass.copy()
        self.inertia0 = self.model.body_inertia.copy()
        self.friction0 = self.model.geom_friction.copy()
        self.force0 = self.model.actuator_forcerange.copy()
        self.gain0 = self.model.actuator_gainprm.copy()
        self.bias0 = self.model.actuator_biasprm.copy()
        servo=yaml.safe_load(Path(servo_path).read_text())
        imu=yaml.safe_load(Path(imu_path).read_text())
        self.calibration=Calibration(tuple(servo['zero_ticks']),imu['sensor_to_body'],imu['gyro_bias_sensor_rad_s'])
        self.nominal_ticks=tuple(NOMINAL)
        self.observation_builder=None
        self.sample_seq=0
        self.last_observation=None
        self.previous_action = np.zeros(12, dtype=np.float64)
        self.command = np.zeros(3, dtype=np.float64)
        self.steps = 0
        self.push_direction = np.zeros(2)
        self.biped_progress_m = 0.
        self.ground_geom = self.model.geom('ground').id
        self.foot_geoms = tuple(self.model.geom(f'foot_{i}').id for i in range(4))
        self.jump_air_time = 0.
        self.jump_takeoff = False
        self.jump_flight = False
        self.jump_landed = False
        self.success_hold_steps = 0
        self.foot_air_time=np.zeros(4)
        self.trot_pair=0;self.trot_transitions=0;self.trot_progress_m=0.

    def _ground_contacts(self):
        """Return all ground contact and four foot-specific contact flags."""
        feet = np.zeros(4, dtype=bool)
        touching = False
        for contact in self.data.contact:
            if contact.dist > 0:
                continue
            a, b = contact.geom1, contact.geom2
            if a != self.ground_geom and b != self.ground_geom:
                continue
            touching = True
            other = b if a == self.ground_geom else a
            for leg, geom in enumerate(self.foot_geoms):
                if other == geom:
                    feet[leg] = True
        return touching, feet

    def _randomize(self):
        active=self.randomize and (self.randomization_probability>=1. or
               (self.randomization_probability>0. and self.np_random.random()<self.randomization_probability))
        scale = self.np_random.uniform(.9, 1.1) if active else 1.
        friction = self.np_random.uniform(.8, 1.2) if active else 1.
        strength = self.np_random.uniform(.8, 1.) if active else 1.
        gain = self.np_random.uniform(.8, 1.2) if active else 1.
        self.model.body_mass[:] = self.mass0 * scale
        self.model.body_inertia[:] = self.inertia0 * scale
        self.model.geom_friction[:] = self.friction0
        self.model.geom_friction[:, 0] *= friction
        self.model.actuator_forcerange[:] = self.force0 * strength
        self.model.actuator_gainprm[:] = self.gain0
        self.model.actuator_biasprm[:] = self.bias0
        self.model.actuator_gainprm[:, 0] *= gain
        self.model.actuator_biasprm[:, 1] *= gain
        mujoco.mj_setConst(self.model, self.data)
        return {'active':active, 'mass_scale': scale, 'friction_scale': friction,
                'strength_scale': strength, 'gain_scale': gain}

    def _sample(self, *, t_us, static=False):
        """Construct a quantized SnoopLink-like sensor sample.

        Optional timing uses median stationary acquisition offsets; it does not
        model serial transport latency. Warmup assumes a stationary pose.
        """
        positions_rad=self.data.qpos[self.qaddr]
        if self.sensor_timing and not static and self._position_history is not None:
            times,history=self._position_history
            delays=(self.imu_offset_us-self.servo_offsets_us)*1e-6
            positions_rad=np.array([np.interp(-delay,times,history[:,i]) for i,delay in enumerate(delays)])
        raw=np.asarray(self.nominal_ticks)+np.asarray(SIGNS)*positions_rad/self.tick
        if not np.isfinite(raw).all() or np.any(raw<0) or np.any(raw>1023):
            raise FloatingPointError('simulated motor reading outside tick range')
        positions=np.floor(raw+.5).astype(int).tolist()
        if static:
            rotation=self.data.body('base').xmat.reshape(3,3)
            acceleration=-(rotation.T@np.array([0.,0.,-9.80665]))
            gyro=np.zeros(3)
        else:
            if self.imu_average and self._imu_average_sample is not None:
                acceleration,gyro=(x.copy() for x in self._imu_average_sample)
            else:
                acceleration=self.data.sensor('accelerometer').data.copy()
                gyro=self.data.sensor('gyro').data.copy()
        rotation=self.calibration.rotation
        sensor_acc=rotation.T@acceleration
        sensor_gyro=rotation.T@gyro+np.asarray(self.calibration.gyro_bias)
        if self.sensor_noise:
            sensor_acc,sensor_gyro=add_stationary_noise(self.np_random,sensor_acc,sensor_gyro)
        imu_offset=self.imu_offset_us if self.sensor_timing else 0
        return {'session':1,'seq':self.sample_seq,'t_us':(int(t_us)-imu_offset)&0xffffffff,
                'p_us':self.servo_offsets_us.tolist() if self.sensor_timing else [0]*12,
                'imu_us':imu_offset,'p':positions,
                'acc':sensor_acc.tolist(),'gyro':sensor_gyro.tolist()}

    def _observation(self):
        state=self._sample(t_us=200000+round(self.data.time*1e6))
        obs=self.observation_builder.update(state,self.previous_action,self.command)
        self.sample_seq=(self.sample_seq+1)&0xffffffff
        if obs is None or obs.shape != (45,) or not np.isfinite(obs).all():
            raise FloatingPointError('simulated observation unavailable')
        self.last_observation=obs.copy()
        return obs

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        delay = self.action_delay_ms
        if self.action_delay_jitter_ms:
            delay += self.np_random.uniform(-self.action_delay_jitter_ms,self.action_delay_jitter_ms)
        self.action_delay_substeps = int(round(delay/(self.model.opt.timestep*1000.)))
        params = self._randomize()
        self._stall_torque=np.max(np.abs(self.model.actuator_forcerange),axis=1).copy()
        mujoco.mj_resetData(self.model, self.data)
        self.previous_action[:] = 0
        self.command[:] = 0
        if self.task in ('walk', 'trot', 'biped_walk'):
            self.command[:] = self.np_random.uniform([-.2, -.1, -.4], [.2, .1, .4])
            if self.task=='trot':
                # Begin with straight forward/backward trot and occasional stop.
                self.command[:]=0.
                if self.np_random.random()>=.1:
                    sign=1. if self.np_random.random()<.75 else -1.
                    self.command[0]=sign*self.np_random.uniform(.07,.15)
            if self.task=='walk' and self.walk_reward=='tracking_v2':
                # Mix stop, turn, straight, lateral and combined commands.
                # Most movement commands are large enough to distinguish them
                # from standing still, at the scale of this small robot.
                choice=self.np_random.random();self.command[:]=0.
                if choice<.1:pass
                elif choice<.2:
                    self.command[2]=self.np_random.choice((-1.,1.))*self.np_random.uniform(.1,.3)
                elif choice<.6:
                    self.command[0]=self.np_random.choice((-1.,1.))*self.np_random.uniform(.06,.15)
                elif choice<.8:
                    self.command[1]=self.np_random.choice((-1.,1.))*self.np_random.uniform(.05,.1)
                else:
                    angle=self.np_random.uniform(-np.pi,np.pi)
                    speed=self.np_random.uniform(.08,.15)
                    self.command[:2]=[speed*np.cos(angle),np.clip(speed*np.sin(angle),-.1,.1)]
                    self.command[2]=self.np_random.uniform(-.3,.3)
            if self.task == 'biped_walk':
                # Require a nonzero forward or backward command so that
                # balancing in place cannot satisfy the walking task.
                direction = 1. if self.np_random.integers(0,2) else -1.
                self.command[0] = direction*self.np_random.uniform(.05,.2)
        if self.task == 'getup':
            # Start upside down; getup must not terminate merely for being down.
            self.data.qpos[2]=.04
            self.data.qpos[3:7]=[0., 1., 0., 0.]
        self.push_direction[:] = 0
        if self.task == 'push_recovery':
            theta=self.np_random.uniform(-np.pi,np.pi)
            self.push_direction[:]=[np.cos(theta),np.sin(theta)]
        self.steps = 0
        self.biped_progress_m = 0.
        self.jump_air_time = 0.
        self.jump_takeoff = False
        self.jump_flight = False
        self.jump_landed = False
        self.success_hold_steps = 0
        self.foot_air_time[:]=0.
        self.trot_pair=0;self.trot_transitions=0;self.trot_progress_m=0.
        self._position_history=None
        self._imu_average_sample=None
        self._reward_velocity_world[:]=0.
        mujoco.mj_forward(self.model, self.data)
        self.observation_builder=Observations(self.calibration,self.nominal_ticks,reference_ticks=self.nominal_ticks)
        self.sample_seq=0
        obs=None
        for i in range(5):
            obs=self.observation_builder.update(self._sample(t_us=i*50000,static=True),self.previous_action,self.command)
            self.sample_seq+=1
        if obs is None:raise FloatingPointError('simulated estimator warmup failed')
        self.last_observation=obs.copy()
        return obs, {'randomization': params, 'action_delay_ms':self.action_delay_substeps*self.model.opt.timestep*1000., 'sensor_noise':self.sensor_noise,
                     'sensor_timing':self.sensor_timing,'timing_profile':self.timing_profile,'servo_envelope':self.servo_envelope,
                     'imu_average':self.imu_average,'workspace_guard':self.workspace_guard,
                     'walk_reward':self.walk_reward,
                     'model_status': 'provisional',
                     'estimator_warmup':'synthetic stationary samples'}

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (12,) or not np.isfinite(action).all():
            raise ValueError('expected 12 finite actions')
        # Limit in integer ticks: rounding after a continuous rate limit can
        # otherwise exceed that limit by half a tick.
        requested_ticks = np.rint(np.clip(action, -1, 1)*self.action_scale/self.tick).astype(int)
        previous_ticks = np.rint(self.previous_action*self.action_scale/self.tick).astype(int)
        max_step_ticks = int(np.floor(self.max_target_change/self.tick))
        limits = np.floor(self.action_scale/self.tick).astype(int)
        applied_ticks = np.clip(requested_ticks, previous_ticks-max_step_ticks,
                                previous_ticks+max_step_ticks)
        applied_ticks = np.clip(applied_ticks, -limits, limits)
        workspace_clipped=False
        if self.workspace_guard:
            signs=np.asarray(SIGNS)
            start=np.asarray(NOMINAL)+signs*previous_ticks
            goal=np.asarray(NOMINAL)+signs*applied_ticks
            projected,workspace_clipped=project_path(start,goal,np.asarray(self.calibration.zero))
            applied_ticks=signs*(np.asarray(projected)-np.asarray(NOMINAL))
        applied = applied_ticks*self.tick
        previous_control = self.data.ctrl.copy()
        self.data.ctrl[:] = previous_control if self.action_delay_substeps else applied
        previous = self.previous_action.copy()
        self.previous_action = applied/self.action_scale
        self.data.xfrc_applied[:] = 0
        if self.task == 'push_recovery' and 40 <= self.steps < 44:
            # Four control periods of 1 N; simulation only, not a real test.
            self.data.xfrc_applied[self.model.body('base').id, :2] = self.push_direction
        self._position_history=None
        history=[]
        imu_acc_sum=np.zeros(3);imu_gyro_sum=np.zeros(3)
        if self.task == 'jump' or self.servo_envelope or self.imu_average or self.action_delay_substeps:
            # Inspect each physics substep so brief flight is not hidden by
            # the 50 ms control period. Height is measured from the initial
            # nominal base height, not from an unverified physical dimension.
            for substep in range(self.frame_skip):
                if substep == self.action_delay_substeps:
                    self.data.ctrl[:] = applied
                if self.sensor_timing and substep >= self.frame_skip-self.history_steps:
                    history.append(self.data.qpos[self.qaddr].copy())
                if self.servo_envelope:
                    lower,upper=torque_speed_limits(self.data.qvel[self.vaddr],self._stall_torque,
                                                    SERVO_NO_LOAD_RAD_S)
                    self.model.actuator_forcerange[:,0]=lower
                    self.model.actuator_forcerange[:,1]=upper
                mujoco.mj_step(self.model, self.data)
                if self.imu_average:
                    imu_acc_sum+=self.data.sensor('accelerometer').data
                    imu_gyro_sum+=self.data.sensor('gyro').data
                if self.task != 'jump':continue
                touching, _ = self._ground_contacts()
                if not touching and self.data.qpos[2] > .105 and self.data.qvel[2] > .05:
                    self.jump_takeoff = True
                if self.jump_takeoff and not touching and self.data.qpos[2] > .114:
                    self.jump_air_time += self.model.opt.timestep
                    if self.jump_air_time >= .02:
                        self.jump_flight = True
                elif not self.jump_flight:
                    self.jump_air_time = 0.
                if self.jump_flight and touching:
                    self.jump_landed = True
        elif self.sensor_timing:
            mujoco.mj_step(self.model,self.data,nstep=self.frame_skip-self.history_steps)
            for _ in range(self.history_steps):
                history.append(self.data.qpos[self.qaddr].copy())
                mujoco.mj_step(self.model,self.data)
        else:
            mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        if self.imu_average:
            self._imu_average_sample=(imu_acc_sum/self.frame_skip,imu_gyro_sum/self.frame_skip)
        if self.sensor_timing:
            history.append(self.data.qpos[self.qaddr].copy())
            times=np.arange(-self.history_steps,1,dtype=float)*self.model.opt.timestep
            self._position_history=(times,np.asarray(history))
        self.steps += 1
        try:
            obs = self._observation()
        except (FloatingPointError,ValueError):
            # A stale/missing real observation would prevent a safe action.
            # End this simulation episode and flag the returned last sample.
            return self.last_observation.copy(), 0., True, False, {'observation_valid':False,
                                                                  'model_status':'provisional'}
        rotation = self.data.body('base').xmat.reshape(3,3)
        # Horizontal heading stays defined in a pitched-up pose by falling
        # back to the projected negative body z axis near vertical.
        heading=rotation[:2,0].copy()
        if np.linalg.norm(heading)<.1: heading=-rotation[:2,2].copy()
        heading /= max(np.linalg.norm(heading),1e-12)
        world_v=self.data.qvel[:2]
        velocity=np.array([np.dot(world_v,heading), np.dot(world_v,[-heading[1],heading[0]])])
        biped_step_progress=0.
        if self.task == 'biped_walk':
            desired=self.command[:2]
            biped_step_progress=float(np.dot(velocity,desired)/np.linalg.norm(desired)
                                       *self.frame_skip*self.model.opt.timestep)
        yaw_rate = float(-np.dot(obs[3:6],obs[:3]))
        tracking = float(np.exp(-4*np.sum((velocity-self.command[:2])**2)
                                - .5*(yaw_rate-self.command[2])**2))
        if self.task in ('hind_balance','biped_walk'):
            target_gravity = np.array([-1.,0.,0.])
        elif self.task == 'front_balance':
            target_gravity = np.array([1.,0.,0.])
        else:
            target_gravity = np.array([0.,0.,-1.])
        # Privileged ground-truth orientation is appropriate for the reward
        # and success criteria. The policy still sees only its IMU estimate.
        true_gravity=-rotation[2,:]
        upright = float(np.clip(np.dot(true_gravity,target_gravity), -1, 1))
        effort = float(np.mean(np.abs(self.data.actuator_force * self.data.qvel[self.vaddr])))
        smooth = float(np.mean((self.previous_action-previous)**2))
        height_reward = float(np.clip(self.data.qpos[2]/.1,0,1)) if self.task == 'getup' else 0.
        touching, feet = self._ground_contacts()
        if self.task in ('walk','trot') and self.walk_reward in ('tracking_v2','tracking_v3'):
            gyro_true=self.data.sensor('gyro').data
            yaw_true=float(-np.dot(true_gravity,gyro_true))
            reward_function=walking_reward_v3 if self.walk_reward=='tracking_v3' else walking_reward_terms
            reward_velocity=velocity
            if self.walk_reward=='tracking_v3':
                # The small robot's stance causes strong 20 Hz velocity
                # oscillations; compare the commanded speed against a short
                # world-frame exponential average, not instantaneous spikes.
                dt=self.frame_skip*self.model.opt.timestep
                alpha=1.-np.exp(-dt/.2)
                self._reward_velocity_world+=alpha*(world_v-self._reward_velocity_world)
                reward_velocity=np.array([np.dot(self._reward_velocity_world,heading),
                                          np.dot(self._reward_velocity_world,[-heading[1],heading[0]])])
            reward_terms=reward_function(reward_velocity,yaw_true,self.command,upright,
                                               self.data.qpos[2],self.data.qvel[2],gyro_true[:2],effort,smooth)
            # Reward a short swing at touchdown only if the body actually moves
            # in the requested direction, to avoid stationary paw tapping.
            first_contact=feet & (self.foot_air_time>0.)
            direction=np.linalg.norm(self.command[:2])
            moving_command=direction>(1e-9 if self.walk_reward=='tracking_v3' else .03)
            along=float(np.dot(reward_velocity,self.command[:2])/direction) if moving_command else 0.
            activity=float(np.clip(direction/.02,0.,1.)) if self.walk_reward=='tracking_v3' else 1.
            gain=float(np.clip(along/.05,0.,1.))*activity if moving_command else 0.
            air_bonus=.1*float(np.sum(np.clip(self.foot_air_time[first_contact]-.05,0.,.15)))*gain
            self.foot_air_time=np.where(feet,0.,np.minimum(self.foot_air_time+self.frame_skip*self.model.opt.timestep,.3))
            reward_terms['feet_air_time']=air_bonus
            if self.walk_reward=='tracking_v3':
                # Foot velocity on contacting geoms is privileged training
                # data; the deployed actor does not observe ground truth.
                slip=0.
                for leg,geom in enumerate(self.foot_geoms):
                    if feet[leg]:
                        spatial=np.zeros(6)
                        mujoco.mj_objectVelocity(self.model,self.data,mujoco.mjtObj.mjOBJ_GEOM,geom,spatial,0)
                        slip+=float(np.dot(spatial[3:5],spatial[3:5]))
                reward_terms['foot_slip_penalty']=-.025*min(slip/(.1**2),4.)
            if self.task=='trot':
                pair=diagonal_support(feet)
                moving=along>.02 and upright>.8
                changed=bool(pair and self.trot_pair and pair!=self.trot_pair and moving)
                if changed:self.trot_transitions+=1
                if pair:self.trot_pair=pair
                if pair and moving:
                    self.trot_progress_m+=along*self.frame_skip*self.model.opt.timestep
                reward_terms['diagonal_support']=.15*float(np.clip(along/.08,0.,1.)) if pair else 0.
                reward_terms['diagonal_alternation']=.15 if changed else 0.
            reward=float(sum(reward_terms.values()))
        else:
            reward_terms = {'tracking': tracking, 'upright': upright, 'height': height_reward,
                            'effort_penalty': -.01*effort, 'smoothness_penalty': -.02*smooth}
            reward = tracking + .5*upright + .25*height_reward + reward_terms['effort_penalty'] + reward_terms['smoothness_penalty']
        success = False
        if self.task in ('hind_balance', 'front_balance', 'biped_walk'):
            support = (1,3) if self.task != 'front_balance' else (0,2)
            lifted = (0,2) if self.task != 'front_balance' else (1,3)
            support_fraction = float(np.mean(feet[list(support)]))
            lifted_fraction = float(np.mean(~feet[list(lifted)]))
            balance_bonus = .2*support_fraction + .2*support_fraction*lifted_fraction
            reward_terms['balance_contacts'] = balance_bonus
            reward += balance_bonus
            balanced = bool(upright > .8 and support_fraction == 1. and lifted_fraction == 1.)
            self.success_hold_steps = self.success_hold_steps+1 if balanced else 0
            # One second of continuous contact and orientation, rather than a
            # single fortuitous simulation frame.
            success = self.success_hold_steps >= 20
            if self.task == 'biped_walk':
                # Count only progress while actually supported on the rear
                # legs; walking first on four legs then balancing is not bipedal.
                self.biped_progress_m = self.biped_progress_m+biped_step_progress if balanced else 0.
                success = success and self.biped_progress_m >= .05
        elif self.task == 'jump':
            height_bonus = float(np.clip((self.data.qpos[2]-.104)/.05, 0., 1.))
            flight_bonus = .5 if self.jump_flight and not self.jump_landed else 0.
            landed_stably = bool(self.jump_landed and touching and upright > .8
                                 and np.count_nonzero(feet) >= 2 and abs(self.data.qvel[2]) < .5)
            self.success_hold_steps = self.success_hold_steps+1 if landed_stably else 0
            success = self.success_hold_steps >= 6  # 0.3 s at 20 Hz
            landing_bonus = 2. if success else 0.
            reward_terms.update(jump_height=height_bonus, jump_flight=flight_bonus,
                                jump_landing=landing_bonus)
            reward += height_bonus + flight_bonus + landing_bonus
        if self.task == 'getup':
            terminated = False  # down is the initial condition, not failure
        elif self.task in ('hind_balance','front_balance','biped_walk'):
            terminated = bool(self.data.qpos[2] < .03)
        else:
            terminated = bool(self.data.qpos[2] < .055 or upright < .5)
        if self.task in ('walk','trot') and self.walk_reward in ('tracking_v2','tracking_v3') and terminated:
            reward_terms['fall_penalty']=-2.
            reward-=2.
        if workspace_clipped:
            reward_terms['workspace_projection_penalty']=-.25
            reward-=.25
        if self.task=='trot':
            success=bool(self.trot_transitions>=4 and self.trot_progress_m>=.05 and
                         self.data.qpos[2]>.08 and upright>.8)
        truncated = bool(self.steps >= self.horizon)
        if self.task == 'jump' and success:
            terminated = True
        return obs, float(reward), terminated, truncated, {'reward_terms': reward_terms,
                'is_success': success, 'foot_contacts': feet.tolist(),
                'success_hold_steps': self.success_hold_steps,
                'biped_progress_m':self.biped_progress_m if self.task=='biped_walk' else None,
                'trot_transitions':self.trot_transitions if self.task=='trot' else None,
                'trot_progress_m':self.trot_progress_m if self.task=='trot' else None,
                'observation_valid':True,'workspace_clipped':workspace_clipped,'model_status': 'provisional'}
