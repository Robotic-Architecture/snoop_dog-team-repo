"""Simulation-only residual controller around the stock forward gait.

The policy can improve the reference using feedback; it does not receive
privileged simulated velocity. This is a separate 47-observation interface,
so policies for the 45-observation direct controller cannot be resumed here.
"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from simulation.geometry import RADIANS_PER_TICK
from simulation.telemetry import SIGNS
from simulation.build_model import NOMINAL
from simulation.stock_gait import targets


class TrotResidual(gym.Wrapper):
    def __init__(self, env, residual_scale=0.35, period=0.4, command_speed=0.1):
        super().__init__(env)
        if env.task != 'trot':
            raise ValueError('residual controller requires the trot task')
        if not 0 < residual_scale <= 1 or period <= 0 or command_speed <= 0:
            raise ValueError('invalid residual controller configuration')
        self.residual_scale=float(residual_scale)
        self.period=float(period)
        self.command_speed=float(command_speed)
        self.phase=0.
        self.observation_space=spaces.Box(-np.inf,np.inf,shape=(47,),dtype=np.float32)

    def _observation(self, obs):
        return np.concatenate((obs, np.array([np.sin(2*np.pi*self.phase),
                                              np.cos(2*np.pi*self.phase)],dtype=np.float32)))

    def reference_action(self):
        ticks=np.asarray(targets(self.phase,1,0,self.env.calibration.zero))
        angles=np.asarray(SIGNS)*(ticks-np.asarray(NOMINAL))*RADIANS_PER_TICK
        return angles/self.env.action_scale

    def reset(self, **kwargs):
        obs,info=self.env.reset(**kwargs)
        self.phase=0.
        self.env.command[:]=[self.command_speed,0.,0.]
        obs=obs.copy()
        obs[-3:]=self.env.command
        return self._observation(obs),info

    def step(self, action):
        action=np.asarray(action,dtype=float)
        if action.shape!=(12,) or not np.isfinite(action).all():
            raise ValueError('expected 12 finite residual actions')
        reference=self.reference_action()
        combined=np.clip(reference+self.residual_scale*np.clip(action,-1.,1.),-1.,1.)
        obs,reward,terminated,truncated,info=self.env.step(combined)
        self.phase=(self.phase+self.env.frame_skip*self.env.model.opt.timestep/self.period)%1.
        info['residual_rms']=float(np.sqrt(np.mean(np.square(action))))
        return self._observation(obs),reward,terminated,truncated,info


class TrotResidualStraight(TrotResidual):
    """Forward residual gait conditioned on its heading relative to reset.

    Heading is ground truth in this provisional simulator. A real deployment
    needs a suitable heading estimate; this wrapper is not a hardware policy.
    """
    def __init__(self, env, **kwargs):
        super().__init__(env, **kwargs)
        self.observation_space=spaces.Box(-np.inf,np.inf,shape=(49,),dtype=np.float32)
        self.initial_heading=0.

    def heading_error(self):
        rotation=self.env.data.body('base').xmat.reshape(3,3)
        heading=np.arctan2(rotation[1,0],rotation[0,0])
        return float(np.arctan2(np.sin(heading-self.initial_heading),np.cos(heading-self.initial_heading)))

    def _heading_observation(self, obs):
        error=self.heading_error()
        return np.concatenate((obs,np.array([np.sin(error),np.cos(error)],dtype=np.float32)))

    def reset(self, **kwargs):
        obs,info=super().reset(**kwargs)
        rotation=self.env.data.body('base').xmat.reshape(3,3)
        self.initial_heading=float(np.arctan2(rotation[1,0],rotation[0,0]))
        return self._heading_observation(obs),info

    def step(self, action):
        obs,reward,terminated,truncated,info=super().step(action)
        error=self.heading_error()
        # Smooth bounded cost distinguishes accumulated heading drift from
        # instantaneous yaw rate, which the base reward already penalizes.
        cost=1.5*(1.-np.cos(error))
        info['reward_terms']=dict(info.get('reward_terms',{}),heading_penalty=-float(cost))
        info['heading_error_rad']=error
        return self._heading_observation(obs),reward-cost,terminated,truncated,info


class TrotOmni(TrotResidualStraight):
    """Command-conditioned residual gait with a manually staged curriculum.

    Heading tracking uses simulator ground truth; unsuitable for deployment
    until an equivalent real heading estimator is validated.
    """
    spin_sign=1
    spin_scale=1.
    def __init__(self, env, stage='forward', **kwargs):
        super().__init__(env, **kwargs)
        if stage not in ('forward','gentle','lateral','basic','omni','lateral-continuous','omni-continuous','focus-v3'):
            raise ValueError('unknown command stage')
        self.stage=stage
        self.target_command=np.zeros(3)
        self.next_command_step=0
        self.desired_heading=0.

    def heading_error(self):
        rotation=self.env.data.body('base').xmat.reshape(3,3)
        heading=np.arctan2(rotation[1,0],rotation[0,0])
        return float(np.arctan2(np.sin(heading-self.desired_heading),np.cos(heading-self.desired_heading)))

    def _choose_command(self):
        rng=self.env.np_random
        if self.stage=='forward':
            target=np.array([.1,0.,0.])
        elif self.stage=='gentle':
            choices=[[.1,0.,0.],[.1,0.,0.],[.1,0.,0.],[.1,0.,0.],
                     [.1,.02,0.],[.1,-.02,0.],[.1,0.,.08],[.1,0.,-.08]]
            target=np.array(choices[int(rng.integers(len(choices)))],dtype=float)
        elif self.stage=='lateral':
            choices=[[.1,0.,0.]]*6 + [[.1,.02,0.],[.1,-.02,0.],
                     [.1,0.,.08],[.1,0.,-.08],[.05,.03,0.],[.05,-.03,0.],
                     [0.,.03,0.],[0.,-.03,0.]]
            target=np.array(choices[int(rng.integers(len(choices)))],dtype=float)
        else:
            choices=[[.1,0,0],[-.07,0,0],[0,.06,0],[0,-.06,0],
                     [0,0,.25],[0,0,-.25],[0,0,0]]
            if self.stage=='omni':
                choices += [[.07,.05,0],[.07,-.05,0],[-.06,.04,0],[-.06,-.04,0],
                            [.08,0,.2],[.08,0,-.2]]
            # Keep straight ahead well represented throughout the curriculum.
            target=np.array(choices[0] if rng.random()<.3 else choices[int(rng.integers(len(choices)))],dtype=float)
        self.target_command=target
        self.next_command_step=self.env.steps+int(rng.integers(60,121))

    def reference_action(self):
        from simulation.stock_gait import directional_targets
        vx,vy,yaw=self.env.command
        speed=float(np.hypot(vx,vy))
        translate=min(speed/.1,1.)
        turn=self.spin_scale*min(abs(yaw)/.25,1.)
        total=max(1.,translate+turn)
        result=np.zeros(12)
        if speed>1e-8:
            ticks=np.asarray(directional_targets(self.phase,np.degrees(np.arctan2(vy,vx)),0,self.env.calibration.zero))
            result+=(translate/total)*np.asarray(SIGNS)*(ticks-np.asarray(NOMINAL))*RADIANS_PER_TICK/self.env.action_scale
        if turn>1e-8:
            ticks=np.asarray(directional_targets(self.phase,0,self.spin_sign*(1 if yaw>0 else -1),self.env.calibration.zero))
            result+=(turn/total)*np.asarray(SIGNS)*(ticks-np.asarray(NOMINAL))*RADIANS_PER_TICK/self.env.action_scale
        return result

    def reset(self, **kwargs):
        obs,info=super().reset(**kwargs)
        self.desired_heading=self.initial_heading
        self._choose_command()
        # Begin from the reference forward gait to preserve the transferred actor.
        self.env.command[:]=[.1,0.,0.]
        obs[42:45]=self.env.command
        obs[-2:]=[0.,1.]
        return obs,dict(info,command_stage=self.stage)

    def step(self, action):
        if self.env.steps>=self.next_command_step:self._choose_command()
        dt=self.env.frame_skip*self.env.model.opt.timestep
        # Slew commands so reference and observation transitions are gradual.
        self.env.command[:]+=np.clip(self.target_command-self.env.command,[-.3*dt,-.3*dt,-.8*dt],[.3*dt,.3*dt,.8*dt])
        self.desired_heading+=float(self.env.command[2])*dt
        obs,reward,terminated,truncated,info=super().step(action)
        self._command_diagnostics(info)
        return obs,reward,terminated,truncated,info

    def _command_diagnostics(self,info):
        info['command']=self.env.command.copy().tolist()
        info['command_stage']=self.stage
        rotation=self.env.data.body('base').xmat.reshape(3,3)
        heading=rotation[:2,0]
        heading=heading/max(float(np.linalg.norm(heading)),1e-12)
        velocity=self.env.data.qvel[:2]
        body_velocity=np.array([velocity@heading,velocity@np.array([-heading[1],heading[0]])])
        tracking_error=float(np.linalg.norm(body_velocity-self.env.command[:2]))
        info['velocity_error_m_s']=tracking_error
        # This is an instantaneous diagnostic; comprehensive validation uses
        # the separate fixed-scenario evaluator over complete episodes.
        info['is_success']=bool(info.get('is_success',False) and tracking_error<.05
                                and abs(info['heading_error_rad'])<np.deg2rad(20.))


class TrotOmniCorrected(TrotOmni):
    """Versioned reference: yaw sign corrected and spin amplitude reduced.

    The historical TrotOmni remains unchanged for old checkpoints. The 0.25
    amplitude is a provisional simulation heuristic, not a calibrated servo
    or speed model.
    """
    spin_sign=-1
    spin_scale=.25


class TrotOmniFootspace(TrotOmniCorrected):
    """Foot-space gait with gyro-integrated actor heading; simulation reward is privileged."""
    def __init__(self,env,**kwargs):
        super().__init__(env,**kwargs)
        self.estimated_yaw=0.

    def reset(self, **kwargs):
        self.estimated_yaw=0.
        return super().reset(**kwargs)

    def _heading_observation(self,obs):
        # Relative heading integrates the same estimated gyro/gravity inputs
        # exposed to the actor. It can drift and is not hardware-validated.
        desired=self.desired_heading-self.initial_heading
        error=self.estimated_yaw-desired
        return np.concatenate((obs,np.array([np.sin(error),np.cos(error)],dtype=np.float32)))

    def _choose_command(self):
        if self.stage=='focus-v3':
            rng=self.env.np_random
            choice=rng.random()
            # Keep 40% forward while providing more examples of the two
            # observed weak directions. Ranges remain deliberately modest.
            if choice<.30:target=[.1,0.,0.]
            elif choice<.40:target=[rng.uniform(.07,.12),0.,0.]
            elif choice<.60:target=[0.,rng.uniform(.02,.04),0.]
            elif choice<.70:target=[0.,-rng.uniform(.02,.04),0.]
            elif choice<.85:target=[rng.uniform(.06,.1),0.,-rng.uniform(.05,.1)]
            elif choice<.90:target=[rng.uniform(.06,.1),0.,rng.uniform(.05,.1)]
            elif choice<.95:target=[rng.uniform(.05,.1),rng.uniform(-.03,.03),0.]
            else:target=[0.,0.,0.]
            self.target_command=np.asarray(target,dtype=float)
            self.next_command_step=self.env.steps+int(rng.integers(60,121))
            return
        if self.stage not in ('lateral-continuous','omni-continuous'):
            return super()._choose_command()
        rng=self.env.np_random
        choice=rng.random()
        # Retain exact and varying forward commands, then introduce one new
        # motion dimension at a time. This is a fixed curriculum, not an
        # assertion that the robot has mastered the sampled commands.
        if choice<.30:target=[.1,0.,0.]
        elif choice<.45:target=[rng.uniform(.06,.12),0.,0.]
        elif choice<.60:target=[rng.uniform(.04,.1),rng.uniform(-.03,.03),0.]
        elif choice<.70:target=[rng.uniform(.06,.1),0.,rng.uniform(-.08,.08)]
        elif choice<.85:target=[0.,rng.choice([-1.,1.])*rng.uniform(.015,.04),0.]
        elif choice<.90:target=[0.,0.,0.]
        elif self.stage=='lateral-continuous':target=[.1,0.,0.]
        elif choice<.95:
            target=[-rng.uniform(.025,.08),rng.uniform(-.03,.03) if rng.random()<.5 else 0.,0.]
        else:
            target=[rng.uniform(-.04,.08) if rng.random()<.5 else 0.,0.,
                    rng.choice([-1.,1.])*rng.uniform(.05,.2)]
        self.target_command=np.asarray(target,dtype=float)
        self.next_command_step=self.env.steps+int(rng.integers(60,121))

    def reference_action(self):
        from simulation.stock_gait import footspace_targets
        vx,vy,yaw=self.env.command
        # A small heading feedback in lateral motion prevents the reference
        # itself from steadily rotating; the actor can still correct it.
        # This gain is provisional and based only on simulation comparisons.
        heading_error=self.estimated_yaw-(self.desired_heading-self.initial_heading)
        lateral_activity=min(abs(vy)/.03,1.)
        yaw+=float(np.clip(-.5*heading_error,-.15,.15))*lateral_activity
        ticks=np.asarray(footspace_targets(self.phase,vx,vy,yaw,self.env.calibration.zero))
        angles=np.asarray(SIGNS)*(ticks-np.asarray(NOMINAL))*RADIANS_PER_TICK
        return angles/self.env.action_scale

    def step(self, action):
        # Act on the command in the preceding observation. Advance the command
        # only after the step, then expose it in the next observation. This
        # aligns the policy and reference controller during transitions.
        dt=self.env.frame_skip*self.env.model.opt.timestep
        self.desired_heading+=float(self.env.command[2])*dt
        obs,reward,terminated,truncated,info=TrotResidualStraight.step(self,action)
        self._command_diagnostics(info)
        yaw_rate_estimate=-float(np.dot(obs[:3],obs[3:6]))
        self.estimated_yaw+=yaw_rate_estimate*dt
        error=self.estimated_yaw-(self.desired_heading-self.initial_heading)
        obs[-2:]=[np.sin(error),np.cos(error)]
        info['estimated_yaw_rate_rad_s']=yaw_rate_estimate
        if self.env.steps>=self.next_command_step:self._choose_command()
        self.env.command[:]+=np.clip(self.target_command-self.env.command,
                                    [-.3*dt,-.3*dt,-.8*dt],[.3*dt,.3*dt,.8*dt])
        obs=obs.copy()
        obs[42:45]=self.env.command
        return obs,reward,terminated,truncated,info
