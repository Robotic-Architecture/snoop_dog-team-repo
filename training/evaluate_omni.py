"""Evaluate fixed velocity commands and transitions without any learning."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import mujoco
from stable_baselines3 import PPO
from simulation.snoop_env import SnoopEnv
from simulation.trot_residual import TrotOmni, TrotOmniCorrected, TrotOmniFootspace
from training.run_inputs import checkpoint_config, checkpoint_inputs

SCENARIOS={
    'forward':(.1,0.,0.), 'backward':(-.07,0.,0.),
    'left':(0.,.06,0.), 'right':(0.,-.06,0.),
    'turn_left':(0.,0.,.25), 'turn_right':(0.,0.,-.25),
    'diagonal_left':(.07,.05,0.), 'diagonal_right':(.07,-.05,0.),
    'stop':(0.,0.,0.),
    'gentle_left':(.1,.02,0.), 'gentle_right':(.1,-.02,0.),
    'gentle_turn_left':(.1,0.,.08), 'gentle_turn_right':(.1,0.,-.08),
    'slow_left':(0.,.03,0.), 'slow_right':(0.,-.03,0.),
    'slow_diagonal_left':(.05,.03,0.), 'slow_diagonal_right':(.05,-.03,0.),
}


def foot_contact_slip(model,data,ground_geom,foot_geoms):
    """Contact-point tangential speeds relative to the fixed horizontal ground.

    Only foot/ground contacts are counted. The measurement is sampled once per
    control step and is neither a substep peak nor a hardware measurement.
    """
    speeds=[]
    feet=set(foot_geoms)
    for contact in data.contact:
        if contact.dist>0:continue
        if contact.geom1==ground_geom:geom=contact.geom2
        elif contact.geom2==ground_geom:geom=contact.geom1
        else:continue
        if geom not in feet:continue
        spatial=np.zeros(6)
        mujoco.mj_objectVelocity(model,data,mujoco.mjtObj.mjOBJ_GEOM,geom,spatial,0)
        velocity=spatial[3:]+np.cross(spatial[:3],contact.pos-data.geom_xpos[geom])
        speeds.append(float(np.linalg.norm(velocity[:2])))
    return speeds


def run(checkpoint, names, steps=160, seed=1000, reference=False, randomize=False, settle_steps=40, render=False, timing_profile=None,workspace_guard=None,max_step_ticks=None):
    prior=checkpoint_config(checkpoint)
    if prior.get('controller') not in ('trot-omni','trot-omni-v2','trot-omni-v3'):
        raise ValueError('expected a trot-omni checkpoint')
    inputs,changed=checkpoint_inputs(checkpoint)
    policy=None if reference else PPO.load(checkpoint,device='cpu')
    rows=[]
    for number,name in enumerate(names):
        if name not in SCENARIOS and name!='transitions':raise ValueError('unknown scenario '+name)
        cls={'trot-omni':TrotOmni,'trot-omni-v2':TrotOmniCorrected,'trot-omni-v3':TrotOmniFootspace}[prior['controller']]
        env=cls(SnoopEnv(task='trot',horizon=steps,randomize=randomize,servo_envelope=prior.get('servo_envelope',False),
                               sensor_timing=prior.get('sensor_timing',False),sensor_noise=prior.get('sensor_noise',False),
                               timing_profile=timing_profile or prior.get('timing_profile','legacy'),
                               workspace_guard=prior.get('workspace_guard',False) if workspace_guard is None else workspace_guard,
                               max_step_ticks=max_step_ticks if max_step_ticks is not None else prior.get('max_step_ticks'),
                               action_delay_ms=prior.get('action_delay_ms',0.),
                               action_delay_jitter_ms=prior.get('action_delay_jitter_ms',0.),
                               walk_reward=prior.get('walk_reward','tracking_v2'),
                               imu_average=prior.get('imu_average',False),**(inputs or {})),stage='omni')
        viewer=None
        try:
            obs,reset_info=env.reset(seed=seed)
            base=env.unwrapped
            if render:
                import mujoco.viewer
                base.model.vis.headlight.ambient[:]=[.65,.65,.65]
                base.model.vis.headlight.diffuse[:]=[.8,.8,.8]
                viewer=mujoco.viewer.launch_passive(base.model,base.data)
                viewer.cam.distance=.6;viewer.cam.elevation=-20
            start=base.data.qpos[:2].copy()
            start_heading=env.initial_heading
            errors=[];filtered_errors=[];body_velocities=[];commands_applied=[]
            filtered_world=np.zeros(2);yaw_errors=[];heights=[];powers=[];yaw_rate_errors=[];reward_total=0.;info={}
            contact_speeds=[];body_tilts=[];target_rates=[]
            previous_target=base.data.ctrl.copy()
            terminated=False;interrupted=False;workspace_clips=0
            commands=[SCENARIOS[name]] if name!='transitions' else [SCENARIOS[n] for n in ('forward','left','stop','right','turn_left','forward')]
            for i in range(steps):
                started=time.monotonic()
                if viewer is not None and not viewer.is_running():
                    interrupted=True
                    break
                index=min(len(commands)-1,i*len(commands)//steps)
                env.target_command=np.array(commands[index],dtype=float)
                env.next_command_step=steps+1
                action=np.zeros(12) if reference else policy.predict(obs,deterministic=True)[0]
                obs,reward,terminated,truncated,info=env.step(action)
                workspace_clips+=bool(info.get('workspace_clipped',False))
                # v3 exposes the next command in the returned observation;
                # diagnostics must compare against the command just applied.
                applied_command=np.asarray(info.get('command',base.command))
                rotation=base.data.body('base').xmat.reshape(3,3)
                h=rotation[:2,0];h=h/max(np.linalg.norm(h),1e-12)
                v=base.data.qvel[:2]
                body_v=np.array([np.dot(v,h),np.dot(v,[-h[1],h[0]])])
                errors.append(float(np.linalg.norm(body_v-applied_command[:2])))
                alpha=1.-np.exp(-base.frame_skip*base.model.opt.timestep/.2)
                filtered_world+=alpha*(v-filtered_world)
                filtered_body=np.array([np.dot(filtered_world,h),np.dot(filtered_world,[-h[1],h[0]])])
                filtered_errors.append(float(np.linalg.norm(filtered_body-applied_command[:2])))
                body_velocities.append(body_v.copy())
                commands_applied.append(applied_command.copy())
                yaw_errors.append(abs(info['heading_error_rad']))
                body_tilts.append(float(np.degrees(np.arccos(np.clip(rotation[2,2],-1.,1.)))))
                contact_speeds.extend(foot_contact_slip(base.model,base.data,base.ground_geom,base.foot_geoms))
                period=base.frame_skip*base.model.opt.timestep
                target_rates.append(float(np.mean(np.abs(base.data.ctrl-previous_target))/period))
                previous_target=base.data.ctrl.copy()
                heights.append(float(base.data.qpos[2]))
                # Positive mechanical power proxy, sampled at control rate;
                # the sum is not battery/electrical power or peak substep load.
                powers.append(float(np.sum(np.abs(base.data.actuator_force*base.data.qvel[base.vaddr]))))
                true_yaw=float(rotation[2]@base.data.sensor('gyro').data)
                yaw_rate_errors.append(abs(true_yaw-applied_command[2]))
                reward_total+=reward
                if viewer is not None:
                    viewer.cam.lookat[:]=base.data.qpos[:3]
                    viewer.sync()
                    remaining=base.frame_skip*base.model.opt.timestep-(time.monotonic()-started)
                    if remaining>0:time.sleep(remaining)
                if terminated or truncated:break
            if not errors:break
            displacement=base.data.qpos[:2]-start
            forward=np.array([np.cos(start_heading),np.sin(start_heading)])
            lateral=np.array([-forward[1],forward[0]])
            rows.append({'scenario':name,'steps':len(errors),'terminated':bool(terminated),'interrupted':interrupted,
                         'workspace_clipped_steps':workspace_clips,
                         'observation_valid':bool(info.get('observation_valid',False)),
                         'displacement_initial_frame_m':[float(displacement@forward),float(displacement@lateral)],
                         'mean_velocity_error_m_s':float(np.mean(errors)),
                         'steady_mean_velocity_error_m_s':float(np.mean(errors[settle_steps:])) if len(errors)>settle_steps else None,
                         'steady_mean_filtered_velocity_error_m_s':float(np.mean(filtered_errors[settle_steps:])) if len(errors)>settle_steps else None,
                         'steady_mean_body_velocity_m_s':np.mean(body_velocities[settle_steps:],axis=0).tolist() if len(errors)>settle_steps else None,
                         'steady_mean_applied_command':np.mean(commands_applied[settle_steps:],axis=0).tolist() if len(errors)>settle_steps else None,
                         'mean_abs_heading_error_deg':float(np.degrees(np.mean(yaw_errors))),
                         'steady_mean_abs_heading_error_deg':float(np.degrees(np.mean(yaw_errors[settle_steps:]))) if len(yaw_errors)>settle_steps else None,
                         'max_abs_heading_error_deg':float(np.degrees(np.max(yaw_errors))),
                         'mean_body_tilt_deg':float(np.mean(body_tilts)),
                         'max_body_tilt_deg':float(np.max(body_tilts)),
                         'mean_motor_target_rate_rad_s':float(np.mean(target_rates)),
                         'mean_foot_contact_slip_m_s':float(np.mean(contact_speeds)) if contact_speeds else None,
                         'foot_contact_samples':len(contact_speeds),
                         'mean_abs_yaw_rate_error_rad_s':float(np.mean(yaw_rate_errors)),
                         'min_height_m':float(min(heights)),
                         'mean_abs_mechanical_power_total_W':float(np.mean(powers)),
                         'mean_abs_mechanical_power_per_motor_W':float(np.mean(powers)/base.model.nu),
                         'seed':seed,'randomization':reset_info['randomization'],
                         'trot_transitions':info.get('trot_transitions'), 'return':float(reward_total)})
        finally:
            if viewer is not None:
                viewer.close()
                # GLFW runs on a daemon thread; let it release the simulator
                # before its model/data and interpreter are destroyed.
                deadline=time.monotonic()+5.
                while viewer._sim() is not None and time.monotonic()<deadline:
                    time.sleep(.01)
            env.close()
    return {'checkpoint':str(Path(checkpoint).resolve()),'reference':reference,'changed_runtime_code':changed,
            'randomize':randomize,'settle_steps':settle_steps,'timing_profile':timing_profile or prior.get('timing_profile','legacy'),
            'workspace_guard':prior.get('workspace_guard',False) if workspace_guard is None else workspace_guard,
            'max_step_ticks':max_step_ticks if max_step_ticks is not None else prior.get('max_step_ticks'),
            'note':'Simulation provisoire ; vitesse et puissance non validées sur matériel.', 'scenarios':rows}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--scenario',choices=list(SCENARIOS)+['transitions','all'],default='all')
    p.add_argument('--steps',type=int,default=160)
    p.add_argument('--seed',type=int,default=1000)
    p.add_argument('--randomize',action='store_true',help='evaluate provisional randomized physics, not calibrated ranges')
    p.add_argument('--timing-profile',choices=['legacy','window-disarmed'],help='override acquisition timing profile for evaluation')
    p.add_argument('--workspace-guard',action=argparse.BooleanOptionalAction,default=None,
                   help='override the provisional simulated planar projection')
    p.add_argument('--max-step-ticks',type=int,help='override simulated target slew per control step')
    p.add_argument('--settle-steps',type=int,default=40,help='exclude initial command transition from steady metrics')
    p.add_argument('--reference',action='store_true',help='evaluate zero residual on same reference')
    p.add_argument('--render',action='store_true',help='show the specified scenario in the MuJoCo viewer')
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.steps<1 or a.settle_steps<0:p.error('steps must be positive and settle-steps non-negative')
    names=list(SCENARIOS)+['transitions'] if a.scenario=='all' else [a.scenario]
    content=json.dumps(run(a.checkpoint,names,a.steps,seed=a.seed,reference=a.reference,
                           randomize=a.randomize,settle_steps=a.settle_steps,render=a.render,timing_profile=a.timing_profile,workspace_guard=a.workspace_guard,max_step_ticks=a.max_step_ticks),indent=2)+'\n'
    if a.output:
        with a.output.open('x') as out:out.write(content)
    print(content,end='')


if __name__=='__main__':main()
