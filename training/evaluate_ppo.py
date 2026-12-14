"""Evaluate a trusted PPO checkpoint in simulation, without learning."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from simulation.snoop_env import SnoopEnv, TASKS
from simulation.trot_residual import TrotResidual, TrotResidualStraight, TrotOmni, TrotOmniCorrected, TrotOmniFootspace
BENCH_RADIUS, BENCH_STEP = 12, 2
from training.run_inputs import checkpoint_inputs,checkpoint_config


def saturated_motor_count(forces, force_ranges):
    """Count forces close to their active signed bound, at one sample."""
    forces=np.asarray(forces)
    bounds=np.asarray(force_ranges)
    active=np.where(forces>=0.,bounds[:,1],-bounds[:,0])
    # A zero bound and zero force alone do not show whether torque was requested.
    return int(np.count_nonzero((active>1e-12)&(np.abs(forces)>=.99*active)))


def evaluate(model, task, episodes=5, seed=1000, horizon=500, render=False, inputs=None,
             sensor_noise=False, sensor_timing=False, servo_envelope=False,walk_reward='legacy',controller='direct',command_stage='forward',imu_average=False,timing_profile='legacy',workspace_guard=False,max_step_ticks=None,action_delay_ms=0.,action_delay_jitter_ms=0.):
    if episodes < 1:
        raise ValueError('episodes must be positive')
    if task=='trot' and walk_reward=='legacy':walk_reward='tracking_v2'
    env=SnoopEnv(task=task, horizon=horizon, sensor_noise=sensor_noise,
                 sensor_timing=sensor_timing,servo_envelope=servo_envelope,walk_reward=walk_reward,imu_average=imu_average,timing_profile=timing_profile,workspace_guard=workspace_guard,max_step_ticks=max_step_ticks,action_delay_ms=action_delay_ms,action_delay_jitter_ms=action_delay_jitter_ms, **(inputs or {}))
    if controller=='trot-residual':env=TrotResidual(env)
    elif controller=='trot-straight':env=TrotResidualStraight(env)
    elif controller=='trot-omni':env=TrotOmni(env,stage=command_stage)
    elif controller=='trot-omni-v2':env=TrotOmniCorrected(env,stage=command_stage)
    elif controller=='trot-omni-v3':env=TrotOmniFootspace(env,stage=command_stage)
    elif controller!='direct':raise ValueError('unknown controller')
    base=env.unwrapped
    results=[];viewer=None
    try:
        if render:
            import mujoco.viewer
            viewer=mujoco.viewer.launch_passive(base.model,base.data)
            viewer.cam.distance=.65
            viewer.cam.elevation=-20
            viewer.cam.lookat[:]=[0.,0.,.07]
        for episode in range(episodes):
            obs,_=env.reset(seed=seed+episode)
            if hasattr(model,'reset_history'):model.reset_history()
            start=base.data.qpos[:3].copy()
            command=base.command.copy()
            min_height=float(start[2]); total=0.; success=False;tracking_errors=[]
            sampled_peak_joint_speed=0.; saturation_count=0; motor_samples=0
            previous_target_ticks=np.zeros(12,dtype=int)
            max_anchor_ticks=0;max_step_ticks=0;outside_anchor=0;outside_step=0
            ended=False; truncated=False; info={}
            interrupted=False
            for step in range(horizon):
                if viewer is not None and not viewer.is_running():
                    interrupted=True
                    break
                tick_start=time.monotonic()
                action,_=model.predict(obs,deterministic=True)
                obs,reward,ended,truncated,info=env.step(action)
                total+=reward
                min_height=min(min_height,float(base.data.qpos[2]))
                rotation=base.data.body('base').xmat.reshape(3,3)
                heading=rotation[:2,0].copy()
                if np.linalg.norm(heading)<.1:heading=-rotation[:2,2].copy()
                heading/=max(np.linalg.norm(heading),1e-12)
                world_v=base.data.qvel[:2]
                velocity=np.array([np.dot(world_v,heading),np.dot(world_v,[-heading[1],heading[0]])])
                applied_command=np.asarray(info.get('command',base.command))
                tracking_errors.append(float(np.linalg.norm(velocity-applied_command[:2])))
                # Samples are at the 20 Hz control rate, not substep maxima.
                sampled_peak_joint_speed=max(sampled_peak_joint_speed,float(np.max(np.abs(base.data.qvel[base.vaddr]))))
                saturation_count+=saturated_motor_count(base.data.actuator_force,base.model.actuator_forcerange)
                motor_samples+=len(base.data.actuator_force)
                # This compares relative target magnitudes, assuming a nominal
                # anchor; it does not send anything to a physical robot.
                target_ticks=np.rint(base.data.ctrl/base.tick).astype(int)
                max_anchor_ticks=max(max_anchor_ticks,int(np.max(np.abs(target_ticks))))
                max_step_ticks=max(max_step_ticks,int(np.max(np.abs(target_ticks-previous_target_ticks))))
                outside_anchor+=int(np.count_nonzero(np.abs(target_ticks)>BENCH_RADIUS))
                outside_step+=int(np.count_nonzero(np.abs(target_ticks-previous_target_ticks)>BENCH_STEP))
                previous_target_ticks=target_ticks
                success=success or bool(info.get('is_success',False))
                if viewer is not None:
                    viewer.cam.lookat[:]=base.data.qpos[:3]
                    viewer.sync()
                    remaining=base.frame_skip*base.model.opt.timestep-(time.monotonic()-tick_start)
                    if remaining>0:time.sleep(remaining)
                if ended or truncated:
                    break
            steps=len(tracking_errors)
            has_success=task in ('jump','front_balance','hind_balance','biped_walk','trot')
            results.append({'seed':seed+episode,'steps':steps,'return':float(total),
                            'command_vx_vy_yaw':command.tolist(),
                            'mean_horizontal_tracking_error_m_s':float(np.mean(tracking_errors)) if steps else None,
                            'sampled_peak_joint_speed_rad_s':sampled_peak_joint_speed if steps else None,
                            'sampled_fraction_torque_saturated':saturation_count/motor_samples if motor_samples else None,
                            'bench_comparison':{'assumed_anchor':'nominal',
                                'radius_ticks':BENCH_RADIUS,'step_ticks':BENCH_STEP,
                                'max_anchor_delta_ticks':max_anchor_ticks,
                                'max_step_delta_ticks':max_step_ticks,
                                'fraction_outside_radius':outside_anchor/motor_samples if motor_samples else None,
                                'fraction_outside_step':outside_step/motor_samples if motor_samples else None},
                            'displacement_m':(base.data.qpos[:3]-start).tolist(),
                            'min_height_m':min_height,'terminated':bool(ended),
                            'trot_transitions':info.get('trot_transitions'),
                            'trot_progress_m':info.get('trot_progress_m'),
                            'truncated':bool(truncated),'interrupted':interrupted,
                            'success':success if has_success else None,
                            'observation_valid':bool(info.get('observation_valid',False))})
            if interrupted:break
    finally:
        if viewer is not None:
            viewer.close()
            # launch_passive runs GLFW on a daemon thread. Let that thread
            # release the simulator before Python tears down GLFW at exit.
            deadline=time.monotonic()+5.
            while viewer._sim() is not None and time.monotonic()<deadline:
                time.sleep(.01)
        env.close()
    return {'task':task,'controller':controller,'sensor_noise':sensor_noise,'sensor_timing':sensor_timing,
            'servo_envelope':servo_envelope,'walk_reward':walk_reward,'episodes':results,
            'mean_return':float(np.mean([row['return'] for row in results])),
            'successes':sum(row['success'] is True for row in results) if has_success else None,
            'model_status':'provisional; simulation results do not validate hardware'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True,help='trusted local PPO checkpoint')
    parser.add_argument('--task',choices=TASKS,required=True)
    parser.add_argument('--walk-reward',choices=['legacy','tracking_v2','tracking_v3'])
    parser.add_argument('--episodes',type=int,default=5)
    parser.add_argument('--seed',type=int,default=1000)
    parser.add_argument('--render',action='store_true',help='show the MuJoCo simulation at approximately real time')
    parser.add_argument('--sensor-noise',action=argparse.BooleanOptionalAction,default=None,help='evaluate with stationary IMU noise estimated from a real hold')
    parser.add_argument('--sensor-timing',action=argparse.BooleanOptionalAction,default=None,help='simulate measured sequential servo acquisition')
    parser.add_argument('--servo-envelope',action=argparse.BooleanOptionalAction,default=None,help='use an approximate linear servo torque-speed envelope')
    parser.add_argument('--output',type=Path,help='optional new JSON report')
    args=parser.parse_args()
    if not args.checkpoint.is_file():parser.error('checkpoint not found')
    if args.episodes<1:parser.error('episodes must be positive')
    model=PPO.load(args.checkpoint,device='cpu')
    inputs,changed=checkpoint_inputs(args.checkpoint)
    prior=checkpoint_config(args.checkpoint)
    sensor_noise=args.sensor_noise if args.sensor_noise is not None else bool(prior.get('sensor_noise',False))
    sensor_timing=args.sensor_timing if args.sensor_timing is not None else bool(prior.get('sensor_timing',False))
    servo_envelope=args.servo_envelope if args.servo_envelope is not None else bool(prior.get('servo_envelope',False))
    walk_reward=args.walk_reward or prior.get('walk_reward','legacy')
    report=evaluate(model,args.task,args.episodes,args.seed,render=args.render,inputs=inputs,
                    sensor_noise=sensor_noise,sensor_timing=sensor_timing,servo_envelope=servo_envelope,
                    walk_reward=walk_reward,controller=prior.get('controller','direct'),
                    command_stage=prior.get('command_stage','forward'),imu_average=prior.get('imu_average',False),
                    timing_profile=prior.get('timing_profile','legacy'),workspace_guard=prior.get('workspace_guard',False),
                    max_step_ticks=prior.get('max_step_ticks'),action_delay_ms=prior.get('action_delay_ms',0.),
                    action_delay_jitter_ms=prior.get('action_delay_jitter_ms',0.))
    report['checkpoint']=str(args.checkpoint.resolve())
    report['input_snapshot_used']=inputs is not None
    report['changed_runtime_code']=changed
    content=json.dumps(report,indent=2)+'\n'
    if args.output:
        with args.output.open('x') as out:out.write(content)
    print(content,end='')


if __name__=='__main__':main()
