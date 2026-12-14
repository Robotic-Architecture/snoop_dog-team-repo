"""Analyze simulated PPO targets against provisional planar linkage geometry.

No hardware commands and no claim about real collisions or safe joint limits.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import yaml
from stable_baselines3 import PPO

from simulation.geometry import BACK, FORE, RADIANS_PER_TICK, planar_forward
from simulation.telemetry import SIGNS
from simulation.build_model import NOMINAL
from simulation.snoop_env import SnoopEnv
from simulation.trot_residual import TrotOmniFootspace
from training.evaluate_omni import SCENARIOS
from training.run_inputs import checkpoint_config, checkpoint_inputs, digest


def inspect_path(start, end, zero):
    n = max(abs(int(a)-int(b)) for a,b in zip(start,end))
    minimum = float('inf')
    maximum = 0.
    violations = 0
    unreachable = 0
    for k in range(n+1):
        # Conservative exhaustive integer-step interpolation, not a model of
        # actual asynchronous servo trajectories.
        p = np.rint(start+(end-start)*(k/max(n,1))).astype(int)
        q = np.asarray(SIGNS)*(p-zero)*RADIANS_PER_TICK
        for f,b in zip(FORE,BACK):
            try:
                pose = planar_forward(float(q[f]),float(q[b]))
            except ValueError:
                unreachable += 1
                continue
            separation = pose.separation*1000
            minimum = min(minimum,separation)
            maximum = max(maximum,separation)
            if not 5. <= separation <= 75.:
                violations += 1
    return minimum, maximum, violations, unreachable


def run(checkpoint, seeds, scenarios, steps):
    cfg=checkpoint_config(checkpoint)
    if cfg.get('controller')!='trot-omni-v3':
        raise ValueError('expected trot-omni-v3 checkpoint')
    inputs,changed=checkpoint_inputs(checkpoint)
    if not inputs: raise ValueError('checkpoint input snapshot required')
    zero=np.asarray(yaml.safe_load(inputs['servo_path'].read_text())['zero_ticks'])
    model=PPO.load(checkpoint,device='cpu')
    rows=[]
    for seed in seeds:
        for name in scenarios:
            env=TrotOmniFootspace(SnoopEnv(task='trot',horizon=steps,
                sensor_noise=cfg.get('sensor_noise',False),sensor_timing=cfg.get('sensor_timing',False),
                timing_profile=cfg.get('timing_profile','legacy'),
                workspace_guard=cfg.get('workspace_guard',False),
                max_step_ticks=cfg.get('max_step_ticks'),
                action_delay_ms=cfg.get('action_delay_ms',0.),
                action_delay_jitter_ms=cfg.get('action_delay_jitter_ms',0.),
                servo_envelope=cfg.get('servo_envelope',False),imu_average=cfg.get('imu_average',False),
                walk_reward=cfg.get('walk_reward','tracking_v3'),**inputs),stage='omni')
            try:
                obs,_=env.reset(seed=seed)
                base=env.unwrapped
                previous=np.asarray(NOMINAL,dtype=int)
                row={'seed':seed,'scenario':name,'frames':0,'path_samples_with_violation':0,
                     'unreachable_path_samples':0,'max_target_step_ticks':0,
                     'min_separation_mm':float('inf'),'max_separation_mm':0.,'terminated':False}
                for _ in range(steps):
                    env.target_command=np.array(SCENARIOS[name]);env.next_command_step=steps+1
                    action,_=model.predict(obs,deterministic=True)
                    obs,_,terminated,truncated,_=env.step(action)
                    target=np.rint(np.asarray(NOMINAL)+np.asarray(SIGNS)*base.data.ctrl/RADIANS_PER_TICK).astype(int)
                    lo,hi,violations,unreachable=inspect_path(previous,target,zero)
                    row['min_separation_mm']=min(row['min_separation_mm'],lo)
                    row['max_separation_mm']=max(row['max_separation_mm'],hi)
                    row['path_samples_with_violation']+=violations
                    row['unreachable_path_samples']+=unreachable
                    row['max_target_step_ticks']=max(row['max_target_step_ticks'],int(np.max(np.abs(target-previous))))
                    row['frames']+=1
                    previous=target
                    if terminated or truncated:
                        row['terminated']=bool(terminated);break
                if not math.isfinite(row['min_separation_mm']): row['min_separation_mm']=None
                rows.append(row)
            finally:
                env.close()
    return {'checkpoint':str(checkpoint),'checkpoint_sha256':digest(checkpoint),
            'changed_runtime_code':changed,'results':rows,
            'limitations':'Simulated targets and planar geometry only; no 3-D collisions, physical branch, '
                          'asynchronous servo paths, tracking, loading, or measured hardware limits.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--steps',type=int,default=200)
    p.add_argument('--seeds',type=int,nargs='+',default=[4100,4200,4300])
    p.add_argument('--scenarios',nargs='+',choices=SCENARIOS,default=['forward','slow_left','slow_right'])
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    if a.steps<1: p.error('steps must be positive')
    result=run(a.checkpoint,a.seeds,a.scenarios,a.steps)
    with a.output.open('x') as out: json.dump(result,out,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
