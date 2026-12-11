"""Prepare a v3 simulation checkpoint by copying a trusted actor; no PPO learning."""
import argparse
import json
import math
from pathlib import Path
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from simulation.snoop_env import SnoopEnv
from simulation.trot_residual import TrotOmniFootspace
from training.run_inputs import checkpoint_config, snapshot_inputs
from training.train_ppo import create_model, initialize_straight_actor


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True,help='trusted 49-observation omni checkpoint')
    p.add_argument('--output',type=Path,required=True,help='new directory; never overwrites')
    p.add_argument('--action-std',type=float,default=.15)
    p.add_argument('--actor-initialization',choices=['transfer','reference'],default='transfer',
                   help='copy actor or initially output zero residual (hidden features still copied)')
    a=p.parse_args()
    if a.action_std<=0:p.error('action-std must be positive')
    cfg=checkpoint_config(a.checkpoint)
    if cfg.get('controller') not in ('trot-omni','trot-omni-v2','trot-omni-v3'):
        p.error('expected a trusted 49-observation omni checkpoint')
    source=PPO.load(a.checkpoint,device='cpu')
    cfg.update(task='trot',controller='trot-omni-v3',command_stage='lateral-continuous',
               walk_reward='tracking_v3',learning_rate=.00003,clip_range=.1,target_kl=.02,
               imu_average=True,
               action_std_override=a.action_std,initialize_from=str(a.checkpoint.resolve()),
               actor_initialization=a.actor_initialization,
               resume_checkpoint=None,preparation='actor initialization only; no training',device='cpu')
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    inputs=snapshot_inputs(a.output,a.checkpoint)
    env=DummyVecEnv([lambda:TrotOmniFootspace(SnoopEnv(task='trot',walk_reward='tracking_v3',
        sensor_noise=cfg.get('sensor_noise',False),sensor_timing=cfg.get('sensor_timing',False),
        timing_profile=cfg.get('timing_profile','legacy'),
        workspace_guard=cfg.get('workspace_guard',False),
        max_step_ticks=cfg.get('max_step_ticks'),
        servo_envelope=cfg.get('servo_envelope',False),imu_average=cfg['imu_average'],**inputs),stage='lateral-continuous')])
    try:
        model=create_model(env,cfg,device='cpu')
        initialize_straight_actor(model,source)
        with torch.no_grad():
            if a.actor_initialization=='reference':
                model.policy.action_net.weight.zero_()
                model.policy.action_net.bias.zero_()
            model.policy.log_std.fill_(math.log(a.action_std))
        model.save(str(a.output/'prepared'))
    finally:env.close()
    print('Checkpoint préparé sans entraînement :',a.output/'prepared.zip')


if __name__=='__main__':main()
