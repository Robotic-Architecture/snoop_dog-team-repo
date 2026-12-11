"""Transfer an existing trusted omni actor to the corrected reference, without learning."""
import argparse
import json
from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from simulation.snoop_env import SnoopEnv
from simulation.trot_residual import TrotOmniCorrected
from training.run_inputs import checkpoint_config, snapshot_inputs
from training.train_ppo import create_model, initialize_straight_actor


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--command-stage',choices=['forward','gentle','lateral','basic','omni'],default='gentle')
    a=p.parse_args()
    cfg=checkpoint_config(a.checkpoint)
    if cfg.get('controller') not in ('trot-omni','trot-omni-v2'):
        p.error('expected a trusted trot-omni checkpoint')
    source=PPO.load(a.checkpoint,device='cpu')
    cfg.update(controller='trot-omni-v2',command_stage=a.command_stage,
               initialize_from=str(a.checkpoint.resolve()),resume_checkpoint=None,
               preparation='actor transfer only; no training',device='cpu')
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    inputs=snapshot_inputs(a.output,a.checkpoint)
    env=DummyVecEnv([lambda:TrotOmniCorrected(SnoopEnv(task='trot',
        sensor_noise=cfg.get('sensor_noise',False),sensor_timing=cfg.get('sensor_timing',False),
        timing_profile=cfg.get('timing_profile','legacy'),
        workspace_guard=cfg.get('workspace_guard',False),
        max_step_ticks=cfg.get('max_step_ticks'),
        servo_envelope=cfg.get('servo_envelope',False),**inputs),stage=a.command_stage)])
    try:
        model=create_model(env,cfg,device='cpu')
        initialize_straight_actor(model,source)
        model.save(str(a.output/'prepared'))
    finally:env.close()
    print('Checkpoint prepared without training:',a.output/'prepared.zip')


if __name__=='__main__':main()
