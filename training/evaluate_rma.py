"""Evaluate a trusted RMA teacher/encoder pair in simulation; no learning."""
import argparse
import json
from pathlib import Path

import torch
from stable_baselines3 import PPO

from policies.rma import HistoryBuffer
from simulation.snoop_env import TASKS
from training.evaluate_ppo import evaluate
from training.rma_components import HistoryEncoder, StudentActor
from training.run_inputs import checkpoint_config, checkpoint_inputs, digest


class RmaPolicy:
    """Use exactly the observation + preceding action history of adaptation."""
    def __init__(self,teacher,encoder):
        self.actor=StudentActor(teacher.policy,encoder).eval()
        self.history=HistoryBuffer(10)

    def reset_history(self):
        self.history.reset()

    def predict(self,observation,deterministic=True):
        self.history.append(observation,observation[30:42])
        with torch.inference_mode():
            obs=torch.as_tensor(observation,dtype=torch.float32).unsqueeze(0)
            action=self.actor(obs,self.history.data.unsqueeze(0))[0].numpy()
        return action,None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--teacher',type=Path,required=True,help='trusted local teacher checkpoint')
    p.add_argument('--encoder',type=Path,required=True,help='trusted local adaptation encoder')
    p.add_argument('--task',choices=TASKS)
    p.add_argument('--walk-reward',choices=['legacy','tracking_v2'])
    p.add_argument('--episodes',type=int,default=5)
    p.add_argument('--seed',type=int,default=1000)
    p.add_argument('--render',action='store_true')
    p.add_argument('--sensor-noise',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--sensor-timing',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--servo-envelope',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    if not a.teacher.is_file() or not a.encoder.is_file():p.error('teacher or encoder file not found')
    if a.episodes<1:p.error('episodes must be positive')
    config=checkpoint_config(a.encoder)
    expected=config.get('teacher_sha256')
    if expected and digest(a.teacher)!=expected:p.error('teacher does not match the adaptation run')
    task=a.task or config.get('task')
    if task not in TASKS:p.error('provide --task when the adaptation configuration is unavailable')
    noise=a.sensor_noise if a.sensor_noise is not None else bool(config.get('sensor_noise',False))
    timing=a.sensor_timing if a.sensor_timing is not None else bool(config.get('sensor_timing',False))
    envelope=a.servo_envelope if a.servo_envelope is not None else bool(config.get('servo_envelope',False))
    walk_reward=a.walk_reward or config.get('walk_reward','legacy')
    inputs,changed=checkpoint_inputs(a.encoder)
    teacher=PPO.load(a.teacher,device='cpu')
    encoder=HistoryEncoder()
    encoder.load_state_dict(torch.load(a.encoder,map_location='cpu',weights_only=True))
    report=evaluate(RmaPolicy(teacher,encoder),task,a.episodes,a.seed,render=a.render,
                    inputs=inputs,sensor_noise=noise,sensor_timing=timing,servo_envelope=envelope,
                    walk_reward=walk_reward)
    report.update(teacher=str(a.teacher.resolve()),encoder=str(a.encoder.resolve()),
                  teacher_pair_verified=bool(expected),input_snapshot_used=inputs is not None,
                  changed_runtime_code=changed)
    content=json.dumps(report,indent=2)+'\n'
    if a.output:
        with a.output.open('x') as out:out.write(content)
    print(content,end='')


if __name__=='__main__':main()
