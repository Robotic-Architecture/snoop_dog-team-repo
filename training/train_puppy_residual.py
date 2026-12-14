"""Train a CPU PPO residual on top of the frozen Puppy reference in MuJoCo."""
import argparse
import json
from pathlib import Path
import subprocess

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from simulation.puppy_residual import PuppyResidual, PuppyTeacher
from simulation.snoop_env import SnoopEnv
from training.run_inputs import digest, snapshot_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=100000)
    parser.add_argument('--n-envs', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--residual-scale', type=float, default=.2)
    parser.add_argument('--command-mode', choices=['forward', 'mixed'], default='mixed')
    parser.add_argument('--action-delay-ms', type=float, default=38.)
    parser.add_argument('--action-delay-jitter-ms', type=float, default=4.)
    args = parser.parse_args()
    if args.steps < 1 or not 1 <= args.n_envs <= 4 or not 0 < args.residual_scale <= 1:
        parser.error('invalid training parameters')
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    inputs = snapshot_inputs(args.output)
    commit = subprocess.run(['git', '-C', str(args.repo), 'rev-parse', 'HEAD'],
                            capture_output=True, text=True, check=True).stdout.strip()
    config = {'algorithm': 'PPO', 'controller': 'puppy-residual',
              'teacher_repo': str(args.repo.resolve()), 'teacher_commit': commit,
              'teacher_model': str(args.model.resolve()), 'teacher_sha256': digest(args.model),
              'residual_scale': args.residual_scale, 'command_mode': args.command_mode,
              'action_delay_ms': args.action_delay_ms, 'action_delay_jitter_ms': args.action_delay_jitter_ms,
              'randomize': True, 'randomization_probability': .5, 'steps': args.steps,
              'n_envs': args.n_envs, 'seed': args.seed, 'device': 'cpu',
              'note': 'Frozen reference plus learned residual; simulation only.'}
    (args.output/'config.json').write_text(json.dumps(config, indent=2)+'\n')
    runtime_files = ('simulation/puppy_residual.py', 'training/train_puppy_residual.py',
                     'training/evaluate_puppy_reference.py', 'simulation/policy_runtime.py')
    (args.output/'runtime_snapshot.json').write_text(json.dumps(
        {'note': 'Recorded before training.', 'sha256': {name: digest(name) for name in runtime_files}},
        indent=2)+'\n')

    def make_env():
        base = SnoopEnv(task='trot', walk_reward='tracking_v3', randomize=True,
                        randomization_probability=.5, sensor_noise=True, sensor_timing=True,
                        servo_envelope=True, imu_average=True, action_delay_ms=args.action_delay_ms,
                        action_delay_jitter_ms=args.action_delay_jitter_ms, **inputs)
        return Monitor(PuppyResidual(base, PuppyTeacher(args.repo, args.model),
                                     residual_scale=args.residual_scale, command_mode=args.command_mode))

    env = DummyVecEnv([make_env for _ in range(args.n_envs)])
    env.seed(args.seed)
    try:
        policy_kwargs = {'net_arch': {'pi': [128, 128], 'vf': [128, 128]}, 'log_std_init': -2.3}
        model = PPO('MlpPolicy', env, learning_rate=3e-5, n_steps=128, batch_size=128,
                    n_epochs=5, gamma=.99, gae_lambda=.95, clip_range=.1, target_kl=.02,
                    policy_kwargs=policy_kwargs, seed=args.seed, device='cpu', verbose=1,
                    tensorboard_log=str(args.output/'tensorboard'))
        # A deterministic initial student has no effect on the frozen teacher.
        with torch.no_grad():
            model.policy.action_net.weight.zero_()
            model.policy.action_net.bias.zero_()
        checkpoint = CheckpointCallback(save_freq=max(1, 50000//args.n_envs),
                                        save_path=str(args.output/'checkpoints'), name_prefix='ppo')
        model.learn(total_timesteps=args.steps, callback=checkpoint)
        model.save(str(args.output/'final'))
    finally:
        env.close()


if __name__ == '__main__':
    main()
