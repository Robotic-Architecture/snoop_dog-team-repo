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
from simulation.puppy_hybrid_reference import PuppyHybridReference
from simulation.puppy_spin_training import PuppySpinTraining, FrictionCurriculum
from simulation.spin_adjustment import SpinAdjustment
from simulation.bounded_puppy_teacher import BoundedPuppyTeacher
from simulation.directional_reward import DirectionalReward
from simulation.snoop_env import SnoopEnv
from training.run_inputs import digest, snapshot_inputs, checkpoint_inputs, checkpoint_config


def rescale_actor(model, old_scale, new_scale):
    if not 0 < old_scale <= new_scale:
        raise ValueError('new residual scale must be at least the old scale')
    with torch.no_grad():
        model.policy.action_net.weight.mul_(old_scale/new_scale)
        model.policy.action_net.bias.mul_(old_scale/new_scale)
    model.policy.optimizer.state.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=100000)
    parser.add_argument('--n-envs', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--residual-scale', type=float, default=.2)
    parser.add_argument('--rescale-resume', action='store_true',
                        help='rescale the actor output when increasing correction range')
    parser.add_argument('--command-mode', choices=['forward', 'mixed'], default='mixed')
    parser.add_argument('--action-delay-ms', type=float, default=38.)
    parser.add_argument('--action-delay-jitter-ms', type=float, default=10.)
    args = parser.parse_args()
    if args.steps < 1 or not 1 <= args.n_envs <= 4 or not 0 < args.residual_scale <= 1:
        parser.error('invalid training parameters')
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    previous = checkpoint_config(args.resume)
    previous_inputs, changed = checkpoint_inputs(args.resume)
    if not previous_inputs or previous.get('teacher_sha256') != digest(args.model):
        parser.error('resume checkpoint does not match the Puppy model or lacks its inputs')
    old_scale = previous.get('residual_scale')
    if not isinstance(old_scale, (int, float)) or not 0 < old_scale <= 1 or changed:
        parser.error('resume checkpoint scale or simulation code is invalid')
    if old_scale != args.residual_scale and (not args.rescale_resume or args.residual_scale < old_scale):
        parser.error('increasing correction range requires --rescale-resume')
    inputs = snapshot_inputs(args.output, checkpoint=args.resume)
    commit = subprocess.run(['git', '-C', str(args.repo), 'rev-parse', 'HEAD'],
                            capture_output=True, text=True, check=True).stdout.strip()
    if commit != previous.get('teacher_commit'):
        parser.error('resume checkpoint was trained with a different Puppy repository commit')
    config = {'algorithm': 'PPO', 'controller': 'puppy-gated-spin-simulation-only',
              'teacher_repo': str(args.repo.resolve()), 'teacher_commit': commit,
              'teacher_model': str(args.model.resolve()), 'teacher_sha256': digest(args.model),
              'residual_scale': args.residual_scale, 'command_mode': args.command_mode,
              'action_delay_ms': args.action_delay_ms, 'action_delay_jitter_ms': args.action_delay_jitter_ms,
              'randomize': True, 'randomization_probability': .5, 'steps': args.steps,
              'n_envs': args.n_envs, 'seed': args.seed, 'device': 'cpu',
              'resume_checkpoint': str(args.resume.resolve()), 'resume_sha256': digest(args.resume),
              'resume_scale': old_scale,
              'reward': 'directional_filtered_v1', 'friction_curriculum': [0.35, 1.2],
              'spin_correction_scale': .3,
              'note': 'Frozen reference plus learned residual; simulation only.'}
    (args.output/'config.json').write_text(json.dumps(config, indent=2)+'\n')
    runtime_files = ('simulation/puppy_residual.py', 'simulation/puppy_hybrid_reference.py',
                     'simulation/puppy_turn_reference.py', 'simulation/puppy_spin_training.py',
                     'simulation/spin_adjustment.py', 'simulation/bounded_puppy_teacher.py',
                     'rl_transfer/run_puppy.py', 'training/train_spin_adjustment.py',
                     'simulation/directional_reward.py',
                     'training/evaluate_puppy_reference.py', 'simulation/policy_runtime.py')
    (args.output/'runtime_snapshot.json').write_text(json.dumps(
        {'note': 'Recorded before training.', 'sha256': {name: digest(name) for name in runtime_files}},
        indent=2)+'\n')

    baseline = PPO.load(args.resume, device='cpu')
    if baseline.observation_space.shape != (57,) or baseline.action_space.shape != (12,):
        parser.error('unexpected baseline policy shape')

    def make_env():
        base = SnoopEnv(task='trot', walk_reward='tracking_v3', randomize=True,
                        randomization_probability=.5, sensor_noise=True, sensor_timing=True,
                        servo_envelope=True, imu_average=True, action_delay_ms=args.action_delay_ms,
                        action_delay_jitter_ms=args.action_delay_jitter_ms, **inputs)
        reference = PuppySpinTraining(base, BoundedPuppyTeacher(args.repo, args.model),
                                     residual_scale=args.residual_scale, command_mode=args.command_mode)
        return Monitor(FrictionCurriculum(DirectionalReward(SpinAdjustment(reference, baseline))))

    env = DummyVecEnv([make_env for _ in range(args.n_envs)])
    env.seed(args.seed)
    try:
        model = PPO('MlpPolicy', env, learning_rate=3e-5, n_steps=128, batch_size=128,
                    n_epochs=5, gamma=.99, gae_lambda=.95, clip_range=.1, target_kl=.02,
                    policy_kwargs={'net_arch': {'pi': [128, 128], 'vf': [128, 128]}, 'log_std_init': -2.3},
                    seed=args.seed, device='cpu', verbose=1, tensorboard_log=str(args.output/'tensorboard'))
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
