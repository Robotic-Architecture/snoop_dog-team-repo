"""Evaluate a command-weighted blend of two frozen Puppy residual policies."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import yaml
from stable_baselines3 import PPO

from simulation.puppy_residual import PuppyTeacher
from simulation.bounded_puppy_teacher import BoundedPuppyTeacher
from simulation.spin_adjustment import spin_weight
from training.evaluate_puppy_residual import SCENARIOS, episode
from training.run_inputs import checkpoint_config, checkpoint_inputs, digest


class CommandMixture:
    def __init__(self, base, spin, *, left_only=False):
        self.base, self.spin, self.left_only = base, spin, left_only

    def predict(self, observation, deterministic=True):
        weight = spin_weight(observation[42:45])
        base = np.asarray(self.base.predict(observation, deterministic=deterministic)[0])
        spin = np.asarray(self.spin.predict(observation, deterministic=deterministic)[0])
        return np.clip(base+weight*.3*np.clip(spin, -1., 1.), -1., 1.), None


def load_verified(path, model, repo):
    config = checkpoint_config(path)
    inputs, changed = checkpoint_inputs(path)
    if not inputs or changed or config.get('teacher_sha256') != digest(model):
        raise ValueError(f'incompatible checkpoint inputs: {path}')
    commit = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'],
                            capture_output=True, text=True, check=True).stdout.strip()
    if commit != config.get('teacher_commit'):
        raise ValueError('reference repository differs from checkpoint')
    if config.get('residual_scale') != .6:
        raise ValueError('unexpected residual scale')
    for key, current in (('servo_path', 'calibration/servos.yaml'), ('imu_path', 'calibration/imu.yaml')):
        if yaml.safe_load(inputs[key].read_text()) != yaml.safe_load(Path(current).read_text()):
            raise ValueError('checkpoint calibration differs from workspace')
    if digest(inputs['model_path']) != digest('assets/robots/snoop/snoop.xml'):
        raise ValueError('checkpoint simulation model differs from workspace')
    run_dir = path.parent.parent if path.parent.name == 'checkpoints' else path.parent
    snapshot = json.loads((run_dir/'runtime_snapshot.json').read_text())['sha256']
    for name in ('simulation/puppy_residual.py', 'simulation/puppy_hybrid_reference.py',
                 'training/evaluate_puppy_reference.py'):
        if snapshot.get(name) != digest(name):
            raise ValueError(f'checkpoint runtime differs: {name}')
    if config.get('controller') == 'puppy-spin-reference':
        if snapshot.get('simulation/puppy_turn_reference.py') != digest('simulation/puppy_turn_reference.py'):
            raise ValueError('spin reference differs from checkpoint')
    policy = PPO.load(path, device='cpu')
    if policy.observation_space.shape != (57,) or policy.action_space.shape != (12,):
        raise ValueError('unexpected checkpoint policy shape')
    return policy, inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--teacher', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--spin', type=Path, required=True)
    parser.add_argument('--friction-scale', type=float, default=1.)
    parser.add_argument('--delay-ms', type=float, default=38.)
    parser.add_argument('--delay-jitter-ms', type=float, default=4.)
    parser.add_argument('--seeds', type=int, nargs='+', default=[4000, 5000])
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--bounded-reference', action='store_true', help='match the small hardware workspace correction')
    parser.add_argument('--left-only', action='store_true', help='apply specialist only to left-turn commands')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1 or not np.isfinite(args.friction_scale) or args.friction_scale <= 0.:
        parser.error('invalid episode length or friction scale')
    base, inputs = load_verified(args.base, args.teacher, args.repo)
    spin, _ = load_verified(args.spin, args.teacher, args.repo)
    config = checkpoint_config(args.spin)
    if config.get('controller') != 'puppy-gated-spin-simulation-only' or config.get('resume_sha256') != digest(args.base):
        parser.error('correction was not trained against this frozen baseline')
    run_dir = args.spin.parent.parent if args.spin.parent.name == 'checkpoints' else args.spin.parent
    snapshot = json.loads((run_dir/'runtime_snapshot.json').read_text())['sha256']
    for name in ('simulation/puppy_turn_reference.py', 'simulation/spin_adjustment.py',
                 'simulation/bounded_puppy_teacher.py', 'rl_transfer/run_puppy.py'):
        if snapshot.get(name) != digest(name):
            parser.error(f'training runtime differs: {name}')
    if not args.bounded_reference or args.left_only:
        parser.error('gated correction requires --bounded-reference and does not support --left-only')
    teacher = BoundedPuppyTeacher(args.repo, args.teacher)
    policy = CommandMixture(base, spin)
    scenarios = ('forward', 'turn_left', 'turn_right', 'left', 'right', 'rotate_left', 'rotate_right', 'stop')
    results = {name: [episode(teacher, policy, SCENARIOS[name], seed, args.steps, False, .6, inputs,
                              hybrid=True, turn_reference=True, friction_scale=args.friction_scale,
                              delay_ms=args.delay_ms, delay_jitter_ms=args.delay_jitter_ms)
                      for seed in args.seeds] for name in scenarios}
    report = {'teacher_sha256': digest(args.teacher), 'checkpoint': str(args.spin),
              'base_checkpoint': str(args.base), 'base_sha256': digest(args.base),
              'checkpoint_sha256': digest(args.spin), 'randomize': False, 'residual_scale': .6,
              'hybrid': True, 'turn_reference': True, 'friction_scale': args.friction_scale,
              'delay_ms': args.delay_ms, 'delay_jitter_ms': args.delay_jitter_ms,
              'bounded_reference': args.bounded_reference,
              'left_only': args.left_only,
              'note': 'Experimental gated correction in provisional simulation only.', 'scenarios': results}
    with args.output.open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
