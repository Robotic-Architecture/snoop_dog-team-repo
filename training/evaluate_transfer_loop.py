"""Exercise the experimental transfer controller against MuJoCo, without hardware.

This is diagnostic simulation, not training or a real-world validation.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from rl_transfer.controller import run
from simulation.build_model import NOMINAL
from simulation.geometry import RADIANS_PER_TICK
from simulation.policy_runtime import ACTION_SCALE
from simulation.snoop_env import SnoopEnv
from simulation.telemetry import SIGNS
from simulation.walk_reward import diagonal_support
from training.run_inputs import digest


class SimulatedLink:
    def __init__(self, env):
        self.env = env
        self.seq = 0
        self.stopped = False
        self.terminated = False
        self.pairs = []

    def start(self, _token):
        return NOMINAL

    def sample(self):
        state = self.env._sample(t_us=200000+round(self.env.data.time*1e6))
        state['seq'] = self.seq
        self.seq += 1
        return state

    def send_target(self, target):
        action = np.asarray(SIGNS)*(np.asarray(target)-NOMINAL)*RADIANS_PER_TICK/ACTION_SCALE
        _, _, terminated, truncated, info = self.env.step(action)
        pair = diagonal_support(info.get('foot_contacts', [False]*4))
        self.pairs.append(pair)
        if terminated or truncated:
            self.terminated = True
            raise RuntimeError('simulated episode terminated')

    def stop(self):
        self.stopped = True


def episode(actor, seed, steps, randomize, action_delay_ms=0.):
    env = SnoopEnv(task='trot', horizon=steps+110, imu_average=True,
                   servo_envelope=True, sensor_noise=True, sensor_timing=True,
                   randomize=randomize, action_delay_ms=action_delay_ms)
    _, reset = env.reset(seed=seed)
    env.command[:] = [.1, 0., 0.]
    link = SimulatedLink(env)
    records = []
    error = None
    try:
        run(link, lambda obs: actor.run(None, {'observation': obs[None, :]})[0][0],
            env.calibration, 1, steps=steps, log=records.append,
            clock=lambda: 0., sleep=lambda _: None)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    rotation = env.data.body('base').xmat.reshape(3, 3)
    active = [row for row in records if row['ready']]
    active_pairs = [pair for pair, row in zip(link.pairs, records) if row['ready']]
    active_counts = {'pair_1': active_pairs.count(1), 'pair_2': active_pairs.count(2),
                     'other': active_pairs.count(0)}
    nonzero_pairs = [pair for pair in active_pairs if pair]
    active_transitions = sum(a != b for a, b in zip(nonzero_pairs, nonzero_pairs[1:]))
    if len(active) >= 2:
        targets = np.asarray([row['target'] for row in active[:-1]])
        measured_next = np.asarray([row['state']['p'] for row in active[1:]])
        tracking = np.abs(targets-measured_next)
        mean_tracking_error = float(np.mean(tracking))
        per_servo_tracking_error = np.mean(tracking, axis=0).tolist()
    else:
        mean_tracking_error, per_servo_tracking_error = None, None
    result = {'seed': seed, 'randomization': reset['randomization'],
              'active_steps': sum(row['ready'] for row in records),
              'simulated_stop_called': link.stopped, 'terminated': link.terminated,
              'diagonal_contacts': active_counts, 'diagonal_transitions': active_transitions,
              'position_m': env.data.qpos[:3].tolist(),
              'heading_deg': float(np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))),
              'mean_next_sample_target_error_ticks': mean_tracking_error,
              'per_servo_next_sample_error_ticks': per_servo_tracking_error,
              'error': error}
    env.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actor', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1000, 2000, 3000])
    parser.add_argument('--randomize', action='store_true')
    parser.add_argument('--action-delay-ms', type=float, default=0.)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('steps must be positive')
    actor = ort.InferenceSession(str(args.actor), providers=['CPUExecutionProvider'])
    report = {'actor': str(args.actor), 'actor_sha256': digest(args.actor),
              'note': 'MuJoCo only; no real hardware or training.', 'action_delay_ms': args.action_delay_ms,
              'episodes': [episode(actor, seed, args.steps, args.randomize, args.action_delay_ms) for seed in args.seeds]}
    result = json.dumps(report, indent=2, allow_nan=False)+'\n'
    if args.output:
        with args.output.open('x') as out:
            out.write(result)
    print(result, end='')


if __name__ == '__main__':
    main()
