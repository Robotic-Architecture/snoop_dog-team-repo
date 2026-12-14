"""Evaluate the existing stock foot-space reference in simulation only."""
import argparse
import json
from pathlib import Path

import numpy as np

from simulation.build_model import NOMINAL
from simulation.geometry import RADIANS_PER_TICK
from simulation.snoop_env import SnoopEnv
from simulation.stock_gait import footspace_targets
from simulation.telemetry import SIGNS


def episode(vy, seed, steps, frequency):
    env = SnoopEnv(task='trot', imu_average=True, servo_envelope=True, action_delay_ms=38.)
    env.reset(seed=seed)
    env.command[:] = [0., vy, 0.]
    initial = env.data.qpos[:2].copy()
    terminated = False
    try:
        for index in range(steps):
            phase = (index*.05*frequency) % 1.
            targets = np.asarray(footspace_targets(phase, 0., vy, 0., env.calibration.zero))
            action = np.asarray(SIGNS)*(targets-NOMINAL)*RADIANS_PER_TICK/env.action_scale
            _, _, terminated, truncated, _ = env.step(np.clip(action, -1., 1.))
            if terminated or truncated:
                break
        return {'command_y_m_s': vy, 'seed': seed, 'steps': index+1,
                'terminated': bool(terminated), 'displacement_world_m': (env.data.qpos[:2]-initial).tolist(),
                'final_height_m': float(env.data.qpos[2])}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=[4000, 5000])
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--frequency', type=float, default=1.5)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1 or args.frequency <= 0:
        parser.error('steps and frequency must be positive')
    report = {'frequency_hz': args.frequency,
              'note': 'Provisional nominal MuJoCo only; this is not an RL policy or hardware validation.',
              'episodes': [episode(vy, seed, args.steps, args.frequency)
                           for vy in (.04, -.04) for seed in args.seeds]}
    with args.output.open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
