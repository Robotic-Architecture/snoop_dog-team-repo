"""Measure stock foot-space turn reference in provisional simulation only."""
import argparse
import json
from pathlib import Path

import numpy as np

from simulation.build_model import NOMINAL
from simulation.geometry import RADIANS_PER_TICK
from simulation.snoop_env import SnoopEnv
from simulation.stock_gait import footspace_targets
from simulation.telemetry import SIGNS


def episode(vx, yaw, seed, steps, frequency):
    env = SnoopEnv(task='trot', imu_average=True, servo_envelope=True, action_delay_ms=38.)
    env.reset(seed=seed)
    env.command[:] = [vx, 0., yaw]
    rotation = env.data.body('base').xmat.reshape(3, 3)
    previous = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
    heading = 0.
    terminated = False
    try:
        for index in range(steps):
            targets = np.asarray(footspace_targets((index*.05*frequency) % 1., vx, 0., yaw, env.calibration.zero))
            action = np.asarray(SIGNS)*(targets-NOMINAL)*RADIANS_PER_TICK/env.action_scale
            _, _, terminated, truncated, _ = env.step(np.clip(action, -1., 1.))
            rotation = env.data.body('base').xmat.reshape(3, 3)
            current = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
            heading += float(np.arctan2(np.sin(current-previous), np.cos(current-previous)))
            previous = current
            if terminated or truncated:
                break
        return {'command': [vx, 0., yaw], 'seed': seed, 'steps': index+1,
                'terminated': bool(terminated), 'net_heading_rad': heading,
                'mean_yaw_rate_rad_s': heading/((index+1)*.05),
                'final_height_m': float(env.data.qpos[2])}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=4000)
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--frequency', type=float, default=1.5)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1 or args.frequency <= 0:
        parser.error('steps and frequency must be positive')
    report = {'frequency_hz': args.frequency,
              'note': 'Nominal provisional simulation only; no physical validation.',
              'episodes': [episode(vx, yaw, args.seed, args.steps, args.frequency)
                           for vx in (.1, 0.) for yaw in (.1, -.1)]}
    with args.output.open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
