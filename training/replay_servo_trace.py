"""Replay recorded real joint targets in MuJoCo; no robot or learning.

Initial body pose, contacts, and unmeasured passive joints are approximate;
this comparison is diagnostic and does not identify a unique servo model.
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from simulation.build_model import NOMINAL
from simulation.geometry import BACK, FORE, RADIANS_PER_TICK
from simulation.kinematics import passive_angles
from simulation.snoop_env import SnoopEnv
from simulation.telemetry import SIGNS


def episode(rows, delay_ms):
    env = SnoopEnv(task='trot', horizon=len(rows)+1, servo_envelope=True,
                   sensor_timing=True, imu_average=True, action_delay_ms=delay_ms)
    env.reset(seed=1)
    signs = np.asarray(SIGNS)
    nominal = np.asarray(NOMINAL)
    zero = np.asarray(env.calibration.zero)
    current = np.asarray(rows[0]['state']['p'])
    absolute = signs*(current-zero)*RADIANS_PER_TICK
    base_angles = signs*(nominal-zero)*RADIANS_PER_TICK
    env.data.qpos[env.qaddr] = signs*(current-nominal)*RADIANS_PER_TICK
    for leg, (fore, back) in enumerate(zip(FORE, BACK)):
        rod, shank = passive_angles(absolute[fore], absolute[back])
        rod_ref, shank_ref = passive_angles(base_angles[fore], base_angles[back])
        env.data.joint(f'passive_{leg}_rod').qpos[0] = (rod-absolute[fore])-(rod_ref-base_angles[fore])
        env.data.joint(f'passive_{leg}_shank').qpos[0] = (shank+absolute[back])-(shank_ref+base_angles[back])
    mujoco.mj_forward(env.model, env.data)
    closure_error = []
    for leg in range(4):
        closure_error.append(float(np.linalg.norm(env.data.site(f'rod_knee_{leg}').xpos-
                                                  env.data.site(f'shank_knee_{leg}').xpos)))
    env.previous_action[:] = signs*(current-nominal)*RADIANS_PER_TICK/env.action_scale
    env.data.ctrl[:] = env.previous_action*env.action_scale
    errors = []
    terminated = False
    try:
        for index in range(len(rows)-1):
            target = np.asarray(rows[index]['target'])
            action = signs*(target-nominal)*RADIANS_PER_TICK/env.action_scale
            _, _, done, truncated, _ = env.step(action)
            sim = env._sample(t_us=200000+round(env.data.time*1e6))['p']
            errors.append(np.asarray(sim)-np.asarray(rows[index+1]['state']['p']))
            if done or truncated:
                terminated = True
                break
        values = np.asarray(errors, dtype=float)
        return {'delay_ms': delay_ms, 'steps': len(errors), 'terminated': terminated,
                'initial_max_loop_closure_m': max(closure_error),
                'mean_abs_error_ticks': float(np.abs(values).mean()) if len(values) else None,
                'per_servo_mean_abs_error_ticks': np.abs(values).mean(axis=0).tolist() if len(values) else None}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--delay-ms', type=float, nargs='+', default=[0., 20., 40.])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.trace.read_text().splitlines() if line.strip()]
    if len(rows) < 3:
        parser.error('trace needs at least three samples')
    report = {'trace': str(args.trace), 'note': __doc__.strip(),
              'results': [episode(rows, delay) for delay in args.delay_ms]}
    content = json.dumps(report, indent=2, allow_nan=False)+'\n'
    if args.output:
        with args.output.open('x') as out:
            out.write(content)
    print(content, end='')


if __name__ == '__main__':
    main()
