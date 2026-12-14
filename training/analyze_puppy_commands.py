"""Compare Puppy commands on a recorded sensor trace, without robot I/O."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from simulation.build_model import NOMINAL
from simulation.geometry import RADIANS_PER_TICK
from simulation.observations import Calibration, Observations
from simulation.policy_runtime import ACTION_SCALE
from simulation.snoop_env import SnoopEnv
from simulation.telemetry import SIGNS
from training.evaluate_puppy_reference import load_reference, state_from_observation, targets_from_reference


COMMANDS = {
    'forward': (.1, 0., 0.),
    'turn_left': (.1, 0., .15),
    'turn_right': (.1, 0., -.15),
    'lateral_left': (0., .04, 0.),
    'lateral_right': (0., -.04, 0.),
}


def analyze(rows, policy, pipeline, calibration):
    env = SnoopEnv(task='trot')
    builder = Observations(calibration, NOMINAL, reference_ticks=NOMINAL)
    pipelines = {name: copy.deepcopy(pipeline) for name in COMMANDS}
    previous = np.asarray(SIGNS)*(np.asarray(rows[0]['state']['p'])-NOMINAL)*RADIANS_PER_TICK/ACTION_SCALE
    output = {name: [] for name in COMMANDS}
    try:
        for row in rows:
            obs = builder.update(row['state'], previous, (.1, 0., 0.))
            previous = np.asarray(SIGNS)*(np.asarray(row['target'])-NOMINAL)*RADIANS_PER_TICK/ACTION_SCALE
            if obs is None:
                continue
            for name, command in COMMANDS.items():
                p = pipelines[name]
                inputs = p.state_to_obs(state_from_observation(obs), top_commands=list(command))
                with torch.inference_mode():
                    action = policy.act_inference(inputs)
                feet = p.action_to_command(action, fix_j0=True)
                normalized, _ = targets_from_reference(feet, env)
                ticks = np.asarray(NOMINAL)+np.asarray(SIGNS)*np.rint(normalized*ACTION_SCALE/RADIANS_PER_TICK)
                output[name].append(ticks)
        if not output['forward']:
            raise ValueError('no usable observations')
        base = np.asarray(output['forward'])
        differences = {}
        for name in COMMANDS:
            target = np.asarray(output[name])
            difference = np.abs(target-base)
            differences[name] = {'mean_abs_difference_ticks': float(difference.mean()),
                                 'max_abs_difference_ticks': float(difference.max()),
                                 'per_servo_mean_abs_difference_ticks': difference.mean(axis=0).tolist()}
        return {'observations': len(base), 'differences_from_forward': differences,
                'note': 'Same recorded sensor trace, separate policy histories; hypothetical targets, no hardware command.'}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.trace.read_text().splitlines() if line.strip()]
    if not rows:
        parser.error('empty trace')
    servo = yaml.safe_load(Path('calibration/servos.yaml').read_text())
    imu = yaml.safe_load(Path('calibration/imu.yaml').read_text())
    calibration = Calibration(tuple(servo['zero_ticks']), imu['sensor_to_body'], imu['gyro_bias_sensor_rad_s'])
    policy, pipeline = load_reference(args.repo, args.model)
    report = analyze(rows, policy, pipeline, calibration)
    with args.output.open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
