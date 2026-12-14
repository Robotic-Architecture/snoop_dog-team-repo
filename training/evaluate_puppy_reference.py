"""Run the unmodified Puppy policy and pipeline in provisional MuJoCo only.

This explicitly tests a *hypothesized* conversion from the reference WAVEGO
coordinates to Snoop's actuator model. It is not a hardware controller.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import types

import numpy as np
import torch

from simulation.build_model import NOMINAL, WIGGLE
from simulation.geometry import BACK, FORE, RADIANS_PER_TICK
from simulation.kinematics import planar_inverse
from simulation.snoop_env import SnoopEnv
from simulation.telemetry import SIGNS
from simulation.walk_reward import diagonal_support
from training.run_inputs import digest


def load_reference(repo, model_path):
    # The reference pipeline imports an unavailable physical-RPi state class.
    # Supply an inert placeholder; no reference hardware interface is loaded.
    repo = repo.resolve()
    sys.path[:0] = [str(repo), str(repo/'real_deployment')]
    rpi = types.ModuleType('RPi'); rpi.__path__ = []
    state_module = types.ModuleType('RPi.state'); state_module.State = type('State', (), {})
    sys.modules['RPi'] = rpi; sys.modules['RPi.state'] = state_module
    helpers = types.ModuleType('torch_utils')
    def unused(*_args, **_kwargs):
        raise RuntimeError('unavailable reference helper was unexpectedly called')
    helpers.get_euler_xyz = unused
    sys.modules['torch_utils'] = helpers
    from real_deployment.pipeline import RealPipeline
    from real_deployment.wavego_flat_config import WavegoFlatCfg, WavegoFlatCfgPPO
    from rl_utils.modules import ActorCritic

    cfg, train = WavegoFlatCfg(), WavegoFlatCfgPPO()
    policy = ActorCritic(cfg.customize.obs_shape_dict, cfg.env.num_observations, 12,
                         actor_hidden_dims=train.policy.actor_hidden_dims,
                         critic_hidden_dims=train.policy.critic_hidden_dims,
                         activation=train.policy.activation)
    weights = torch.load(model_path, map_location='cpu', weights_only=True)
    policy.load_state_dict(weights['model_state_dict'], strict=True)
    policy.eval()
    return policy, RealPipeline(cfg, train)


def state_from_observation(observation):
    gyro = observation[:3]
    gravity = observation[3:6]
    roll = math.atan2(-float(gravity[1]), -float(gravity[2]))
    pitch = math.asin(float(np.clip(gravity[0], -1, 1)))
    state = types.SimpleNamespace()
    # Inverse of the reference pipeline's documented sensor-to-body mapping.
    state.angular_v = np.degrees([gyro[1], -gyro[0], gyro[2]])
    state.rp_acc = np.degrees([pitch, -roll])
    return state


def targets_from_reference(command, env, *, mirror_rear=False):
    # Reference returns RR, FR, FL, RL; this model uses FL, RL, FR, RR.
    command = np.asarray(command, dtype=float).reshape(4, 3)
    desired = np.zeros(12)
    zero = np.asarray(env.calibration.zero)
    for leg, reference_index in enumerate((2, 3, 1, 0)):
        wiggle_deg, x_mm, down_mm = command[reference_index]
        if mirror_rear and leg in (1, 3):
            x_mm = -x_mm
        fore, back = planar_inverse(x_mm/1000., down_mm/1000.)
        for index, angle in ((FORE[leg], fore), (BACK[leg], back), (WIGGLE[leg], math.radians(wiggle_deg))):
            desired[index] = (angle - SIGNS[index]*(NOMINAL[index]-zero[index])*RADIANS_PER_TICK)/env.action_scale[index]
    clipped = int(np.count_nonzero(np.abs(desired) > 1.))
    return np.clip(desired, -1., 1.), clipped


def episode(policy, pipeline, seed, steps, delay, mirror_rear):
    env = SnoopEnv(task='trot', horizon=steps+1, imu_average=True, servo_envelope=True,
                   sensor_noise=True, sensor_timing=True, action_delay_ms=delay)
    observation, _ = env.reset(seed=seed)
    env.command[:] = [.1, 0., 0.]
    clipped, completed, failure = 0, 0, None
    diagonal_counts = {'pair_1': 0, 'pair_2': 0, 'other': 0}
    transitions = 0
    previous_pair = 0
    try:
        for _ in range(steps):
            input_obs = pipeline.state_to_obs(state_from_observation(observation), top_commands=[.1, 0., 0.])
            with torch.inference_mode():
                action = policy.act_inference(input_obs)
            command = pipeline.action_to_command(action, fix_j0=True)
            motor_action, count = targets_from_reference(command, env, mirror_rear=mirror_rear)
            clipped += count
            observation, _, terminated, truncated, info = env.step(motor_action)
            pair = diagonal_support(info.get('foot_contacts', [False]*4))
            diagonal_counts['pair_1' if pair == 1 else 'pair_2' if pair == 2 else 'other'] += 1
            if pair and previous_pair and pair != previous_pair:
                transitions += 1
            if pair:
                previous_pair = pair
            completed += 1
            if terminated or truncated:
                failure = 'simulation terminated'
                break
    except (ValueError, FloatingPointError) as exc:
        failure = f'{type(exc).__name__}: {exc}'
    rotation = env.data.body('base').xmat.reshape(3, 3)
    result = {'seed': seed, 'steps': completed, 'clipped_motor_targets': clipped,
              'diagonal_contacts': diagonal_counts, 'diagonal_transitions': transitions,
              'position_m': env.data.qpos[:3].tolist(),
              'heading_deg': math.degrees(math.atan2(rotation[1, 0], rotation[0, 0])),
              'failure': failure}
    env.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1000, 2000, 3000])
    parser.add_argument('--action-delay-ms', type=float, default=40.)
    parser.add_argument('--mirror-rear', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('steps must be positive')
    results = []
    for seed in args.seeds:
        policy, pipeline = load_reference(args.repo, args.model)
        results.append(episode(policy, pipeline, seed, args.steps, args.action_delay_ms, args.mirror_rear))
    report = {'model_sha256': digest(args.model), 'reference': str(args.repo.resolve()),
              'mirror_rear': args.mirror_rear, 'action_delay_ms': args.action_delay_ms,
              'note': 'Hypothesized conversion in provisional MuJoCo; no robot use and no hardware validation.',
              'results': results}
    content = json.dumps(report, indent=2, allow_nan=False)+'\n'
    if args.output:
        with args.output.open('x') as out:
            out.write(content)
    print(content, end='')


if __name__ == '__main__':
    main()
