"""Evaluate command transitions for the gated Puppy controller in simulation."""
import argparse
import json
from pathlib import Path

import numpy as np

from simulation.bounded_puppy_teacher import BoundedPuppyTeacher
from simulation.puppy_turn_reference import PuppyTurnReference
from simulation.puppy_stop_reference import PuppyStopReference, StopAwarePolicy
from simulation.snoop_env import SnoopEnv
from training.evaluate_gated_spin import CommandMixture
from training.evaluate_puppy_mixture import load_verified
from training.run_inputs import checkpoint_config, digest


COMMANDS = ((.1, 0., 0.), (0., .04, 0.), (0., -.04, 0.),
            (0., 0., .2), (0., 0., -.2), (0., 0., 0.))


def episode(repo, teacher_model, policy, inputs, seed, friction, delay, steps_per_command, stop_aware=False):
    total = len(COMMANDS)*steps_per_command
    base = SnoopEnv(task='trot', horizon=total+1, walk_reward='tracking_v3',
                    randomize=False, sensor_noise=True, sensor_timing=True,
                    servo_envelope=True, imu_average=True, action_delay_ms=delay,
                    action_delay_jitter_ms=0., **inputs)
    teacher = BoundedPuppyTeacher(repo, teacher_model)
    wrapper = PuppyStopReference if stop_aware else PuppyTurnReference
    env = wrapper(base, teacher, fixed_command=COMMANDS[0], residual_scale=.6)
    observation, _ = env.reset(seed=seed)
    base.model.geom_friction[:, 0] *= friction
    previous_target = None
    max_target_step = 0.
    min_height = float(base.data.qpos[2])
    events = []
    failure = None
    try:
        for index in range(total):
            segment = index//steps_per_command
            if index % steps_per_command == 0:
                env.fixed_command = np.asarray(COMMANDS[segment], dtype=float)
                env.target_command[:] = env.fixed_command
                events.append({'step': index, 'requested_command': list(COMMANDS[segment]),
                               'body_velocity_samples': [], 'yaw_rate_samples': []})
            action = np.asarray(policy.predict(observation, deterministic=True)[0])
            target = np.clip(env.reference+.6*np.clip(action, -1., 1.), -1., 1.)
            if previous_target is not None:
                max_target_step = max(max_target_step, float(np.max(np.abs(target-previous_target))))
            previous_target = target.copy()
            observation, _, terminated, truncated, info = env.step(action)
            rotation = base.data.body('base').xmat.reshape(3, 3)
            heading = rotation[:2, 0].copy()
            heading /= max(float(np.linalg.norm(heading)), 1e-12)
            velocity = base.data.qvel[:2]
            events[-1]['body_velocity_samples'].append([float(velocity@heading),
                                                        float(velocity@np.array([-heading[1], heading[0]]))])
            events[-1]['yaw_rate_samples'].append(float(rotation[2, :]@base.data.sensor('gyro').data))
            min_height = min(min_height, float(base.data.qpos[2]))
            if terminated or truncated:
                failure = info.get('teacher_out_of_workspace') or ('terminated' if terminated else 'truncated')
                break
        for event in events:
            velocity = np.asarray(event.pop('body_velocity_samples'))
            yaw = np.asarray(event.pop('yaw_rate_samples'))
            window = min(20, len(yaw))
            event['final_second_mean_body_velocity_m_s'] = np.mean(velocity[-window:], axis=0).tolist()
            event['final_second_mean_yaw_rate_rad_s'] = float(np.mean(yaw[-window:]))
        return {'seed': seed, 'steps': index+1, 'expected_steps': total, 'failure': failure,
                'events': events, 'min_height_m': min_height,
                'max_normalized_target_change_per_step': max_target_step,
                'reference_projections': teacher.projections}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--teacher', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--correction', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[4000, 5000])
    parser.add_argument('--friction-scale', type=float, default=1.)
    parser.add_argument('--delay-ms', type=float, default=48.)
    parser.add_argument('--steps-per-command', type=int, default=60)
    parser.add_argument('--stop-aware', action='store_true', help='experimental smooth rest transition')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.steps_per_command < 1 or not np.isfinite(args.friction_scale) or args.friction_scale <= 0.:
        parser.error('invalid episode length or friction')
    base, inputs = load_verified(args.base, args.teacher, args.repo)
    correction, _ = load_verified(args.correction, args.teacher, args.repo)
    config = checkpoint_config(args.correction)
    if config.get('controller') != 'puppy-gated-spin-simulation-only' or config.get('resume_sha256') != digest(args.base):
        parser.error('correction does not match the baseline')
    run_dir = args.correction.parent.parent if args.correction.parent.name == 'checkpoints' else args.correction.parent
    snapshot = json.loads((run_dir/'runtime_snapshot.json').read_text())['sha256']
    for name in ('simulation/puppy_turn_reference.py', 'simulation/spin_adjustment.py',
                 'simulation/bounded_puppy_teacher.py', 'rl_transfer/run_puppy.py'):
        if snapshot.get(name) != digest(name):
            parser.error(f'training runtime differs: {name}')
    policy = CommandMixture(base, correction)
    if args.stop_aware:
        policy = StopAwarePolicy(policy)
    report = {'base_sha256': digest(args.base), 'correction_sha256': digest(args.correction),
              'friction_scale': args.friction_scale, 'delay_ms': args.delay_ms,
              'stop_aware': args.stop_aware,
              'note': 'Provisional simulation; target changes do not alone establish smooth physical motion.',
              'episodes': [episode(args.repo, args.teacher, policy, inputs, seed, args.friction_scale,
                                   args.delay_ms, args.steps_per_command, args.stop_aware) for seed in args.seeds]}
    with args.output.open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
