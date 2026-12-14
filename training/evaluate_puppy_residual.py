"""Compare a Puppy residual with its unchanged teacher in MuJoCo only."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import yaml
from stable_baselines3 import PPO

from simulation.puppy_residual import PuppyResidual, PuppyTeacher
from simulation.puppy_hybrid_reference import PuppyHybridReference
from simulation.puppy_turn_reference import PuppyTurnReference
from simulation.puppy_spin_fallback import PuppySpinFallback
from simulation.puppy_slow_turn_reference import PuppySlowTurnReference
from simulation.snoop_env import SnoopEnv
from simulation.walk_reward import diagonal_support
from training.run_inputs import checkpoint_inputs, digest


SCENARIOS = {
    'forward': (.1, 0., 0.),
    'turn_left': (.1, 0., .1),
    'turn_right': (.1, 0., -.1),
    'left': (0., .04, 0.),
    'right': (0., -.04, 0.),
    'backward': (-.05, 0., 0.),
    'diagonal_left': (.07, .03, 0.),
    'diagonal_right': (.07, -.03, 0.),
    'rotate_left': (0., 0., .1),
    'rotate_right': (0., 0., -.1),
    'stop': (0., 0., 0.),
}


def episode(teacher, model, command, seed, steps, randomize, residual_scale, inputs=None, hybrid=False, turn_reference=False, friction_scale=1., delay_ms=38., delay_jitter_ms=4., spin_fallback=False, slow_turn=False, reference_class=None):
    base = SnoopEnv(task='trot', horizon=steps+1, walk_reward='tracking_v3',
                    randomize=randomize, sensor_noise=True, sensor_timing=True,
                    servo_envelope=True, imu_average=True, action_delay_ms=delay_ms,
                    action_delay_jitter_ms=delay_jitter_ms, **(inputs or {}))
    wrapper = PuppySlowTurnReference if slow_turn else (PuppySpinFallback if spin_fallback else (PuppyTurnReference if turn_reference else (PuppyHybridReference if hybrid else PuppyResidual)))
    if reference_class is not None:
        wrapper = reference_class
    env = wrapper(base, teacher, residual_scale=residual_scale, fixed_command=command)
    obs, reset = env.reset(seed=seed)
    base.model.geom_friction[:, 0] *= friction_scale
    position = base.data.qpos[:2].copy()
    velocity_errors, yaw_errors, residuals, heights = [], [], [], []
    body_velocities = []
    initial_rotation = base.data.body('base').xmat.reshape(3, 3)
    previous_heading = float(np.arctan2(initial_rotation[1, 0], initial_rotation[0, 0]))
    accumulated_heading = 0.
    pairs = []
    terminated = False
    score = 0.
    try:
        for _ in range(steps):
            action = np.zeros(12, dtype=np.float32) if model is None else model.predict(obs, deterministic=True)[0]
            obs, reward, terminated, truncated, info = env.step(action)
            rotation = base.data.body('base').xmat.reshape(3, 3)
            heading = rotation[:2, 0]
            heading = heading/max(float(np.linalg.norm(heading)), 1e-12)
            heading_angle = float(np.arctan2(heading[1], heading[0]))
            accumulated_heading += float(np.arctan2(np.sin(heading_angle-previous_heading),
                                                     np.cos(heading_angle-previous_heading)))
            previous_heading = heading_angle
            world = base.data.qvel[:2]
            body = np.array([world@heading, world@np.array([-heading[1], heading[0]])])
            body_velocities.append(body)
            gravity = -rotation[2, :]
            yaw = -float(np.dot(gravity, base.data.sensor('gyro').data))
            velocity_errors.append(float(np.linalg.norm(body-np.asarray(command[:2]))))
            yaw_errors.append(abs(yaw-command[2]))
            residuals.append(float(np.sqrt(np.mean(np.asarray(action)**2))))
            heights.append(float(base.data.qpos[2]))
            pairs.append(diagonal_support(info.get('foot_contacts', [False]*4)))
            score += float(reward)
            if terminated or truncated:
                break
        nonzero = [pair for pair in pairs if pair]
        duration = len(heights)*base.frame_skip*base.model.opt.timestep
        termination_reason = None
        if terminated:
            if 'teacher_out_of_workspace' in info:
                termination_reason = 'teacher_out_of_workspace'
            elif info.get('observation_valid') is False:
                termination_reason = 'invalid_observation'
            elif 'fall_penalty' in info.get('reward_terms', {}):
                termination_reason = 'fall'
            else:
                termination_reason = 'other'
        return {'seed': seed, 'steps': len(heights), 'terminated': bool(terminated),
                'termination_reason': termination_reason,
                'reference_projections': getattr(teacher, 'projections', 0),
                'command': list(map(float, command)),
                'sampled_delay_ms': reset['action_delay_ms'],
                'duration_s': duration,
                'net_heading_change_rad': accumulated_heading,
                'mean_net_yaw_rate_rad_s': accumulated_heading/duration,
                'net_yaw_rate_error_rad_s': abs(accumulated_heading/duration-float(command[2])),
                'commanded_yaw_change_rad': float(command[2])*duration,
                'mean_body_velocity_m_s': np.mean(body_velocities, axis=0).tolist(),
                'net_lateral_velocity_error_m_s': abs(float(np.mean(body_velocities, axis=0)[1])-float(command[1])),
                'displacement_world_m': (base.data.qpos[:2]-position).tolist(),
                'mean_velocity_error_m_s': float(np.mean(velocity_errors)),
                'mean_yaw_rate_error_rad_s': float(np.mean(yaw_errors)),
                'mean_residual_rms': float(np.mean(residuals)), 'min_height_m': min(heights),
                'diagonal_contacts': sum(bool(pair) for pair in pairs),
                'diagonal_transitions': sum(a != b for a, b in zip(nonzero, nonzero[1:])),
                'return': score}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--teacher', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1000, 2000, 3000])
    parser.add_argument('--scenarios', nargs='+', choices=list(SCENARIOS), default=list(SCENARIOS))
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--randomize', action='store_true')
    parser.add_argument('--hybrid', action='store_true', help='simulation-only lateral reference')
    parser.add_argument('--turn-reference', action='store_true', help='experimental simulated spin reference; requires --hybrid')
    parser.add_argument('--spin-fallback', action='store_true', help='ignore unused unreachable Puppy target during pure spin')
    parser.add_argument('--slow-turn', action='store_true', help='experimental 1 Hz spin reference')
    parser.add_argument('--friction-scale', type=float, default=1., help='simulation contact friction multiplier')
    parser.add_argument('--delay-ms', type=float, default=38.)
    parser.add_argument('--delay-jitter-ms', type=float, default=4.)
    parser.add_argument('--residual-scale', type=float, default=.2)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.turn_reference and not args.hybrid:
        parser.error('--turn-reference requires --hybrid')
    if args.spin_fallback and not args.turn_reference:
        parser.error('--spin-fallback requires --turn-reference')
    if args.slow_turn and (not args.turn_reference or args.spin_fallback):
        parser.error('--slow-turn requires --turn-reference and excludes --spin-fallback')
    if args.steps < 1:
        parser.error('steps must be positive')
    if not np.isfinite(args.friction_scale) or args.friction_scale <= 0.:
        parser.error('friction scale must be finite and positive')
    teacher = PuppyTeacher(args.repo, args.teacher)
    model = PPO.load(args.checkpoint, device='cpu') if args.checkpoint else None
    inputs = None
    if model is not None and (model.observation_space.shape != (57,) or model.action_space.shape != (12,)):
        parser.error('unexpected residual checkpoint shape')
    if model is not None:
        run_dir = args.checkpoint.parent.parent if args.checkpoint.parent.name == 'checkpoints' else args.checkpoint.parent
        config = json.loads((run_dir/'config.json').read_text())
        inputs, _ = checkpoint_inputs(args.checkpoint)
        expected_controllers = {'puppy-hybrid-simulation-only'} if args.hybrid else {'puppy-residual'}
        if args.turn_reference:
            expected_controllers.add('puppy-spin-reference')
        if (config.get('controller') not in expected_controllers or config.get('teacher_sha256') != digest(args.teacher)
                or not inputs or not np.isclose(config.get('residual_scale', -1.), args.residual_scale)):
            parser.error('checkpoint, teacher, scale, or input snapshot mismatch')
        commit = subprocess.run(['git', '-C', str(args.repo), 'rev-parse', 'HEAD'],
                                check=True, capture_output=True, text=True).stdout.strip()
        if commit != config.get('teacher_commit'):
            parser.error('reference repository commit differs from training')
        runtime_snapshot = run_dir/'runtime_snapshot.json'
        if runtime_snapshot.exists():
            recorded = json.loads(runtime_snapshot.read_text())['sha256']
            runtime_files = ['simulation/puppy_residual.py', 'training/evaluate_puppy_reference.py']
            if args.hybrid:
                runtime_files.append('simulation/puppy_hybrid_reference.py')
            if config.get('controller') == 'puppy-spin-reference':
                runtime_files.append('simulation/puppy_turn_reference.py')
            for name in runtime_files:
                if recorded.get(name) != digest(name):
                    parser.error(f'training runtime has changed: {name}')
        # A comparison with the current teacher baseline is only meaningful
        # when both use the same calibration and robot model.
        for key, current in (('servo_path', 'calibration/servos.yaml'), ('imu_path', 'calibration/imu.yaml')):
            if yaml.safe_load(inputs[key].read_text()) != yaml.safe_load(Path(current).read_text()):
                parser.error('checkpoint calibration differs from current evaluation calibration')
        if digest(inputs['model_path']) != digest('assets/robots/snoop/snoop.xml'):
            parser.error('checkpoint model differs from current evaluation model')
    rows = {name: [episode(teacher, model, SCENARIOS[name], seed, args.steps, args.randomize, args.residual_scale, inputs, args.hybrid, args.turn_reference, args.friction_scale, args.delay_ms, args.delay_jitter_ms, args.spin_fallback, args.slow_turn)
                   for seed in args.seeds] for name in args.scenarios}
    report = {'teacher_sha256': digest(args.teacher), 'checkpoint': str(args.checkpoint) if args.checkpoint else None,
              'checkpoint_sha256': digest(args.checkpoint) if args.checkpoint else None,
              'randomize': args.randomize, 'residual_scale': args.residual_scale, 'hybrid': args.hybrid, 'turn_reference': args.turn_reference, 'friction_scale': args.friction_scale,
              'delay_ms': args.delay_ms, 'delay_jitter_ms': args.delay_jitter_ms,
              'spin_fallback': args.spin_fallback,
              'slow_turn': args.slow_turn,
              'note': 'Provisional MuJoCo only; no physical validation.', 'scenarios': rows}
    content = json.dumps(report, indent=2, allow_nan=False)+'\n'
    with args.output.open('x') as out:
        out.write(content)
    print(content, end='')


if __name__ == '__main__':
    main()
