"""Short experimental Puppy policy trial on SnoopDog; explicit --execute only.

The reference hardware driver is absent; the FL/RL/FR/RR conversion is an
unvalidated hypothesis. The same trial can be evaluated without hardware by
training.evaluate_puppy_reference.
"""
import argparse
import copy
import json
import secrets
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO

from rl_transfer.joint_link import JointLink
from rl_transfer.run_trot import APP, PYTHON, ssh
from rl_transfer.ssh_serial import SshSerial
from simulation.build_model import NOMINAL
from simulation.geometry import RADIANS_PER_TICK, FORE, BACK, planar_forward
from simulation.kinematics import planar_inverse
from simulation.observations import Calibration, Observations
from simulation.policy_runtime import ACTION_SCALE
from simulation.snoop_env import SnoopEnv
from simulation.puppy_hybrid_reference import PuppyHybridReference
from simulation.puppy_turn_reference import PuppyTurnReference
from simulation.telemetry import SIGNS
from training.evaluate_puppy_reference import load_reference, state_from_observation, targets_from_reference
from training.run_inputs import checkpoint_inputs, digest


def project_near_reference_boundary(command, positions, zero, max_adjustment_mm=.5):
    """Move a barely unreachable reference foot towards its measured pose.

    Larger workspace failures remain errors. No target is sent by this helper.
    """
    feet = np.asarray(command, dtype=float).reshape(4, 3).copy()
    angles = (np.asarray(positions)-np.asarray(zero))*np.asarray(SIGNS)*RADIANS_PER_TICK
    projected = []
    for leg, reference_index in enumerate((2, 3, 1, 0)):
        requested = feet[reference_index, 1:3].copy()
        try:
            planar_inverse(*(requested/1000.))
            continue
        except ValueError as original:
            pose = planar_forward(angles[FORE[leg]], angles[BACK[leg]])
            direction = np.array([pose.x, pose.y])*1000.-requested
            distance = np.linalg.norm(direction)
            if distance < 1e-12:
                raise original
            for adjustment in np.linspace(.05, max_adjustment_mm, 10):
                trial = requested+direction/distance*adjustment
                try:
                    planar_inverse(*(trial/1000.))
                except ValueError:
                    continue
                feet[reference_index, 1:3] = trial
                projected.append({'leg': leg, 'adjustment_mm': float(adjustment)})
                break
            else:
                raise original
    return feet.reshape(-1), projected


def run(link, policy, pipeline, env, calibration, log, *, steps, command=(.1, 0., 0.),
        residual_model=None, residual_scale=.2, hybrid=False, turn_reference=False):
    started = False
    error = None
    try:
        anchor = np.asarray(link.start(secrets.randbelow(0xffffffff)+1), dtype=int)
        started = True
        last = anchor.copy()
        previous = np.asarray(SIGNS)*(last-np.asarray(NOMINAL))*RADIANS_PER_TICK/ACTION_SCALE
        if np.max(np.abs(previous)) > 1:
            raise ValueError('initial pose outside simulation motor range')
        builder = Observations(calibration, NOMINAL, reference_ticks=NOMINAL)
        class SuppliedReference:
            value = None
            def reference(self, _obs, _command, _env):
                return self.value, 0
        supplied = SuppliedReference()
        if turn_reference and not hybrid:
            raise ValueError('turn reference requires a hybrid controller')
        reference_class = PuppyTurnReference if turn_reference else PuppyHybridReference
        hybrid_reference = reference_class(env, supplied) if hybrid else None
        stamp = None
        active = 0
        for index in range(steps+100):
            begin = time.monotonic()
            state = link.sample()
            sampled = time.monotonic()
            observation = builder.update(state, previous, command)
            now = (int(state['t_us'])+int(state['imu_us'])) & 0xffffffff
            dt = None if stamp is None else ((now-stamp) & 0xffffffff)*1e-6
            stamp = now
            if dt is not None and not .025 <= dt <= .075:
                raise ValueError('control timing outside expected range')
            ready = observation is not None and dt is not None
            action = None
            correction = None
            clipped = 0
            projected = []
            if ready:
                if observation[5] > -0.8:
                    raise ValueError('robot is not upright')
                inputs = pipeline.state_to_obs(state_from_observation(observation), top_commands=list(command))
                with torch.inference_mode():
                    action = policy.act_inference(inputs)
                foot_command = pipeline.action_to_command(action, fix_j0=True)
                try:
                    desired, clipped = targets_from_reference(foot_command, env)
                except ValueError as exc:
                    try:
                        adjusted, projected = project_near_reference_boundary(foot_command, state['p'], calibration.zero)
                        desired, clipped = targets_from_reference(adjusted, env)
                    except (ValueError, FloatingPointError):
                        log({'sample': index, 'ready': ready, 'state': state,
                             'error': str(exc), 'foot_command': np.asarray(foot_command).tolist(),
                             'action': action.flatten().tolist(), 'command': list(command)})
                        raise
                except FloatingPointError as exc:
                    # Preserve the input that caused the failure before the
                    # finally block ends the joint session.
                    log({'sample': index, 'ready': ready, 'state': state,
                         'error': str(exc), 'foot_command': np.asarray(foot_command).tolist(),
                         'action': action.flatten().tolist(), 'command': list(command)})
                    raise
                if hybrid_reference is not None:
                    supplied.value = desired
                    env.command[:] = command
                    env.steps = active
                    combined, _ = hybrid_reference._append_reference(observation)
                    desired = combined[-12:]
                if residual_model is not None:
                    student_obs = np.concatenate((observation, desired)).astype(np.float32)
                    correction = np.asarray(residual_model.predict(student_obs, deterministic=True)[0], dtype=float)
                    if correction.shape != (12,) or not np.isfinite(correction).all():
                        raise ValueError('invalid residual policy output')
                    desired = np.clip(desired+residual_scale*np.clip(correction, -1., 1.), -1., 1.)
                raw = np.asarray(NOMINAL)+np.asarray(SIGNS)*np.rint(desired*ACTION_SCALE/RADIANS_PER_TICK).astype(int)
                target = np.clip(raw, last-102, last+102).astype(int)
            else:
                target = last
            link.send_target(target.tolist())
            last = target.copy()
            previous = np.asarray(SIGNS)*(last-np.asarray(NOMINAL))*RADIANS_PER_TICK/ACTION_SCALE
            elapsed = time.monotonic()-begin
            log({'sample': index, 'ready': ready, 'state': state, 'target': target.tolist(),
                 'action': None if action is None else action.flatten().tolist(),
                 'residual': None if correction is None else correction.tolist(),
                 'reference_projection': projected,
                 'clipped_motor_targets': clipped, 'cycle_s': elapsed,
                 'sample_s': sampled-begin})
            # A small scheduling overrun produces a correspondingly longer
            # measured dt on the next sample; reject substantial stalls.
            if elapsed > .06:
                raise TimeoutError('20 Hz cycle exceeded 60 ms')
            if ready:
                active += 1
                if active >= steps:
                    return
            time.sleep(max(0., .05-elapsed))
        raise TimeoutError('orientation estimator did not initialize')
    except BaseException as exc:
        error = exc
        raise
    finally:
        if started:
            try:
                link.stop()
            except Exception as stop_error:
                if error is None:
                    raise
                if hasattr(error, 'add_note'):
                    error.add_note(f'stop request failed: {stop_error}')


def main():
    import re
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--host', default='10.42.0.225')
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--vx', type=float, default=.1)
    parser.add_argument('--vy', type=float, default=0.)
    parser.add_argument('--yaw', type=float, default=0.)
    parser.add_argument('--residual', type=Path, help='optional trusted Puppy residual checkpoint')
    parser.add_argument('--turn-reference', action='store_true', help='experimental spin reference with hybrid checkpoint')
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9._-]+', args.host) or not 1 <= args.steps <= 100:
        parser.error('invalid host or step count')
    if not np.isfinite([args.vx, args.vy, args.yaw]).all() or abs(args.vx) > .2 or abs(args.vy) > .1 or abs(args.yaw) > .3:
        parser.error('invalid command velocities')
    policy, pipeline = load_reference(args.repo, args.model)
    servo = yaml.safe_load(Path('calibration/servos.yaml').read_text())
    imu = yaml.safe_load(Path('calibration/imu.yaml').read_text())
    calibration = Calibration(tuple(servo['zero_ticks']), imu['sensor_to_body'], imu['gyro_bias_sensor_rad_s'])
    env = SnoopEnv(task='trot')
    residual_model, residual_scale, hybrid = None, .2, False
    if args.residual:
        run_dir = args.residual.parent.parent if args.residual.parent.name == 'checkpoints' else args.residual.parent
        config = json.loads((run_dir/'config.json').read_text())
        inputs, _ = checkpoint_inputs(args.residual)
        controller = config.get('controller')
        if (controller not in ('puppy-residual', 'puppy-hybrid-simulation-only', 'puppy-spin-reference') or config.get('teacher_sha256') != digest(args.model)
                or not inputs):
            raise ValueError('residual checkpoint and Puppy teacher do not match')
        hybrid = controller in ('puppy-hybrid-simulation-only', 'puppy-spin-reference')
        if controller == 'puppy-spin-reference':
            args.turn_reference = True
        commit = subprocess.run(['git', '-C', str(args.repo), 'rev-parse', 'HEAD'],
                                check=True, capture_output=True, text=True).stdout.strip()
        if commit != config.get('teacher_commit'):
            raise ValueError('reference repository commit differs from training')
        snapshot = run_dir/'runtime_snapshot.json'
        if not snapshot.is_file():
            raise ValueError('residual runtime snapshot missing')
        recorded = json.loads(snapshot.read_text())['sha256']
        runtime_files = ['simulation/puppy_residual.py', 'training/evaluate_puppy_reference.py']
        if hybrid:
            runtime_files.append('simulation/puppy_hybrid_reference.py')
        if controller == 'puppy-spin-reference':
            runtime_files.append('simulation/puppy_turn_reference.py')
        for name in runtime_files:
            if recorded.get(name) != digest(name):
                raise ValueError(f'residual runtime changed: {name}')
        saved_servo = yaml.safe_load(inputs['servo_path'].read_text())
        saved_imu = yaml.safe_load(inputs['imu_path'].read_text())
        if saved_servo != servo or saved_imu != imu:
            raise ValueError('residual training calibration differs from current calibration')
        residual_scale = float(config['residual_scale'])
        residual_model = PPO.load(args.residual, device='cpu')
        if residual_model.observation_space.shape != (57,) or residual_model.action_space.shape != (12,):
            raise ValueError('unexpected residual policy shape')
    if args.turn_reference and not hybrid:
        parser.error('--turn-reference requires a hybrid checkpoint')
    # Initialize PyTorch kernels and the reference conversion before opening a
    # real-time session. Use a copy so no synthetic values enter its history.
    warm_pipeline = copy.deepcopy(pipeline)
    warm_observation = np.zeros(49, dtype=np.float32)
    warm_observation[5] = -1.
    for _ in range(3):
        warm_inputs = warm_pipeline.state_to_obs(state_from_observation(warm_observation),
                                                 top_commands=[args.vx, args.vy, args.yaw])
        with torch.inference_mode():
            warm_action = policy.act_inference(warm_inputs)
        targets_from_reference(warm_pipeline.action_to_command(warm_action, fix_j0=True), env)
    if residual_model is not None:
        for _ in range(3):
            residual_model.predict(np.zeros(57, dtype=np.float32), deterministic=True)
    print(json.dumps({'model_sha256': digest(args.model), 'reference': str(args.repo.resolve()),
                      'steps': args.steps, 'execute': args.execute, 'command': [args.vx, args.vy, args.yaw],
                      'residual_checkpoint': str(args.residual) if args.residual else None,
                      'turn_reference': args.turn_reference,
                      'mapping': 'experimental FL/RL/FR/RR; unmirrored'}), flush=True)
    if not args.execute:
        env.close()
        return
    if args.log.exists():
        parser.error('log file already exists')
    status = ssh(args.host, f"if pgrep -f -x '{PYTHON} {APP}' >/dev/null; then echo running; else echo stopped; fi")
    was_running = status.stdout.strip() == 'running'
    if was_running:
        ssh(args.host, f"pkill -TERM -f -x '{PYTHON} {APP}'")
    port = None
    try:
        port = SshSerial(args.host)
        link = JointLink(port, calibration.zero)
        with args.log.open('x') as out:
            def log(row):
                out.write(json.dumps(row, allow_nan=False)+'\n'); out.flush()
            run(link, policy, pipeline, env, calibration, log, steps=args.steps,
                command=(args.vx, args.vy, args.yaw), residual_model=residual_model,
                residual_scale=residual_scale, hybrid=hybrid, turn_reference=args.turn_reference)
    finally:
        env.close()
        if port is not None:
            port.close()
        if was_running:
            ssh(args.host, f'XDG_RUNTIME_DIR=/run/user/1000 nohup {PYTHON} {APP} >> /home/ws/ugv.log 2>&1 < /dev/null > /dev/null 2>&1 &')


if __name__ == '__main__':
    main()
