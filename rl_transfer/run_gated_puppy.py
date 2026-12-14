"""Short physical trial of a gated residual and its frozen Puppy baseline."""
import argparse
import copy
import json
from pathlib import Path
import re

import numpy as np
import torch
import yaml

from rl_transfer.joint_link import JointLink
from rl_transfer.run_puppy import run
from rl_transfer.run_trot import APP, PYTHON, ssh
from rl_transfer.ssh_serial import SshSerial
from simulation.observations import Calibration
from simulation.snoop_env import SnoopEnv
from training.evaluate_gated_spin import CommandMixture, load_verified
from training.evaluate_puppy_reference import load_reference, state_from_observation, targets_from_reference
from training.run_inputs import checkpoint_config, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--correction', type=Path, required=True)
    parser.add_argument('--host', default='10.42.0.225')
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--vx', type=float, default=0.)
    parser.add_argument('--vy', type=float, default=0.)
    parser.add_argument('--yaw', type=float, default=.1)
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9._-]+', args.host) or not 1 <= args.steps <= 100:
        parser.error('invalid host or step count')
    if not np.isfinite([args.vx, args.vy, args.yaw]).all() or abs(args.vx) > .2 or abs(args.vy) > .1 or abs(args.yaw) > .3:
        parser.error('invalid command velocities')
    base, _ = load_verified(args.base, args.model, args.repo)
    correction, _ = load_verified(args.correction, args.model, args.repo)
    config = checkpoint_config(args.correction)
    if config.get('controller') != 'puppy-gated-spin-simulation-only' or config.get('resume_sha256') != digest(args.base):
        raise ValueError('correction does not match the baseline')
    run_dir = args.correction.parent.parent if args.correction.parent.name == 'checkpoints' else args.correction.parent
    snapshot = json.loads((run_dir/'runtime_snapshot.json').read_text())['sha256']
    for name in ('simulation/puppy_turn_reference.py', 'simulation/spin_adjustment.py',
                 'simulation/bounded_puppy_teacher.py', 'rl_transfer/run_puppy.py'):
        if snapshot.get(name) != digest(name):
            raise ValueError(f'correction runtime changed: {name}')
    policy, pipeline = load_reference(args.repo, args.model)
    servo = yaml.safe_load(Path('calibration/servos.yaml').read_text())
    imu = yaml.safe_load(Path('calibration/imu.yaml').read_text())
    calibration = Calibration(tuple(servo['zero_ticks']), imu['sensor_to_body'], imu['gyro_bias_sensor_rad_s'])
    env = SnoopEnv(task='trot')
    combined = CommandMixture(base, correction)
    warm_pipeline = copy.deepcopy(pipeline)
    warm_observation = np.zeros(49, dtype=np.float32)
    warm_observation[5] = -1.
    for _ in range(3):
        warm_inputs = warm_pipeline.state_to_obs(state_from_observation(warm_observation),
                                                  top_commands=[args.vx, args.vy, args.yaw])
        with torch.inference_mode():
            action = policy.act_inference(warm_inputs)
        targets_from_reference(warm_pipeline.action_to_command(action, fix_j0=True), env)
        combined.predict(np.zeros(57, dtype=np.float32), deterministic=True)
    print(json.dumps({'base_sha256': digest(args.base), 'correction_sha256': digest(args.correction),
                      'steps': args.steps, 'execute': args.execute, 'command': [args.vx, args.vy, args.yaw]}), flush=True)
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
            log({'event': 'trial_start', 'base_sha256': digest(args.base),
                 'correction_sha256': digest(args.correction), 'teacher_sha256': digest(args.model),
                 'runner_sha256': digest(Path(__file__)),
                 'command': [args.vx, args.vy, args.yaw], 'requested_steps': args.steps})
            run(link, policy, pipeline, env, calibration, log, steps=args.steps,
                command=(args.vx, args.vy, args.yaw), residual_model=combined,
                residual_scale=.6, hybrid=True, turn_reference=True)
            log({'event': 'trial_complete', 'stop_acknowledged': True})
    finally:
        env.close()
        if port is not None:
            port.close()
        if was_running:
            ssh(args.host, f'XDG_RUNTIME_DIR=/run/user/1000 nohup {PYTHON} {APP} >> /home/ws/ugv.log 2>&1 < /dev/null > /dev/null 2>&1 &')


if __name__ == '__main__':
    main()
