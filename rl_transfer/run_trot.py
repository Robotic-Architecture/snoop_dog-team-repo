"""Experimental trot entry point; no hardware is touched without --execute.

Run only after the prepared firmware and physical stop have been qualified.
"""
import argparse
import json
from pathlib import Path
import secrets
import subprocess

import numpy as np
import onnxruntime as ort
import yaml
from stable_baselines3 import PPO

from rl_transfer.controller import run
from rl_transfer.joint_link import JointLink
from rl_transfer.ssh_serial import SshSerial
from simulation.observations import Calibration
from simulation.telemetry import IDS, SIGNS
from training.run_inputs import checkpoint_config, checkpoint_inputs, digest


APP = '/home/ws/wavego_pro/ugv_rpi/app.py'
PYTHON = '/home/ws/wavego_pro/ugv_rpi/ugv-env/bin/python'


def prepare(checkpoint, actor_path):
    cfg = checkpoint_config(checkpoint)
    paths, changed = checkpoint_inputs(checkpoint)
    if not paths or cfg.get('controller') != 'trot-omni-v3' or not cfg.get('imu_average'):
        raise ValueError('checkpoint does not have the required v3 inputs and averaged IMU')
    servo, imu = (yaml.safe_load(paths[key].read_text()) for key in ('servo_path', 'imu_path'))
    live_servo = yaml.safe_load(Path('calibration/servos.yaml').read_text())
    live_imu = yaml.safe_load(Path('calibration/imu.yaml').read_text())
    if (servo != live_servo or imu != live_imu or servo['joint_ids'] != IDS or
            servo['directions'] != SIGNS):
        raise ValueError('current and checkpoint calibrations differ')
    calibration = Calibration(tuple(servo['zero_ticks']), imu['sensor_to_body'], imu['gyro_bias_sensor_rad_s'])
    session = ort.InferenceSession(str(actor_path), providers=['CPUExecutionProvider'])
    model = PPO.load(checkpoint, device='cpu')
    if model.observation_space.shape != (49,) or model.action_space.shape != (12,):
        raise ValueError('unexpected actor shape')
    samples = np.random.default_rng(42).normal(size=(32, 49)).astype(np.float32)
    expected, _ = model.predict(samples, deterministic=True)
    actual = session.run(None, {'observation': samples})[0]
    if actual.shape != (32, 12) or not np.isfinite(actual).all() or np.max(np.abs(actual-expected)) > 1e-5:
        raise ValueError('exported actor differs from selected checkpoint')
    return session, calibration, changed


def ssh(host, remote):
    return subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=3',
                           f'ws@{host}', remote], check=True, text=True, capture_output=True)


def main():
    import re
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--actor', type=Path, required=True)
    parser.add_argument('--host', default='10.42.0.225')
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9._-]+', args.host):
        parser.error('invalid Pi host')
    if not 1 <= args.steps <= 200:
        parser.error('steps must be between 1 and 200')
    actor, calibration, changed = prepare(args.checkpoint, args.actor)
    print(json.dumps({'checkpoint_sha256': digest(args.checkpoint), 'actor_sha256': digest(args.actor),
                      'changed_runtime_code': changed, 'execute': args.execute}), flush=True)
    if not args.execute:
        return
    if args.log.exists():
        parser.error('log file already exists')
    # The stock app owns ttyAMA0. Stop it, then restore it after the relay
    # closes, but only if it was already running before this execution.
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
                out.write(json.dumps(row, allow_nan=False)+'\n')
                out.flush()
            run(link, lambda obs: actor.run(None, {'observation': obs[None, :]})[0][0],
                calibration, secrets.randbelow(0xffffffff)+1, steps=args.steps, log=log)
    finally:
        if port is not None:
            port.close()
        if was_running:
            ssh(args.host, f'XDG_RUNTIME_DIR=/run/user/1000 nohup {PYTHON} {APP} >> /home/ws/ugv.log 2>&1 < /dev/null > /dev/null 2>&1 &')


if __name__ == '__main__':
    main()
