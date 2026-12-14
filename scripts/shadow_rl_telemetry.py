"""Evaluate a saved telemetry trace with the trot actor, without serial I/O.

Each JSON line must be a T=702 reply from one uninterrupted ESP32 session.
Targets are hypothetical: this program cannot operate the robot.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml

from simulation.build_model import NOMINAL
from simulation.observations import Calibration, Observations
from simulation.policy_runtime import policy_targets
from simulation.telemetry import IDS, SIGNS


def shadow(rows, session, calibration, command):
    builder = Observations(calibration, NOMINAL, reference_ticks=NOMINAL)
    previous_action = np.zeros(12)
    last_stamp = None
    yaw = phase = 0.
    # This is a hypothetical controller: it never changes the measured robot.
    for row in rows:
        if (row.get('T') != -702 or row.get('id') != IDS or row.get('sign') != SIGNS
                or tuple(row.get('zero', ())) != calibration.zero or not row.get('imu_ack')):
            raise ValueError('invalid telemetry, servo mapping, IMU or calibration')
        state = dict(row, session=1)
        obs = builder.update(state, previous_action, command)
        stamp = (int(row['t_us']) + int(row['imu_us'])) & 0xffffffff
        dt = None if last_stamp is None else ((stamp-last_stamp) & 0xffffffff)*1e-6
        last_stamp = stamp
        if obs is None or dt is None:
            yield {'seq': row['seq'], 'ready': False}
            continue
        if not .001 <= dt <= .15:
            raise ValueError('telemetry timing outside observation estimator limits')
        yaw += -float(np.dot(obs[:3], obs[3:6]))*dt
        phase = (phase+dt/.4)%1.
        policy_obs = np.r_[obs, np.sin(2*np.pi*phase), np.cos(2*np.pi*phase),
                           np.sin(yaw), np.cos(yaw)].astype(np.float32)
        action = session.run(None, {'observation': policy_obs[None, :]})[0][0]
        target, previous_action = policy_targets(policy_obs, action, list(calibration.zero))
        yield {'seq': row['seq'], 'ready': True, 'dt_ms': dt*1000,
               'action': action.tolist(), 'hypothetical_target': list(target)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--actor', type=Path, required=True)
    parser.add_argument('--servo', type=Path, default=Path('calibration/servos.yaml'))
    parser.add_argument('--imu', type=Path, default=Path('calibration/imu.yaml'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    servo, imu = (yaml.safe_load(p.read_text()) for p in (args.servo, args.imu))
    calibration = Calibration(tuple(servo['zero_ticks']), imu['sensor_to_body'], imu['gyro_bias_sensor_rad_s'])
    rows = (json.loads(line) for line in args.input.read_text().splitlines() if line.strip())
    session = ort.InferenceSession(str(args.actor), providers=['CPUExecutionProvider'])
    with args.output.open('x') as out:
        for result in shadow(rows, session, calibration, (.1, 0., 0.)):
            out.write(json.dumps(result, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
