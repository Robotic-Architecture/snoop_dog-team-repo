"""Summarize measured servo motion; no robot access or contact inference."""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from simulation.geometry import BACK, FORE, RADIANS_PER_TICK, planar_forward
from simulation.telemetry import SIGNS


def integrate_body_yaw(states, sensor_to_body, gyro_bias):
    """Integrate body-z gyro over measured timestamps; approximate when tilted."""
    stamps = [int(s['t_us']) + int(s['imu_us']) for s in states]
    dt = np.asarray([((b-a) & 0xffffffff)*1e-6 for a, b in zip(stamps, stamps[1:])])
    if np.any((dt <= 0.) | (dt > .1)):
        raise ValueError('invalid or missing IMU timestamp interval')
    gyro = (np.asarray([s['gyro'] for s in states])-np.asarray(gyro_bias)) @ np.asarray(sensor_to_body).T
    angle = float(np.sum((gyro[:-1, 2]+gyro[1:, 2])*.5*dt))
    return angle, float(np.sum(dt))


def analyze(rows, zero, sensor_to_body, gyro_bias):
    samples = [row for row in rows if row.get('ready') and 'cycle_s' in row]
    if len(samples) < 3:
        raise ValueError('at least three active samples required')
    positions = np.asarray([row['state']['p'] for row in samples], dtype=float)
    targets = np.asarray([row['target'] for row in samples], dtype=float)
    angles = (positions-np.asarray(zero))*np.asarray(SIGNS)*RADIANS_PER_TICK
    feet = []
    for row in angles:
        try:
            feet.append([planar_forward(row[f], row[b]).x for f, b in zip(FORE, BACK)])
        except ValueError:
            continue
    if len(feet) < 3:
        raise ValueError('not enough valid estimated linkage poses')
    feet = np.asarray(feet)
    correlations = np.corrcoef(feet.T)
    def correlation(a, b):
        value = float(correlations[a, b])
        return value if np.isfinite(value) else None
    times = np.asarray([row['cycle_s'] for row in samples])
    yaw, duration = integrate_body_yaw([row['state'] for row in samples], sensor_to_body, gyro_bias)
    return {'active_samples': len(samples), 'valid_linkage_samples': len(feet),
            'sample_interval_duration_s': duration,
            'approx_body_z_rotation_deg': float(np.degrees(yaw)),
            'cycle_median_ms': float(np.median(times)*1000),
            'cycle_max_ms': float(np.max(times)*1000),
            'mean_abs_target_position_error_ticks': float(np.mean(np.abs(targets-positions))),
            'estimated_leg_x_range_mm': (np.ptp(feet, axis=0)*1000).tolist(),
            'estimated_diagonal_x_correlation': {'front_left_rear_right': correlation(0, 3),
                                                 'rear_left_front_right': correlation(1, 2)},
            'note': 'Gyro body-z integral approximates heading change only near upright; linkage estimates are provisional and do not establish contact or displacement.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--servo-calibration', type=Path, default=Path('calibration/servos.yaml'))
    parser.add_argument('--imu-calibration', type=Path, default=Path('calibration/imu.yaml'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.trace.read_text().splitlines() if line.strip()]
    zero = yaml.safe_load(args.servo_calibration.read_text())['zero_ticks']
    imu = yaml.safe_load(args.imu_calibration.read_text())
    report = analyze(rows, zero, imu['sensor_to_body'], imu['gyro_bias_sensor_rad_s'])
    with args.output.open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
