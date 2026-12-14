"""Summarize paired MuJoCo evaluations of Puppy and its residual student."""
import argparse
import json
from pathlib import Path

import numpy as np


def compare(baseline, candidate):
    if (baseline.get('teacher_sha256') != candidate.get('teacher_sha256') or
            baseline.get('randomize') != candidate.get('randomize') or
            baseline.get('friction_scale', 1.) != candidate.get('friction_scale', 1.) or
            baseline.get('delay_ms', 38.) != candidate.get('delay_ms', 38.) or
            baseline.get('delay_jitter_ms', 4.) != candidate.get('delay_jitter_ms', 4.)):
        raise ValueError('incompatible evaluation reports')
    if set(baseline['scenarios']) != set(candidate['scenarios']):
        raise ValueError('evaluation reports contain different scenarios')
    output = {}
    for name in sorted(baseline['scenarios']):
        old = {row['seed']: row for row in baseline['scenarios'][name]}
        new = {row['seed']: row for row in candidate['scenarios'][name]}
        if set(old) != set(new):
            raise ValueError(f'nonmatching seeds: {name}')
        for seed in old:
            if 'command' in old[seed] and 'command' in new[seed] and old[seed]['command'] != new[seed]['command']:
                raise ValueError(f'nonmatching commands: {name}, seed {seed}')
        comparable = [s for s in sorted(old) if old[s]['steps'] == new[s]['steps']]
        length_mismatch = [s for s in sorted(old) if old[s]['steps'] != new[s]['steps']]
        differences = {}
        keys = ['mean_velocity_error_m_s', 'mean_yaw_rate_error_rad_s', 'return']
        for key in ('net_yaw_rate_error_rad_s', 'net_lateral_velocity_error_m_s'):
            if all(key in old[s] and key in new[s] for s in old):
                keys.append(key)
        for key in keys:
            paired = [new[s][key]-old[s][key] for s in comparable]
            differences[key] = {'mean_difference': float(np.mean(paired)) if paired else None,
                                'seeds': comparable, 'per_seed': paired}
        output[name] = {'seeds': sorted(old), 'teacher_terminated': sum(v['terminated'] for v in old.values()),
                        'student_terminated': sum(v['terminated'] for v in new.values()),
                        'different_episode_lengths': length_mismatch,
                        'student_minus_teacher': differences}
    return {'teacher_sha256': baseline['teacher_sha256'], 'checkpoint': candidate['checkpoint'],
            'randomize': baseline['randomize'],
            'baseline_residual_scale': baseline.get('residual_scale'),
            'candidate_residual_scale': candidate.get('residual_scale'), 'scenarios': output,
            'note': 'Paired simulation differences only; negative tracking errors are better; no hardware claim.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = compare(json.loads(args.baseline.read_text()), json.loads(args.candidate.read_text()))
    content = json.dumps(result, indent=2, allow_nan=False)+'\n'
    with args.output.open('x') as out:
        out.write(content)
    print(content, end='')


if __name__ == '__main__':
    main()
