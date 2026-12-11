"""Compare trusted locomotion checkpoints on paired seeds, without learning.

Simulated metrics are diagnostic only. This does not select or deploy a robot
policy and model randomization ranges are not physically calibrated.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from training.evaluate_omni import SCENARIOS, run

DEFAULT_SCENARIOS=('forward','slow_left','slow_right','gentle_turn_left','gentle_turn_right','stop','transitions')
METRICS=('steady_mean_velocity_error_m_s','steady_mean_filtered_velocity_error_m_s','steady_mean_abs_heading_error_deg',
         'mean_abs_yaw_rate_error_rad_s','mean_abs_mechanical_power_total_W',
         'mean_body_tilt_deg','mean_foot_contact_slip_m_s','mean_motor_target_rate_rad_s')


def benchmark(checkpoints,scenarios=DEFAULT_SCENARIOS,seeds=(1000,2000,3000),steps=200,randomize=False,timing_profile=None):
    if not checkpoints or not seeds or not scenarios:raise ValueError('checkpoints, seeds and scenarios are required')
    reports=[]
    for checkpoint in checkpoints:
        episodes=[];changed=set()
        for seed in seeds:
            report=run(checkpoint,scenarios,steps=steps,seed=seed,randomize=randomize,timing_profile=timing_profile)
            episodes.extend(report['scenarios']);changed.update(report['changed_runtime_code'])
        summary={}
        for scenario in scenarios:
            rows=[row for row in episodes if row['scenario']==scenario]
            metrics={}
            for key in METRICS:
                values=[r[key] for r in rows if r[key] is not None]
                metrics[key]={'mean':float(np.mean(values)),'worst':float(max(values))} if values else None
            summary[scenario]={'episodes':len(rows),
                               'falls':sum(bool(r['terminated']) and bool(r['observation_valid']) for r in rows),
                               'invalid_observations':sum(not bool(r['observation_valid']) for r in rows),
                               'early_terminations':sum(bool(r['terminated']) for r in rows),
                               'minimum_base_height_m':min(r['min_height_m'] for r in rows),
                               'maximum_body_tilt_deg':max(r['max_body_tilt_deg'] for r in rows),
                               'metrics':metrics}
        reports.append({'checkpoint':str(Path(checkpoint).resolve()),'changed_runtime_code':sorted(changed),
                        'summary':summary,'episodes':episodes})
    comparisons=[]
    for other in reports[1:]:
        per_scenario={}
        for scenario in scenarios:
            deltas={}
            for key in METRICS:
                a=reports[0]['summary'][scenario]['metrics'][key]
                b=other['summary'][scenario]['metrics'][key]
                deltas[key]=b['mean']-a['mean'] if a is not None and b is not None else None
            per_scenario[scenario]=deltas
        comparisons.append({'candidate':other['checkpoint'],'minus_first_checkpoint':per_scenario})
    return {'scenarios':list(scenarios),'seeds':list(seeds),'steps':steps,'randomize':randomize,'timing_profile_override':timing_profile,
            'note':'Paired seeds; simulator and physical parameters remain provisional. Lower errors/power are not alone proof of a better gait.',
            'reports':reports,'comparisons':comparisons}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoints',type=Path,nargs='+',required=True,help='first checkpoint is comparison baseline')
    p.add_argument('--scenarios',nargs='+',choices=list(SCENARIOS)+['transitions'],default=list(DEFAULT_SCENARIOS))
    p.add_argument('--seeds',type=int,nargs='+',default=[1000,2000,3000])
    p.add_argument('--steps',type=int,default=200)
    p.add_argument('--randomize',action='store_true',help='provisional physical randomization, not measured ranges')
    p.add_argument('--timing-profile',choices=['legacy','window-disarmed'],help='override acquisition timing profile')
    p.add_argument('--output',type=Path,help='new JSON output, refuses overwrite')
    args=p.parse_args()
    if args.steps<=40:p.error('steps must exceed the 40-step transition window')
    result=benchmark(args.checkpoints,args.scenarios,args.seeds,args.steps,args.randomize,args.timing_profile)
    content=json.dumps(result,indent=2)+'\n'
    if args.output:
        with args.output.open('x') as out:out.write(content)
    print(content,end='')


if __name__=='__main__':main()
