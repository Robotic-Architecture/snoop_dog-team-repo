"""Evaluate every PPO checkpoint against a fixed baseline, without learning.

Ranking is a transparent heuristic for simulation triage, not a deployment gate.
"""
import argparse
import json
from pathlib import Path
import re
from training.benchmark_omni import benchmark, DEFAULT_SCENARIOS


def checkpoint_files(directory):
    directory=Path(directory)
    files=[]
    for path in (directory/'checkpoints').glob('ppo_*_steps.zip'):
        match=re.fullmatch(r'ppo_(\d+)_steps\.zip',path.name)
        if match:files.append((int(match.group(1)),path))
    files.sort()
    result=[p for _,p in files]
    if (directory/'final.zip').is_file():result.append(directory/'final.zip')
    return result


def score_report(report,baseline):
    """Hand-written triage score; comparisons and components remain visible."""
    contributions={}
    for scenario,row in report['summary'].items():
        metrics=row['metrics']
        def value(key):
            v=metrics[key]
            return v['mean'] if v else None
        speed=value('steady_mean_filtered_velocity_error_m_s')
        heading=value('steady_mean_abs_heading_error_deg')
        slip=value('mean_foot_contact_slip_m_s')
        tilt=value('mean_body_tilt_deg')
        target_rate=value('mean_motor_target_rate_rad_s')
        if None in (speed,heading,slip,tilt,target_rate):
            return {'eligible':False,'reason':'missing required metrics','score':None,'components':{}}
        contributions[scenario]=speed/.05+heading/20.+slip/.05+tilt/10.+target_rate/5.
    any_failure=any(v['early_terminations'] or v['invalid_observations'] for v in report['summary'].values())
    fwd=report['summary']['forward']['metrics'];base=baseline['summary']['forward']['metrics']
    speed_ok=(fwd['steady_mean_filtered_velocity_error_m_s']['mean'] <=
              base['steady_mean_filtered_velocity_error_m_s']['mean']+.01)
    heading_ok=(fwd['steady_mean_abs_heading_error_deg']['mean'] <=
                base['steady_mean_abs_heading_error_deg']['mean']+5.)
    return {'eligible':not any_failure and speed_ok and heading_ok,
            'no_early_termination':not any_failure,'forward_speed_guard':speed_ok,
            'forward_heading_guard':heading_ok,
            'score':sum(contributions.values())/len(contributions),'components':contributions}


def compare(baseline,directory,seeds=(1000,2000,3000),steps=200,randomize=False,timing_profile=None):
    candidates=checkpoint_files(directory)
    if not candidates:raise ValueError('no checkpoints in run directory')
    paths=[Path(baseline)]+candidates
    data=benchmark(paths,DEFAULT_SCENARIOS,seeds,steps,randomize,timing_profile)
    return rank_reports(data)


def rank_reports(data):
    """Apply the current explicit guards to an existing benchmark report."""
    for report in data['reports']:
        report['triage']=score_report(report,data['reports'][0])
    baseline_score=data['reports'][0]['triage']['score']
    for report in data['reports'][1:]:
        triage=report['triage'];score=triage['score']
        triage['better_than_baseline']=bool(score is not None and baseline_score is not None and score<baseline_score-1e-12)
        triage['eligible_for_promotion']=bool(triage['eligible'] and triage['better_than_baseline'])
    ordered=sorted(data['reports'][1:],key=lambda r:(not r['triage']['eligible_for_promotion'],r['triage']['score'] if r['triage']['score'] is not None else float('inf')))
    data['selection']={'method':'heuristic; assess held-out scenarios and visual motion before use',
                       'forward_speed_tolerance_m_s':.01,'forward_heading_tolerance_deg':5.,
                       'eligible_checkpoints':[r['checkpoint'] for r in ordered if r['triage']['eligible_for_promotion']],
                       'ranked_checkpoints':[r['checkpoint'] for r in ordered]}
    return data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',required=True,type=Path)
    p.add_argument('--run',required=True,type=Path)
    p.add_argument('--seeds',type=int,nargs='+',default=[1000,2000,3000])
    p.add_argument('--steps',type=int,default=200)
    p.add_argument('--randomize',action='store_true')
    p.add_argument('--timing-profile',choices=['legacy','window-disarmed'])
    p.add_argument('--output',type=Path,required=True,help='new JSON report; refuses overwrite')
    args=p.parse_args()
    if args.steps<=40:p.error('steps must exceed the 40-step transition window')
    result=compare(args.baseline,args.run,args.seeds,args.steps,args.randomize,args.timing_profile)
    with args.output.open('x') as out:json.dump(result,out,indent=2);out.write('\n')
    print(json.dumps({'report':str(args.output),'selection':result['selection'],
                      'triage':[{'checkpoint':r['checkpoint'],**r['triage']} for r in result['reports']]},indent=2))


if __name__=='__main__':main()
