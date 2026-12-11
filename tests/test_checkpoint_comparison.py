import json
from pathlib import Path
import pytest
from training import compare_checkpoints as cc


def metric(value):return {'mean':value,'worst':value}


def report(path,speed=.02,heading=5.,fall=0):
    m={'steady_mean_filtered_velocity_error_m_s':metric(speed),'steady_mean_abs_heading_error_deg':metric(heading),
       'mean_foot_contact_slip_m_s':metric(.01),'mean_body_tilt_deg':metric(2.)}
    m['mean_motor_target_rate_rad_s']=metric(1.)
    return {'checkpoint':str(path),'summary':{name:{'metrics':m,'early_terminations':fall,'invalid_observations':0}
           for name in cc.DEFAULT_SCENARIOS}}


def test_discover_sorted_and_preserve_final(tmp_path):
    d=tmp_path/'checkpoints';d.mkdir()
    for name in ('ppo_200000_steps.zip','ppo_100000_steps.zip','ignored.zip'):(d/name).touch()
    (tmp_path/'final.zip').touch()
    assert [p.name for p in cc.checkpoint_files(tmp_path)]==['ppo_100000_steps.zip','ppo_200000_steps.zip','final.zip']


def test_guards_reject_forward_regression_and_failures():
    base=report('base')
    assert cc.score_report(report('good',.025,7),base)['eligible']
    assert not cc.score_report(report('bad speed',.031,5),base)['eligible']
    assert not cc.score_report(report('bad heading',.02,10.1),base)['eligible']
    assert not cc.score_report(report('fall',.02,5,1),base)['eligible']


def test_comparison_evaluates_all_candidates_and_orders_eligible(tmp_path,monkeypatch):
    d=tmp_path/'checkpoints';d.mkdir()
    for n in (100,200):(d/f'ppo_{n}_steps.zip').touch()
    (tmp_path/'final.zip').touch()
    def fake_benchmark(paths,scenarios,seeds,steps,randomize,timing_profile=None):
        rows=[report(paths[0],.03),report(paths[1],.024),report(paths[2],.045),report(paths[3],.021)]
        return {'reports':rows}
    monkeypatch.setattr(cc,'benchmark',fake_benchmark)
    result=cc.compare('baseline.zip',tmp_path,seeds=[1],steps=60)
    assert len(result['reports'])==4
    assert result['selection']['eligible_checkpoints'][0].endswith('final.zip')
    assert result['selection']['ranked_checkpoints'][-1].endswith('ppo_200_steps.zip')


def test_comparison_does_not_promote_equal_or_worse_candidate(tmp_path,monkeypatch):
    (tmp_path/'checkpoints').mkdir();(tmp_path/'final.zip').touch()
    monkeypatch.setattr(cc,'benchmark',lambda paths,*args,**kw:{'reports':[report(paths[0]),report(paths[1])]})
    result=cc.compare('baseline.zip',tmp_path,seeds=[1],steps=60)
    assert result['selection']['eligible_checkpoints']==[]
    assert not result['reports'][1]['triage']['better_than_baseline']
