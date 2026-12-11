import numpy as np
import pytest
from training import evaluate_omni
from training.benchmark_omni import benchmark


class ZeroPolicy:
    def predict(self,obs,deterministic=True):
        return np.zeros(12),None


@pytest.fixture
def fake_checkpoint(monkeypatch):
    monkeypatch.setattr(evaluate_omni,'checkpoint_config',lambda _: {'controller':'trot-omni-v3',
        'walk_reward':'tracking_v3','imu_average':True,'servo_envelope':True})
    monkeypatch.setattr(evaluate_omni,'checkpoint_inputs',lambda _: (None,[]))
    monkeypatch.setattr(evaluate_omni.PPO,'load',lambda *a,**kw:ZeroPolicy())


def test_power_labels_and_steady_metrics(fake_checkpoint):
    result=evaluate_omni.run('example.zip',['forward'],steps=60,seed=1000)
    row=result['scenarios'][0]
    assert row['seed']==1000 and row['steady_mean_velocity_error_m_s'] is not None
    assert row['steady_mean_filtered_velocity_error_m_s'] is not None
    assert row['mean_abs_mechanical_power_total_W']==pytest.approx(12*row['mean_abs_mechanical_power_per_motor_W'])
    assert 'mean_abs_mechanical_power_W' not in row
    assert row['foot_contact_samples']>0 and row['mean_foot_contact_slip_m_s']>=0
    assert row['mean_body_tilt_deg']>=0


def test_contact_slip_uses_velocity_at_contact_not_geom_center(monkeypatch):
    from types import SimpleNamespace
    contact=SimpleNamespace(dist=0.,geom1=0,geom2=1,pos=np.array([0.,1.,0.]))
    data=SimpleNamespace(contact=[contact],geom_xpos=np.zeros((2,3)))
    def fake_velocity(model,data,kind,geom,out,local):
        # omega z=2 and centre velocity x=3 imply contact velocity x=1.
        out[:]=[0.,0.,2.,3.,0.,0.]
    monkeypatch.setattr(evaluate_omni.mujoco,'mj_objectVelocity',fake_velocity)
    assert evaluate_omni.foot_contact_slip(None,data,0,[1])==pytest.approx([1.])


def test_scenario_seed_independent_of_order_and_randomization_reported(fake_checkpoint):
    multi=evaluate_omni.run('example.zip',['forward','stop'],steps=60,seed=2000,randomize=True)
    one=evaluate_omni.run('example.zip',['stop'],steps=60,seed=2000,randomize=True)
    assert multi['scenarios'][1]==one['scenarios'][0]
    assert one['randomize'] and one['scenarios'][0]['randomization']['mass_scale']!=1.


def test_paired_benchmark_reports_falls_and_deltas(fake_checkpoint):
    result=benchmark(['a.zip','b.zip'],['forward'],seeds=[1,2],steps=60)
    assert result['reports'][0]['summary']['forward']['episodes']==2
    assert result['reports'][0]['summary']['forward']['falls']==0
    delta=result['comparisons'][0]['minus_first_checkpoint']['forward']
    assert delta['steady_mean_velocity_error_m_s']==pytest.approx(0.)


def test_closed_viewer_returns_without_processing_empty_episode(fake_checkpoint,monkeypatch):
    import mujoco.viewer
    class ClosedViewer:
        class Camera:
            distance=0.;elevation=0.
        cam=Camera()
        closed=False
        def is_running(self):return False
        def close(self):self.closed=True
        def _sim(self):return None
    viewer=ClosedViewer()
    monkeypatch.setattr(mujoco.viewer,'launch_passive',lambda *args,**kw:viewer)
    result=evaluate_omni.run('example.zip',['forward'],steps=60,render=True)
    assert result['scenarios']==[] and viewer.closed
