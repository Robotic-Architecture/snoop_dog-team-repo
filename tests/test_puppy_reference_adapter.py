import math
import numpy as np
import pytest
import torch

from simulation.build_model import NOMINAL
from simulation.geometry import RADIANS_PER_TICK
from simulation.kinematics import planar_forward
from simulation.snoop_env import SnoopEnv
from simulation.puppy_residual import PuppyResidual
from simulation.telemetry import SIGNS
from training.evaluate_puppy_reference import targets_from_reference
from training.replay_servo_trace import episode
from rl_transfer.run_puppy import run as run_puppy
from rl_transfer.run_puppy import project_near_reference_boundary


def test_reference_leg_targets_roundtrip_in_simulation_only():
    env = SnoopEnv(task='trot')
    try:
        # Reference output order RR, FR, FL, RL, each: wiggle, x, down.
        feet = [(4., 5., 83.), (4., 7., 84.), (4., 9., 85.), (4., 11., 86.)]
        target, clipped = targets_from_reference(np.asarray(feet).ravel(), env)
        assert clipped == 0
        ticks = np.asarray(NOMINAL)+np.asarray(SIGNS)*target*env.action_scale/RADIANS_PER_TICK
        angles = np.asarray(SIGNS)*(ticks-np.asarray(env.calibration.zero))*RADIANS_PER_TICK
        for leg, reference_index in enumerate((2, 3, 1, 0)):
            fore = (0, 4, 6, 10)[leg]
            back = (1, 5, 7, 11)[leg]
            point = planar_forward(angles[fore], angles[back])
            assert math.isclose(point.x*1000, feet[reference_index][1], abs_tol=1e-8)
            assert math.isclose(point.y*1000, feet[reference_index][2], abs_tol=1e-8)
    finally:
        env.close()


def test_reference_rejects_unreachable_foot():
    env = SnoopEnv(task='trot')
    try:
        with pytest.raises(ValueError):
            targets_from_reference(np.tile([4., 500., 83.], 4), env)
    finally:
        env.close()


def test_recorded_trace_replay_initializes_closed_linkage():
    trace = [{'state': {'p': list(NOMINAL)}, 'target': list(NOMINAL)} for _ in range(8)]
    report = episode(trace, delay_ms=40.)
    assert report['steps'] == 7
    assert report['initial_max_loop_closure_m'] < 1e-8
    assert np.isfinite(report['mean_abs_error_ticks'])


def test_puppy_runner_keeps_velocity_command_across_cycles(monkeypatch):
    env = SnoopEnv(task='trot')
    env.reset(seed=1)

    class Link:
        def __init__(self):
            self.seq = 0
            self.stopped = False
        def start(self, _token):
            return NOMINAL
        def sample(self):
            row = env._sample(t_us=self.seq*50000, static=True)
            row['seq'] = self.seq
            self.seq += 1
            return row
        def send_target(self, _target):
            pass
        def stop(self):
            self.stopped = True

    class Policy:
        def act_inference(self, _inputs):
            return torch.zeros((1, 12))

    class Pipeline:
        def state_to_obs(self, _state, top_commands):
            assert top_commands == [.1, 0., .1]
            return {}
        def action_to_command(self, _action, fix_j0):
            assert fix_j0
            return np.tile([4., 5., 83.], 4)

    monkeypatch.setattr('rl_transfer.run_puppy.time.sleep', lambda _: None)
    link, records = Link(), []
    try:
        run_puppy(link, Policy(), Pipeline(), env, env.calibration, records.append,
                  steps=3, command=(.1, 0., .1))
        assert sum(row['ready'] for row in records) == 3
        assert link.stopped
    finally:
        env.close()


def test_puppy_runner_records_invalid_target_before_stopping(monkeypatch):
    import pytest
    env = SnoopEnv(task='trot')
    env.reset(seed=1)

    class Link:
        seq = 0
        stopped = False
        def start(self, _token): return NOMINAL
        def sample(self):
            row = env._sample(t_us=self.seq*50000, static=True)
            row['seq'] = self.seq
            self.seq += 1
            return row
        def send_target(self, _target): pass
        def stop(self): self.stopped = True

    class Policy:
        def act_inference(self, _inputs): return torch.zeros((1, 12))

    class Pipeline:
        def state_to_obs(self, _state, top_commands): return {}
        def action_to_command(self, _action, fix_j0): return np.tile([4., 5., 83.], 4)

    def fail(*_args): raise ValueError('bad foot')
    monkeypatch.setattr('rl_transfer.run_puppy.time.sleep', lambda _: None)
    monkeypatch.setattr('rl_transfer.run_puppy.targets_from_reference', fail)
    link, records = Link(), []
    try:
        with pytest.raises(ValueError, match='bad foot'):
            run_puppy(link, Policy(), Pipeline(), env, env.calibration, records.append, steps=3)
        assert link.stopped
        assert records[-1]['error'] == 'bad foot'
        assert len(records[-1]['foot_command']) == 12
        assert records[-1]['state']['seq'] >= 0
    finally:
        env.close()


def test_puppy_runner_stops_on_keyboard_interrupt(monkeypatch):
    env = SnoopEnv(task='trot')
    env.reset(seed=1)
    class Link:
        seq = 0
        stopped = False
        def start(self, _token): return NOMINAL
        def sample(self):
            state = env._sample(t_us=self.seq*50000, static=True)
            state['seq'] = self.seq
            self.seq += 1
            return state
        def send_target(self, _target): pass
        def stop(self): self.stopped = True
    class Policy:
        def act_inference(self, _inputs): raise KeyboardInterrupt()
    class Pipeline:
        def state_to_obs(self, _state, top_commands): return {}
    monkeypatch.setattr('rl_transfer.run_puppy.time.sleep', lambda _: None)
    link = Link()
    try:
        with pytest.raises(KeyboardInterrupt):
            run_puppy(link, Policy(), Pipeline(), env, env.calibration, lambda _: None, steps=3)
        assert link.stopped
    finally:
        env.close()


def test_reference_projection_corrects_only_nearby_recorded_boundary():
    import pytest
    env = SnoopEnv(task='trot')
    feet = np.array([4., -39.680267333984375, 99.84440612792969,
                     4., 24.576889038085938, 98.18696594238281,
                     4., -.843167781829834, 102.14603424072266,
                     4., 4.796238422393799, 95.79710388183594])
    positions = [455, 555, 709, 360, 476, 450, 516, 461, 336, 683, 661, 509]
    try:
        corrected, changed = project_near_reference_boundary(feet, positions, env.calibration.zero)
        assert len(changed) == 1 and changed[0]['leg'] == 3
        assert 0. < changed[0]['adjustment_mm'] <= .5
        targets_from_reference(corrected, env)
        far = feet.copy(); far[1] -= 10.
        with pytest.raises(ValueError):
            project_near_reference_boundary(far, positions, env.calibration.zero)
    finally:
        env.close()


def test_bounded_simulation_teacher_uses_recorded_motor_pose():
    from simulation.bounded_puppy_teacher import BoundedPuppyTeacher
    env = SnoopEnv(task='trot')
    feet = np.array([4., -39.680267333984375, 99.84440612792969,
                     4., 24.576889038085938, 98.18696594238281,
                     4., -.843167781829834, 102.14603424072266,
                     4., 4.796238422393799, 95.79710388183594])
    positions = np.array([455, 555, 709, 360, 476, 450, 516, 461, 336, 683, 661, 509])
    class Policy:
        def act_inference(self, _inputs): return torch.zeros((1, 12))
    class Pipeline:
        def state_to_obs(self, _state, top_commands): return {}
        def action_to_command(self, _action, fix_j0): return feet
    teacher = BoundedPuppyTeacher.__new__(BoundedPuppyTeacher)
    teacher.policy, teacher.pipeline, teacher.projections = Policy(), Pipeline(), 0
    obs = np.zeros(45, dtype=np.float32)
    obs[5] = -1.
    obs[6:18] = np.asarray(SIGNS)*(positions-NOMINAL)*RADIANS_PER_TICK
    try:
        action, _ = teacher.reference(obs, (0., 0., 0.), env)
        assert action.shape == (12,) and teacher.projections == 1
    finally:
        env.close()


def test_zero_residual_preserves_puppy_targets(monkeypatch):
    env = SnoopEnv(task='trot')
    env.reset(seed=1)

    class Link:
        def __init__(self):
            self.seq = 0
            self.targets = []
        def start(self, _token):
            return NOMINAL
        def sample(self):
            row = env._sample(t_us=self.seq*50000, static=True)
            row['seq'] = self.seq; self.seq += 1
            return row
        def send_target(self, target):
            self.targets.append(target)
        def stop(self):
            pass

    class Policy:
        def act_inference(self, _inputs):
            return torch.zeros((1, 12))

    class Pipeline:
        def state_to_obs(self, _state, top_commands):
            return {}
        def action_to_command(self, _action, fix_j0):
            return np.tile([4., 5., 83.], 4)

    class Residual:
        def predict(self, observation, deterministic):
            assert observation.shape == (57,) and deterministic
            return np.zeros(12), None

    monkeypatch.setattr('rl_transfer.run_puppy.time.sleep', lambda _: None)
    a, b = Link(), Link()
    try:
        run_puppy(a, Policy(), Pipeline(), env, env.calibration, lambda _: None, steps=3)
        run_puppy(b, Policy(), Pipeline(), env, env.calibration, lambda _: None, steps=3,
                  residual_model=Residual())
        np.testing.assert_array_equal(a.targets, b.targets)
    finally:
        env.close()


def test_nonzero_residual_matches_simulated_target(monkeypatch):
    base = SnoopEnv(task='trot')
    base.reset(seed=1)
    command = np.tile([4., 5., 83.], 4)
    reference, _ = targets_from_reference(command, base)

    class Teacher:
        def reset(self):
            pass
        def reference(self, observation, velocity, env):
            return reference, 0

    class Link:
        def __init__(self):
            self.seq = 0
            self.targets = []
        def start(self, _token):
            return NOMINAL
        def sample(self):
            row = base._sample(t_us=self.seq*50000, static=True)
            row['seq'] = self.seq; self.seq += 1
            return row
        def send_target(self, target):
            self.targets.append(target)
        def stop(self):
            pass

    class Policy:
        def act_inference(self, _inputs):
            return torch.zeros((1, 12))

    class Pipeline:
        def state_to_obs(self, _state, top_commands):
            return {}
        def action_to_command(self, _action, fix_j0):
            return command

    class Residual:
        def predict(self, observation, deterministic):
            return np.full(12, .5), None

    monkeypatch.setattr('rl_transfer.run_puppy.time.sleep', lambda _: None)
    link = Link()
    try:
        run_puppy(link, Policy(), Pipeline(), base, base.calibration, lambda _: None,
                  steps=1, residual_model=Residual(), residual_scale=.2)
        env = PuppyResidual(base, Teacher(), command_mode='forward', residual_scale=.2)
        env.reset(seed=1)
        env.step(np.full(12, .5, dtype=np.float32))
        simulated_ticks = np.asarray(NOMINAL)+np.asarray(SIGNS)*np.rint(base.data.ctrl/RADIANS_PER_TICK)
        np.testing.assert_array_equal(link.targets[-1], simulated_ticks)
    finally:
        base.close()


@pytest.mark.parametrize('turn_reference,velocity', [(False, (0., .04, 0.)), (True, (0., 0., .1))])
def test_hybrid_runtime_matches_simulated_lateral_target(monkeypatch, turn_reference, velocity):
    from simulation.puppy_hybrid_reference import PuppyHybridReference
    from simulation.puppy_turn_reference import PuppyTurnReference
    base = SnoopEnv(task='trot')
    base.reset(seed=1)
    command = np.tile([4., 5., 83.], 4)
    reference, _ = targets_from_reference(command, base)

    class Teacher:
        def reset(self): pass
        def reference(self, observation, velocity, env): return reference, 0
    class Link:
        seq = 0
        targets = []
        def start(self, _token): return NOMINAL
        def sample(self):
            row = base._sample(t_us=self.seq*50000, static=True)
            row['seq'] = self.seq; self.seq += 1
            return row
        def send_target(self, target): self.targets.append(target)
        def stop(self): pass
    class Policy:
        def act_inference(self, _inputs): return torch.zeros((1, 12))
    class Pipeline:
        def state_to_obs(self, _state, top_commands): return {}
        def action_to_command(self, _action, fix_j0): return command
    class Residual:
        def predict(self, observation, deterministic): return np.full(12, .1), None

    monkeypatch.setattr('rl_transfer.run_puppy.time.sleep', lambda _: None)
    link = Link()
    try:
        run_puppy(link, Policy(), Pipeline(), base, base.calibration, lambda _: None,
                  steps=1, command=velocity, residual_model=Residual(), residual_scale=.2,
                  hybrid=True, turn_reference=turn_reference)
        wrapper = PuppyTurnReference if turn_reference else PuppyHybridReference
        env = wrapper(base, Teacher(), fixed_command=velocity, residual_scale=.2)
        env.reset(seed=1)
        env.step(np.full(12, .1, dtype=np.float32))
        simulated_ticks = np.asarray(NOMINAL)+np.asarray(SIGNS)*np.rint(base.data.ctrl/RADIANS_PER_TICK)
        np.testing.assert_array_equal(link.targets[-1], simulated_ticks)
    finally:
        base.close()
