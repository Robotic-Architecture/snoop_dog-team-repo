import numpy as np

from simulation.puppy_residual import PuppyResidual
from simulation.snoop_env import SnoopEnv
from training.compare_puppy_residual import compare
from simulation.directional_reward import DirectionalReward, directional_terms
from simulation.puppy_hybrid_reference import PuppyHybridReference
from simulation.puppy_turn_reference import PuppyTurnReference
from simulation.puppy_spin_training import PuppySpinTraining, FrictionCurriculum
from simulation.puppy_spin_fallback import PuppySpinFallback
from simulation.spin_adjustment import SpinAdjustment, spin_weight
from simulation.puppy_slow_turn_reference import PuppySlowTurnReference
from simulation.puppy_curved_turn_reference import PuppyCurvedTurnReference
from simulation.puppy_stop_reference import PuppyStopReference, StopAwarePolicy, command_activity


class Teacher:
    def __init__(self):
        self.resets = 0
    def reset(self):
        self.resets += 1
    def reference(self, observation, command, env):
        return np.full(12, .1, dtype=np.float32), 0


def test_hybrid_reference_preserves_forward_and_supplies_lateral_phase():
    forward = PuppyHybridReference(SnoopEnv(task='trot'), Teacher(), fixed_command=(.1, 0., 0.))
    lateral = PuppyHybridReference(SnoopEnv(task='trot'), Teacher(), fixed_command=(0., .04, 0.))
    try:
        obs, _ = forward.reset(seed=42)
        np.testing.assert_allclose(obs[-12:], .1)
        first, _ = lateral.reset(seed=42)
        second, _, _, _, _ = lateral.step(np.zeros(12))
        assert not np.allclose(first[-12:], .1)
        assert not np.allclose(first[-12:], second[-12:])
    finally:
        forward.close()
        lateral.close()


def test_turn_reference_keeps_forward_and_adds_spin_trajectory():
    forward = PuppyTurnReference(SnoopEnv(task='trot'), Teacher(), fixed_command=(.1, 0., 0.))
    spin = PuppyTurnReference(SnoopEnv(task='trot'), Teacher(), fixed_command=(0., 0., .1))
    try:
        obs, _ = forward.reset(seed=42)
        np.testing.assert_allclose(obs[-12:], .1)
        first, _ = spin.reset(seed=42)
        second, _, _, _, _ = spin.step(np.zeros(12))
        assert not np.allclose(first[-12:], .1)
        assert not np.allclose(first[-12:], second[-12:])
    finally:
        forward.close()
        spin.close()


def test_slow_spin_keeps_forward_and_changes_reference_phase():
    slow = PuppySlowTurnReference(SnoopEnv(task='trot'), Teacher(), fixed_command=(0., 0., .1))
    fast = PuppyTurnReference(SnoopEnv(task='trot'), Teacher(), fixed_command=(0., 0., .1))
    try:
        slow.reset(seed=42); fast.reset(seed=42)
        slow_obs, _, _, _, _ = slow.step(np.zeros(12))
        fast_obs, _, _, _, _ = fast.step(np.zeros(12))
        assert not np.allclose(slow_obs[-12:], fast_obs[-12:])
    finally:
        slow.close()
        fast.close()


def test_curved_reference_preserves_forward_and_lateral_without_yaw():
    for command in ((.1, 0., 0.), (0., .04, 0.)):
        a = PuppyHybridReference(SnoopEnv(task='trot'), Teacher(), fixed_command=command)
        b = PuppyCurvedTurnReference(SnoopEnv(task='trot'), Teacher(), fixed_command=command)
        try:
            obs_a, _ = a.reset(seed=42)
            obs_b, _ = b.reset(seed=42)
            np.testing.assert_array_equal(obs_a, obs_b)
        finally:
            a.close(); b.close()


def test_stop_reference_and_policy_go_to_rest_smoothly():
    class Policy:
        def predict(self, observation, deterministic=True): return np.ones(12), None
    policy = StopAwarePolicy(Policy())
    obs = np.zeros(57, dtype=np.float32)
    np.testing.assert_array_equal(policy.predict(obs)[0], np.zeros(12))
    obs[42] = .015
    np.testing.assert_allclose(policy.predict(obs)[0], .5, atol=1e-6)
    assert command_activity((.1, 0., 0.)) == 1.
    assert command_activity((0., .04, 0.)) == 1.
    env = PuppyStopReference(SnoopEnv(task='trot'), Teacher(), fixed_command=(0., 0., 0.))
    try:
        state, _ = env.reset(seed=42)
        np.testing.assert_array_equal(state[-12:], np.zeros(12))
    finally:
        env.close()


def test_spin_curriculum_contains_both_turn_directions_and_friction_is_reset():
    base = SnoopEnv(task='trot', randomize=False)
    env = FrictionCurriculum(PuppySpinTraining(base, Teacher(), command_mode='mixed'))
    try:
        env.reset(seed=42)
        commands = []
        for _ in range(100):
            env.env.choose_command()
            commands.append(env.env.target_command.copy())
        spins = [x[2] for x in commands if x[0] == 0. and x[1] == 0. and x[2] != 0.]
        assert any(x > 0. for x in spins) and any(x < 0. for x in spins)
        _, info = env.reset(seed=123)
        first = base.model.geom_friction.copy()
        assert .35 <= info['friction_curriculum_scale'] <= 1.2
        env.reset(seed=123)
        np.testing.assert_allclose(base.model.geom_friction, first)
    finally:
        env.close()


def test_pure_spin_can_ignore_unused_unreachable_puppy_reference():
    import pytest
    class Broken(Teacher):
        def reference(self, observation, command, env): raise ValueError('unreachable')
    pure = PuppySpinFallback(SnoopEnv(task='trot'), Broken(), fixed_command=(0., 0., .1))
    moving = PuppySpinFallback(SnoopEnv(task='trot'), Broken(), fixed_command=(.1, 0., .1))
    try:
        obs, _ = pure.reset(seed=42)
        assert obs.shape == (57,) and np.isfinite(obs).all()
        with pytest.raises(ValueError, match='unreachable'):
            moving.reset(seed=42)
    finally:
        pure.close()
        moving.close()


def test_directional_reward_prefers_correct_signed_motion():
    cmd = [0., .04, .1]
    correct = directional_terms([0., .04], .1, cmd)
    wrong = directional_terms([0., -.04], -.1, cmd)
    stopped = directional_terms([0., 0.], 0., cmd)
    assert sum(correct.values()) > sum(stopped.values()) > sum(wrong.values())
    cmd = [0., -.04, -.1]
    assert sum(directional_terms([0., -.04], -.1, cmd).values()) > sum(directional_terms([0., .04], .1, cmd).values())


def test_directional_reward_preserves_policy_interface():
    env = DirectionalReward(PuppyResidual(SnoopEnv(task='trot'), Teacher(), fixed_command=(0., .04, .1)))
    try:
        obs, _ = env.reset(seed=42)
        assert obs.shape == (57,)
        obs, reward, _, _, info = env.step(np.zeros(12))
        assert obs.shape == (57,) and np.isfinite(reward)
        assert set(info['directional_reward']) == {'filtered_lateral_tracking', 'filtered_yaw_tracking'}
    finally:
        env.close()


def test_increasing_residual_range_preserves_initial_unsaturated_correction():
    import torch
    from types import SimpleNamespace
    from training.train_puppy_directional import rescale_actor
    layer = torch.nn.Linear(3, 2)
    model = SimpleNamespace(policy=SimpleNamespace(action_net=layer,
                            optimizer=torch.optim.Adam(layer.parameters())))
    observation = torch.tensor([.1, -.2, .3])
    before = layer(observation).detach().numpy() * .2
    rescale_actor(model, .2, .6)
    after = layer(observation).detach().numpy() * .6
    np.testing.assert_allclose(before, after, rtol=1e-6, atol=1e-7)


def test_command_mixture_preserves_zero_yaw_and_is_continuous():
    from training.evaluate_puppy_mixture import CommandMixture
    class Policy:
        def __init__(self, value): self.value = value
        def predict(self, observation, deterministic=True): return np.full(12, self.value), None
    mix = CommandMixture(Policy(.1), Policy(.7))
    obs = np.zeros(57, dtype=np.float32)
    obs[42:45] = [.1, 0., 0.]
    np.testing.assert_allclose(mix.predict(obs)[0], .1)
    obs[44] = 1e-5
    assert np.max(np.abs(mix.predict(obs)[0]-.1)) < .001
    obs[42:45] = [0., 0., .1]
    np.testing.assert_allclose(mix.predict(obs)[0], .7, atol=1e-9)
    left = CommandMixture(Policy(.1), Policy(.7), left_only=True)
    obs[42:45] = [0., 0., -.1]
    np.testing.assert_allclose(left.predict(obs)[0], .1)
    obs[44] = .1
    np.testing.assert_allclose(left.predict(obs)[0], .7, atol=1e-9)


def test_spin_adjustment_never_changes_no_yaw_actions():
    class Baseline:
        def predict(self, observation, deterministic=True): return np.full(12, .1), None
    base = SnoopEnv(task='trot')
    env = SpinAdjustment(PuppyTurnReference(base, Teacher(), fixed_command=(.1, 0., 0.)), Baseline())
    try:
        env.reset(seed=42)
        _, _, _, _, info = env.step(np.ones(12, dtype=np.float32))
        assert info['spin_correction_weight'] == 0.
        expected = np.rint(.12*base.action_scale/base.tick)*base.tick
        np.testing.assert_allclose(base.data.ctrl, expected)
        assert spin_weight((0., 0., .1)) > .999
        assert spin_weight((.1, 0., 1e-5)) < .001
    finally:
        env.close()


def test_gated_evaluator_matches_training_action_rule():
    from training.evaluate_gated_spin import CommandMixture
    class Policy:
        def __init__(self, value): self.value = value
        def predict(self, observation, deterministic=True): return np.full(12, self.value), None
    obs = np.zeros(57, dtype=np.float32)
    obs[42:45] = [.1, 0., .1]
    action, _ = CommandMixture(Policy(.2), Policy(.5)).predict(obs)
    np.testing.assert_allclose(action, .2+spin_weight(obs[42:45])*.3*.5)


def test_zero_residual_retains_reference_targets_and_reset():
    teacher = Teacher()
    env = PuppyResidual(SnoopEnv(task='trot'), teacher, command_mode='forward')
    try:
        obs, info = env.reset(seed=42)
        assert obs.shape == (57,) and teacher.resets == 1
        assert info['command'] == [.1, 0., 0.]
        assert np.allclose(obs[-12:], .1)
        _, _, _, _, info = env.step(np.zeros(12))
        expected = np.rint(.1*env.unwrapped.action_scale/env.unwrapped.tick)*env.unwrapped.tick
        np.testing.assert_allclose(env.unwrapped.data.ctrl, expected)
        assert info['residual_cost'] == 0.
        env.reset(seed=43)
        assert teacher.resets == 2
    finally:
        env.close()


def test_residual_changes_targets_and_costs_effort():
    env = PuppyResidual(SnoopEnv(task='trot'), Teacher(), command_mode='forward')
    try:
        env.reset(seed=42)
        _, _, _, _, info = env.step(np.ones(12, dtype=np.float32))
        assert info['residual_cost'] > 0.
        assert np.all(env.unwrapped.data.ctrl > 0.)
    finally:
        env.close()


def test_unreachable_teacher_target_terminates_only_the_episode():
    class Unreachable(Teacher):
        def reference(self, observation, command, env):
            if env.steps:
                raise ValueError('unreachable foot')
            return super().reference(observation, command, env)

    env = PuppyResidual(SnoopEnv(task='trot'), Unreachable(), command_mode='forward')
    try:
        env.reset(seed=42)
        obs, reward, terminated, _, info = env.step(np.zeros(12))
        assert terminated and obs.shape == (57,) and np.isfinite(obs).all()
        assert info['teacher_out_of_workspace'] == 'unreachable foot'
        assert reward < 0.
        assert env.reset(seed=43)[0].shape == (57,)
    finally:
        env.close()


def test_fixed_command_remains_consistent_for_evaluation():
    env = PuppyResidual(SnoopEnv(task='trot'), Teacher(), fixed_command=(0., .04, 0.))
    try:
        obs, info = env.reset(seed=42)
        np.testing.assert_allclose(obs[42:45], [0., .04, 0.])
        np.testing.assert_allclose(info['command'], [0., .04, 0.])
        obs, _, _, _, info = env.step(np.zeros(12))
        np.testing.assert_allclose(obs[42:45], [0., .04, 0.])
        np.testing.assert_allclose(info['command'], [0., .04, 0.])
    finally:
        env.close()


def test_comparison_reports_early_termination_without_scoring_partial_episode():
    def row(seed, steps, terminated, velocity):
        return {'seed': seed, 'steps': steps, 'terminated': terminated,
                'mean_velocity_error_m_s': velocity, 'mean_yaw_rate_error_rad_s': .2,
                'return': 10.}
    base = {'teacher_sha256': 'x', 'randomize': False, 'residual_scale': .2,
            'scenarios': {'forward': [row(1, 200, False, .1), row(2, 200, False, .1)]}}
    candidate = {'teacher_sha256': 'x', 'randomize': False, 'residual_scale': .2, 'checkpoint': 'student',
                 'scenarios': {'forward': [row(1, 200, False, .08), row(2, 10, True, 0.)]}}
    result = compare(base, candidate)['scenarios']['forward']
    assert result['student_terminated'] == 1
    assert result['different_episode_lengths'] == [2]
    assert result['student_minus_teacher']['mean_velocity_error_m_s']['seeds'] == [1]
    assert np.isclose(result['student_minus_teacher']['mean_velocity_error_m_s']['mean_difference'], -.02)


def test_comparison_uses_net_motion_and_rejects_different_commands():
    import pytest
    def report(command, yaw_error, lateral_error):
        row = {'seed': 1, 'steps': 200, 'terminated': False, 'command': command,
               'mean_velocity_error_m_s': .1, 'mean_yaw_rate_error_rad_s': .2,
               'net_yaw_rate_error_rad_s': yaw_error,
               'net_lateral_velocity_error_m_s': lateral_error, 'return': 10.}
        return {'teacher_sha256': 'x', 'randomize': False, 'residual_scale': .2,
                'checkpoint': 'student', 'scenarios': {'left': [row]}}
    base = report([0., .04, 0.], .1, .04)
    candidate = report([0., .04, 0.], .06, .01)
    diff = compare(base, candidate)['scenarios']['left']['student_minus_teacher']
    assert np.isclose(diff['net_yaw_rate_error_rad_s']['mean_difference'], -.04)
    assert np.isclose(diff['net_lateral_velocity_error_m_s']['mean_difference'], -.03)
    with pytest.raises(ValueError, match='nonmatching commands'):
        compare(base, report([0., -.04, 0.], .06, .01))
    candidate['scenarios']['right'] = candidate['scenarios']['left']
    with pytest.raises(ValueError, match='different scenarios'):
        compare(base, candidate)
