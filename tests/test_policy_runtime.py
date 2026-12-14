"""The real-side target arithmetic must match the simulated action path."""
import numpy as np
import pytest

from simulation.build_model import NOMINAL
from simulation.geometry import RADIANS_PER_TICK
from simulation.policy_runtime import ACTION_SCALE, policy_targets
from simulation.snoop_env import SnoopEnv
from simulation.telemetry import SIGNS
from simulation.trot_residual import TrotOmniFootspace
from simulation.telemetry import IDS
from scripts.shadow_rl_telemetry import shadow


def test_target_calculation_matches_simulator():
    env = TrotOmniFootspace(SnoopEnv(task='trot'), stage='forward')
    observation, _ = env.reset(seed=4000)
    random = np.random.default_rng(42)
    try:
        for _ in range(60):
            action = random.uniform(-1, 1, 12)
            target, _ = policy_targets(observation, action, list(env.unwrapped.calibration.zero))
            observation, _, terminated, truncated, _ = env.step(action)
            actual = np.asarray(NOMINAL) + np.asarray(SIGNS) * np.rint(
                env.unwrapped.previous_action * ACTION_SCALE / RADIANS_PER_TICK).astype(int)
            np.testing.assert_array_equal(target, actual)
            if terminated or truncated:
                break
    finally:
        env.close()


def test_offline_shadow_initializes_and_rejects_mismatched_calibration():
    class ZeroActor:
        def run(self, _outputs, inputs):
            assert inputs['observation'].shape == (1, 49)
            return [np.zeros((1, 12), dtype=np.float32)]

    env = SnoopEnv(task='trot')
    env.reset(seed=42)
    try:
        rows = []
        for seq in range(12):
            state = env._sample(t_us=seq*50000, static=True)
            state.update(T=-702, seq=seq, id=IDS, sign=SIGNS,
                         zero=list(env.calibration.zero), imu_ack=True)
            rows.append(state)
        result = list(shadow(rows, ZeroActor(), env.calibration, (.1, 0., 0.)))
        assert any(row['ready'] for row in result)
        assert all(len(row['hypothetical_target']) == 12 for row in result if row['ready'])
        rows[-1] = dict(rows[-1], zero=[511]*12)
        with pytest.raises(ValueError, match='calibration'):
            list(shadow(rows, ZeroActor(), env.calibration, (.1, 0., 0.)))
    finally:
        env.close()
