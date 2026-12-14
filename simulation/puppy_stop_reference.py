"""Experimental smooth zero-command transition for the hybrid reference."""
import numpy as np

from simulation.puppy_turn_reference import PuppyTurnReference


def command_activity(command):
    vx, vy, yaw = np.asarray(command, dtype=float)
    return float(np.clip(np.linalg.norm([vx/.03, vy/.03, yaw/.1]), 0., 1.))


class PuppyStopReference(PuppyTurnReference):
    def _append_reference(self, obs):
        result, clipped = super()._append_reference(obs)
        self.reference = (self.reference*command_activity(self.env.command)).astype(np.float32)
        result[-12:] = self.reference
        return result, clipped


class StopAwarePolicy:
    def __init__(self, policy):
        self.policy = policy

    def predict(self, observation, deterministic=True):
        action, state = self.policy.predict(observation, deterministic=deterministic)
        return np.asarray(action)*command_activity(observation[42:45]), state
