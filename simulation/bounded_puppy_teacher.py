"""Simulation reference with the same small workspace correction as hardware."""
import numpy as np
import torch

from rl_transfer.run_puppy import project_near_reference_boundary
from simulation.build_model import NOMINAL
from simulation.geometry import RADIANS_PER_TICK
from simulation.puppy_residual import PuppyTeacher
from simulation.telemetry import SIGNS
from training.evaluate_puppy_reference import state_from_observation, targets_from_reference


class BoundedPuppyTeacher(PuppyTeacher):
    def reset(self):
        super().reset()
        self.projections = 0

    def reference(self, observation, command, env):
        inputs = self.pipeline.state_to_obs(state_from_observation(observation), top_commands=list(command))
        with torch.inference_mode():
            action = self.policy.act_inference(inputs)
        feet = self.pipeline.action_to_command(action, fix_j0=True)
        try:
            return targets_from_reference(feet, env)
        except ValueError:
            positions = np.rint(np.asarray(NOMINAL)+np.asarray(SIGNS)*observation[6:18]/RADIANS_PER_TICK)
            adjusted, projections = project_near_reference_boundary(feet, positions, env.calibration.zero)
            self.projections += len(projections)
            return targets_from_reference(adjusted, env)
