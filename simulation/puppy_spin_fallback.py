"""Pure-spin fallback when the unused Puppy foot target is unreachable."""
import numpy as np

from simulation.build_model import NOMINAL
from simulation.geometry import RADIANS_PER_TICK
from simulation.puppy_turn_reference import PuppyTurnReference
from simulation.stock_gait import footspace_targets
from simulation.telemetry import SIGNS


class PuppySpinFallback(PuppyTurnReference):
    def _append_reference(self, obs):
        try:
            return super()._append_reference(obs)
        except ValueError:
            vx, vy, yaw = self.env.command
            if vx != 0. or vy != 0. or yaw == 0.:
                raise
            dt = self.env.frame_skip*self.env.model.opt.timestep
            ticks = np.asarray(footspace_targets((self.env.steps*dt*1.5) % 1., 0., 0., yaw,
                                                  self.env.calibration.zero))
            self.reference = np.clip(np.asarray(SIGNS)*(ticks-NOMINAL)*RADIANS_PER_TICK/
                                     self.env.action_scale, -1., 1.).astype(np.float32)
            return np.concatenate((obs, self.reference)).astype(np.float32), 0
