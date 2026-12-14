"""Simulation-only Puppy reference blended with a lateral foot trajectory."""
import numpy as np

from simulation.build_model import NOMINAL
from simulation.geometry import RADIANS_PER_TICK
from simulation.puppy_residual import PuppyResidual
from simulation.stock_gait import footspace_targets
from simulation.telemetry import SIGNS


class PuppyHybridReference(PuppyResidual):
    """Keep forward Puppy unchanged and introduce a phase reference laterally."""
    def _append_reference(self, obs):
        result, clipped = super()._append_reference(obs)
        vx, vy, yaw = self.env.command
        blend = min(1., abs(vy)/max(.03, abs(vx)+abs(vy)))
        if blend:
            dt = self.env.frame_skip*self.env.model.opt.timestep
            phase = (self.env.steps*dt*1.5) % 1.
            ticks = np.asarray(footspace_targets(phase, vx, vy, yaw, self.env.calibration.zero))
            stock = np.asarray(SIGNS)*(ticks-NOMINAL)*RADIANS_PER_TICK/self.env.action_scale
            stock = np.clip(stock, -1., 1.)
            self.reference = ((1.-blend)*self.reference+blend*stock).astype(np.float32)
            result[-12:] = self.reference
        return result, clipped
