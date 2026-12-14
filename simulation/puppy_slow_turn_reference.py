"""Experimental slow spin trajectory; other reference motions are unchanged."""
import numpy as np

from simulation.build_model import NOMINAL
from simulation.geometry import RADIANS_PER_TICK
from simulation.puppy_hybrid_reference import PuppyHybridReference
from simulation.stock_gait import footspace_targets
from simulation.telemetry import SIGNS


class PuppySlowTurnReference(PuppyHybridReference):
    def _append_reference(self, obs):
        result, clipped = super()._append_reference(obs)
        vx, vy, yaw = self.env.command
        speed = float(np.hypot(vx, vy))
        weight = abs(yaw)/(abs(yaw)+4.*speed+1e-12)
        if weight:
            dt = self.env.frame_skip*self.env.model.opt.timestep
            phase = (self.env.steps*dt) % 1.
            ticks = np.asarray(footspace_targets(phase, 0., 0., yaw, self.env.calibration.zero))
            spin = np.asarray(SIGNS)*(ticks-NOMINAL)*RADIANS_PER_TICK/self.env.action_scale
            self.reference = ((1.-weight)*self.reference+weight*np.clip(spin, -1., 1.)).astype(np.float32)
            result[-12:] = self.reference
        return result, clipped
