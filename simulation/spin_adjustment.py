"""Training wrapper for a bounded, command-gated rotation correction."""
import gymnasium as gym
import numpy as np


def spin_weight(command):
    vx, vy, yaw = np.asarray(command, dtype=float)
    return abs(yaw)/(abs(yaw)+4.*float(np.hypot(vx, vy))+1e-12)


class SpinAdjustment(gym.Wrapper):
    """Keep a frozen baseline and train only a gated normalized correction."""
    def __init__(self, env, baseline, *, correction_scale=.3):
        super().__init__(env)
        if not 0. < correction_scale <= 1.:
            raise ValueError('invalid correction scale')
        self.baseline = baseline
        self.correction_scale = float(correction_scale)
        self.observation = None

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.observation = observation
        return observation, info

    def step(self, action):
        correction = np.asarray(action, dtype=np.float32)
        if correction.shape != (12,) or not np.isfinite(correction).all():
            raise ValueError('expected 12 finite correction actions')
        baseline = np.asarray(self.baseline.predict(self.observation, deterministic=True)[0], dtype=np.float32)
        weight = spin_weight(self.observation[42:45])
        combined = np.clip(baseline + weight*self.correction_scale*np.clip(correction, -1., 1.), -1., 1.)
        observation, reward, terminated, truncated, info = self.env.step(combined)
        self.observation = observation
        info = dict(info, spin_correction_weight=weight)
        return observation, float(reward-.02*weight*np.mean(correction**2)), terminated, truncated, info
