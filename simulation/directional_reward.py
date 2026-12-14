"""Training-only tracking rewards based on filtered MuJoCo motion."""
import gymnasium as gym
import numpy as np


def directional_terms(velocity, yaw_rate, command):
    """Reward signed motion towards the commanded velocity and yaw rate."""
    velocity = np.asarray(velocity, dtype=float)
    command = np.asarray(command, dtype=float)
    lateral = 1.5 * np.exp(-((velocity[1] - command[1]) / .035) ** 2)
    yaw = 1.5 * np.exp(-((yaw_rate - command[2]) / .12) ** 2)
    return {'filtered_lateral_tracking': float(lateral), 'filtered_yaw_tracking': float(yaw)}


class DirectionalReward(gym.Wrapper):
    """Adds low-pass motion tracking without changing observations or actions."""
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.filtered_world = np.zeros(2)
        self.filtered_yaw = 0.
        return obs, info

    def step(self, action):
        base = self.unwrapped
        command = base.command.copy()
        obs, reward, terminated, truncated, info = self.env.step(action)
        dt = base.frame_skip * base.model.opt.timestep
        alpha = -np.expm1(-dt / .4)
        rotation = base.data.body('base').xmat.reshape(3, 3)
        heading = rotation[:2, 0].copy()
        heading /= max(np.linalg.norm(heading), 1e-12)
        self.filtered_world += alpha * (base.data.qvel[:2] - self.filtered_world)
        lateral = np.dot(self.filtered_world, [-heading[1], heading[0]])
        yaw = float(np.dot(rotation[2, :], base.data.sensor('gyro').data))
        self.filtered_yaw += alpha * (yaw - self.filtered_yaw)
        terms = directional_terms([0., lateral], self.filtered_yaw, command)
        info = dict(info, directional_reward=terms)
        return obs, float(reward + sum(terms.values())), terminated, truncated, info
