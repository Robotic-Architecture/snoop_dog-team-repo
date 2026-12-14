"""Simulation-only residual learning around the original Puppy policy.

The original policy is frozen. The learner outputs bounded motor corrections;
its zero action exactly reproduces the reference motor target path in this
provisional simulator. This wrapper never connects to hardware.
"""
import copy

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch

from training.evaluate_puppy_reference import load_reference, state_from_observation, targets_from_reference


class PuppyTeacher:
    def __init__(self, repo, model):
        self.policy, self.initial_pipeline = load_reference(repo, model)
        self.pipeline = None
        self.reset()

    def reset(self):
        self.pipeline = copy.deepcopy(self.initial_pipeline)

    def reference(self, observation, command, env):
        inputs = self.pipeline.state_to_obs(state_from_observation(observation), top_commands=list(command))
        with torch.inference_mode():
            action = self.policy.act_inference(inputs)
        feet = self.pipeline.action_to_command(action, fix_j0=True)
        return targets_from_reference(feet, env)


class PuppyResidual(gym.Wrapper):
    def __init__(self, env, teacher, *, residual_scale=.2, command_mode='mixed', fixed_command=None):
        super().__init__(env)
        if env.task != 'trot' or not 0 < residual_scale <= 1:
            raise ValueError('requires trot and a positive residual scale')
        if command_mode not in ('forward', 'mixed'):
            raise ValueError('unknown command mode')
        self.teacher = teacher
        self.residual_scale = float(residual_scale)
        self.command_mode = command_mode
        self.fixed_command = None if fixed_command is None else np.asarray(fixed_command, dtype=float)
        if self.fixed_command is not None and (self.fixed_command.shape != (3,) or not np.isfinite(self.fixed_command).all()):
            raise ValueError('fixed command must be a finite 3-vector')
        self.action_space = spaces.Box(-1., 1., shape=(12,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(57,), dtype=np.float32)
        self.reference = np.zeros(12, dtype=np.float32)
        self.target_command = np.zeros(3)
        self.next_command_step = 0
        self.previous_residual = np.zeros(12)

    def choose_command(self):
        rng = self.env.np_random
        if self.fixed_command is not None:
            self.target_command[:] = self.fixed_command
        elif self.command_mode == 'forward':
            self.target_command[:] = [.1, 0., 0.]
        else:
            choice = rng.random()
            if choice < .4:
                self.target_command[:] = [.1, 0., 0.]
            elif choice < .7:
                self.target_command[:] = [.1, 0., rng.choice((-1., 1.))*rng.uniform(.05, .15)]
            elif choice < .95:
                self.target_command[:] = [0., rng.choice((-1., 1.))*rng.uniform(.02, .05), 0.]
            else:
                self.target_command[:] = [0., 0., 0.]
        self.next_command_step = self.env.steps+int(rng.integers(100, 161))

    def _append_reference(self, obs):
        reference, clipped = self.teacher.reference(obs, self.env.command, self.env)
        reference = np.asarray(reference, dtype=np.float32)
        if reference.shape != (12,) or not np.isfinite(reference).all():
            raise ValueError('invalid Puppy reference action')
        self.reference = reference
        return np.concatenate((obs, reference)).astype(np.float32), int(clipped)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.teacher.reset()
        self.previous_residual[:] = 0.
        self.choose_command()
        self.env.command[:] = self.target_command
        obs = obs.copy(); obs[42:45] = self.env.command
        obs, clipped = self._append_reference(obs)
        return obs, dict(info, teacher_clipped_motors=clipped, command=self.env.command.tolist())

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (12,) or not np.isfinite(action).all():
            raise ValueError('expected 12 finite residual actions')
        residual = np.clip(action, -1., 1.)
        motor_action = np.clip(self.reference+self.residual_scale*residual, -1., 1.)
        obs, reward, terminated, truncated, info = self.env.step(motor_action)
        # Penalize large/abrupt corrections while allowing the baseline to run.
        cost = .04*float(np.mean(residual**2))+.02*float(np.mean((residual-self.previous_residual)**2))
        self.previous_residual = residual.copy()
        if self.env.steps >= self.next_command_step:
            self.choose_command()
        dt = self.env.frame_skip*self.env.model.opt.timestep
        self.env.command[:] += np.clip(self.target_command-self.env.command,
                                       [-.3*dt, -.3*dt, -.8*dt], [.3*dt, .3*dt, .8*dt])
        obs = obs.copy(); obs[42:45] = self.env.command
        try:
            obs, clipped = self._append_reference(obs)
        except (ValueError, FloatingPointError) as exc:
            # A reference foot target can become unreachable during a fall or
            # extrapolation to a new command. End this episode explicitly;
            # do not kill the entire training or invent a motor target.
            fallback = np.concatenate((obs, self.reference)).astype(np.float32)
            info = dict(info, teacher_out_of_workspace=str(exc),
                        residual_cost=cost, command=self.env.command.tolist())
            return fallback, reward-cost-5., True, truncated, info
        info = dict(info, teacher_clipped_motors=clipped,
                    residual_cost=cost, command=self.env.command.tolist())
        return obs, reward-cost, terminated, truncated, info
