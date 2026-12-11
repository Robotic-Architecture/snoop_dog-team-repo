"""Privileged teacher inputs and feature extractor for provisional RMA."""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from simulation.snoop_env import SnoopEnv


class PrivilegedEnv(gym.Wrapper):
    """The four randomized simulation multipliers are teacher-only inputs."""
    def __init__(self, task='stand', **env_kwargs):
        super().__init__(SnoopEnv(task=task, randomize=True, **env_kwargs))
        self.observation_space=spaces.Dict({
            'observation':self.env.observation_space,
            'privileged':spaces.Box(.0,2.,shape=(4,),dtype=np.float32),
        })
        self.extrinsics=None

    def reset(self, *, seed=None, options=None):
        obs,info=self.env.reset(seed=seed,options=options)
        p=info['randomization']
        self.extrinsics=np.array([p['mass_scale'],p['friction_scale'],p['strength_scale'],p['gain_scale']],dtype=np.float32)
        return {'observation':obs,'privileged':self.extrinsics.copy()},info

    def step(self,action):
        obs,reward,terminated,truncated,info=self.env.step(action)
        return {'observation':obs,'privileged':self.extrinsics.copy()},reward,terminated,truncated,info


class TeacherFeatures(BaseFeaturesExtractor):
    def __init__(self, observation_space, latent_dim=16):
        super().__init__(observation_space, features_dim=45+latent_dim)
        self.privileged_encoder=nn.Sequential(nn.Linear(4,64),nn.Tanh(),nn.Linear(64,latent_dim))

    def forward(self, observations):
        return torch.cat((observations['observation'],self.privileged_encoder(observations['privileged'])),dim=-1)


class HistoryEncoder(nn.Module):
    def __init__(self, length=10, latent_dim=16):
        super().__init__();self.length=length
        self.network=nn.Sequential(nn.Linear(length*57,128),nn.Tanh(),nn.Linear(128,64),nn.Tanh(),nn.Linear(64,latent_dim))

    def forward(self,history):return self.network(history.flatten(start_dim=1))


class StudentActor(nn.Module):
    """Shares the trained teacher actor; history replaces privileged encoder."""
    def __init__(self, teacher_policy, history_encoder):
        super().__init__();self.history_encoder=history_encoder
        self.policy_net=teacher_policy.mlp_extractor.policy_net
        self.action_net=teacher_policy.action_net

    def forward(self, observation, history):
        features=torch.cat((observation,self.history_encoder(history)),dim=-1)
        return torch.clamp(self.action_net(self.policy_net(features)),-1.,1.)
