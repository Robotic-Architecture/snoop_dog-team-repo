"""Untrained RMA-style network components, simulation/offline only.

These are architecture building blocks, not an implemented RMA trainer.
"""
import torch
from torch import nn

from .actor import ACTION_DIM, OBSERVATION_DIM


class HistoryBuffer:
    """Fixed-length sensor/action history, reset explicitly per episode."""
    def __init__(self, length=10):
        if length <= 0: raise ValueError('length must be positive')
        self.length = length
        self.data = torch.zeros(length, OBSERVATION_DIM+ACTION_DIM, dtype=torch.float32)
        self.valid = 0

    def reset(self):
        self.data.zero_(); self.valid = 0

    def append(self, observation, action):
        obs = torch.as_tensor(observation, dtype=torch.float32)
        act = torch.as_tensor(action, dtype=torch.float32)
        if obs.shape != (OBSERVATION_DIM,) or act.shape != (ACTION_DIM,):
            raise ValueError('invalid history sample shape')
        if not torch.isfinite(obs).all() or not torch.isfinite(act).all():
            raise ValueError('history samples must be finite')
        self.data = torch.cat((self.data[1:], torch.cat((obs,act)).unsqueeze(0)), dim=0)
        self.valid = min(self.length, self.valid+1)


class AdaptationActor(nn.Module):
    def __init__(self, history_length=10, latent_dim=16):
        super().__init__()
        self.history_length = history_length
        self.encoder = nn.Sequential(nn.Linear(history_length*(OBSERVATION_DIM+ACTION_DIM),128),
                                     nn.Tanh(), nn.Linear(128,64),nn.Tanh(),nn.Linear(64,latent_dim))
        self.actor = nn.Sequential(nn.Linear(OBSERVATION_DIM+latent_dim,256),nn.Tanh(),
                                   nn.Linear(256,128),nn.Tanh(),nn.Linear(128,64),nn.Tanh(),
                                   nn.Linear(64,ACTION_DIM),nn.Tanh())

    def forward(self, observation, history):
        latent=self.encoder(history.flatten(start_dim=1))
        return self.actor(torch.cat((observation,latent),dim=-1))
