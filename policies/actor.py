"""Provisional actor contract for offline ONNX tests; never use on hardware."""
import torch
from torch import nn

OBSERVATION_DIM = 45
ACTION_DIM = 12


class Actor(nn.Module):
    """Deterministic bounded actor, without normalization or learned weights."""
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(OBSERVATION_DIM, 256), nn.Tanh(),
            nn.Linear(256, 128), nn.Tanh(),
            nn.Linear(128, 64), nn.Tanh(),
            nn.Linear(64, ACTION_DIM), nn.Tanh(),
        )

    def forward(self, observation):
        return self.network(observation)
