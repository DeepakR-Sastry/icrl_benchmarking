
import numpy as np
import torch
from torch import nn


class _Gaussian2(nn.Module):


    def __init__(self, i, o, h=8):
        super().__init__()
        self.E = nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.Mu = nn.Linear(h, o)
        self.LogStd = nn.Linear(h, o)

    def forward(self, x):
        x = self.E(x)
        return torch.tanh(self.Mu(x)), torch.clamp(self.LogStd(x), -20, 0.5).exp()


class ICLPPOPolicy:


    def __init__(self, observation_space, action_space, hidden=64):
        assert len(observation_space.shape) == 1 and len(action_space.shape) == 1
        self.net = nn.Sequential(
            nn.Linear(observation_space.shape[0], hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            _Gaussian2(hidden, action_space.shape[0]))

        for layer in (self.net[0], self.net[2]):
            nn.init.xavier_uniform_(layer.weight)
            layer.bias.data.fill_(0.01)

    def policy(self, obs):
        with torch.no_grad():
            mean, std = self.net(torch.tensor(np.array([obs]), dtype=torch.float32))
            return torch.distributions.Normal(mean, std).sample().view(-1).numpy()
