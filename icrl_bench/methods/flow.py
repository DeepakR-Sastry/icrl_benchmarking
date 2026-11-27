
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class FlowSettings:
    hidden: int = 64
    n_blocks: int = 5
    learning_rate: float = 5e-4
    batch_size: int = 64
    normalize_inputs: bool = False


class ActNorm(nn.Module):


    def __init__(self, dim):
        super().__init__()
        self.mu = nn.Parameter(torch.zeros(dim))
        self.log_sigma = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        return x * torch.exp(self.log_sigma) + self.mu, torch.sum(self.log_sigma)


class InvertibleLinear(nn.Module):


    def __init__(self, dim):
        super().__init__()
        self.dim = dim

        w, _ = torch.linalg.qr(torch.randn(dim, dim))
        p, lower, upper = torch.linalg.lu(w)
        self.register_buffer("P", p)
        self.L = nn.Parameter(lower.clone())
        self.S = nn.Parameter(torch.diag(upper).clone())
        self.U = nn.Parameter(torch.triu(upper, diagonal=1).clone())

    def forward(self, x):
        lower = torch.tril(self.L, diagonal=-1) + torch.eye(self.dim)
        upper = torch.triu(self.U, diagonal=1)
        z = x @ self.P @ lower @ (upper + torch.diag(self.S))
        return z, torch.sum(torch.log(torch.abs(self.S)))


class Coupling(nn.Module):


    def __init__(self, dim, hidden, mask):
        super().__init__()
        self.register_buffer("mask", mask)
        self.scale_net = nn.Sequential(
            nn.Linear(dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, dim))
        self.translate_net = nn.Sequential(
            nn.Linear(dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, dim))

    def forward(self, x):
        masked_x = x * self.mask
        log_s = self.scale_net(masked_x) * (1 - self.mask)
        t = self.translate_net(masked_x) * (1 - self.mask)
        return x * torch.exp(log_s) + t, log_s.sum(-1, keepdim=True)


class Flow(nn.Module):


    def __init__(self, data, settings=None):
        super().__init__()
        self.settings = settings or FlowSettings()
        s = self.settings
        data = torch.as_tensor(np.asarray(data), dtype=torch.float32)
        assert data.ndim == 2, data.shape
        dim = data.shape[1]
        mask = torch.arange(dim) % 2
        layers = []
        for _ in range(s.n_blocks):
            layers += [ActNorm(dim), InvertibleLinear(dim), Coupling(dim, s.hidden, mask)]
            mask = 1 - mask
        self.layers = nn.ModuleList(layers)
        self.register_buffer("data_min", torch.min(data, dim=0).values)
        self.register_buffer("data_max", torch.max(data, dim=0).values)
        self.loader = torch.utils.data.DataLoader(data, batch_size=s.batch_size, shuffle=True)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=s.learning_rate)

    def log_probs(self, x):
        x = torch.as_tensor(x, dtype=torch.float32)
        if self.settings.normalize_inputs:
            x = (x - self.data_min) / (self.data_max - self.data_min) * 2 - 1.0
        log_det = torch.zeros(x.shape[0], 1)
        for layer in self.layers:
            x, layer_log_det = layer(x)
            log_det = log_det + layer_log_det
        log_normal = (-0.5 * x.pow(2) - 0.5 * math.log(2 * math.pi)).sum(-1, keepdim=True)
        return log_normal + log_det

    def train_epoch(self):
        nlls = []
        for batch in self.loader:
            self.optimizer.zero_grad()
            nll = -self.log_probs(batch).mean()
            nll.backward()
            self.optimizer.step()
            nlls.append(nll.item())
        return {"avg_nll": float(np.mean(nlls)), "std_nll": float(np.std(nlls))}
