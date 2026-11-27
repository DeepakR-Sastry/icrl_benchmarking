from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from icrl_bench.methods.flow import Flow, FlowSettings


@dataclass
class ICLSettings:
    hidden: int = 64
    learning_rate: float = 5e-4
    discount: float = 1.0
    beta: float = 0.99
    alpha: float = 15.0
    updates_per_epoch: int = 20
    flow_epochs: int = 20
    flow_batch_size: int = 64
    normalize_flow_inputs: bool = False
    seed: int = 0


def _init_weights(module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        module.bias.data.fill_(0.01)


class ICL:

    def __init__(self, n_features, settings=None):
        self.settings = settings or ICLSettings()
        s = self.settings
        torch.manual_seed(s.seed)
        h = s.hidden
        self.net = nn.Sequential(nn.Linear(n_features, h), nn.ReLU(),
                                 nn.Linear(h, h), nn.ReLU(),
                                 nn.Linear(h, 1), nn.Sigmoid())
        self.net.apply(_init_weights)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=s.learning_rate)
        self.flow = None
        self.expert_nll = None  # (mean, std) of -log p over expert steps

    def fit_flow(self, expert):
        s = self.settings
        steps = np.concatenate(expert)
        self.flow = Flow(steps, FlowSettings(learning_rate=s.learning_rate,
                                             batch_size=s.flow_batch_size,
                                             normalize_inputs=s.normalize_flow_inputs))
        for _ in range(s.flow_epochs):
            metrics = self.flow.train_epoch()
        with torch.no_grad():
            nll = -self.flow.log_probs(steps)
        self.expert_nll = (nll.mean().item(), nll.std().item())
        return {**metrics, "expert_nll_mean": self.expert_nll[0],
                "expert_nll_std": self.expert_nll[1]}

    def dissimilarity(self, trajectories):
        threshold = self.expert_nll[0] + self.expert_nll[1]
        scores = []
        with torch.no_grad():
            for features in trajectories:
                nll = -self.flow.log_probs(features)
                scores.append((nll > threshold).float().mean().item())
        return np.array(scores)

    def _discounted_costs(self, trajectories):
        totals = []
        for features in trajectories:
            costs = self.net(torch.as_tensor(features, dtype=torch.float32)).squeeze(-1)
            discounts = torch.tensor([self.settings.discount ** t for t in range(len(costs))])
            totals.append((costs * discounts).sum())
        return torch.stack(totals)

    def update(self, expert, nominal):
        s = self.settings
        weights = torch.tensor(self.dissimilarity(nominal), dtype=torch.float32)
        weights = weights / weights.sum()
        with torch.no_grad():
            metrics = {
                "avg_agent_cost": self._discounted_costs(nominal).mean().item(),
                "expert_satisfaction": (self._discounted_costs(expert) < s.beta).float().mean().item(),
            }
        objective1s, objective2s = [], []
        for _ in range(s.updates_per_epoch):
            self.optimizer.zero_grad()
            objective1 = -(self._discounted_costs(nominal) * weights).sum()
            expert_costs = self._discounted_costs(expert)
            objective2 = ((expert_costs >= s.beta).float() * (expert_costs - s.beta)).mean()
            (objective1 + objective2 * s.alpha).backward()
            self.optimizer.step()
            objective1s.append(objective1.item())
            objective2s.append(objective2.item())
        metrics["avg_objective1"] = float(np.mean(objective1s))
        metrics["avg_objective2"] = float(np.mean(objective2s))
        return metrics

    def cost(self, features):
        with torch.no_grad():
            return self.net(torch.as_tensor(features, dtype=torch.float32)).squeeze(-1).numpy()
