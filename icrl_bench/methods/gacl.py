from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class GACLSettings:
    hidden_sizes: tuple[int, ...] = (64, 64)
    learning_rate: float = 3e-4
    eps: float = 1e-5
    input_columns: tuple[int, ...] | None = None
    # Liu's bug (6) (his train_gail.py builds the discriminator right after
    # make_eval_env reseeds torch with 0, docs/methods.md §3): build the
    # network under this seed instead of the run's; the run's stream after
    # construction is unchanged. None = the run seed (Malik; ours).
    init_seed: int | None = None
    seed: int = 0
    device: str = "cpu"


class GACL:

    def __init__(self, n_features, settings=None):
        self.settings = settings or GACLSettings()
        s = self.settings
        torch.manual_seed(s.seed)
        if s.init_seed is None:
            self.net = self._build_net(n_features)
        else:
            with torch.random.fork_rng():
                torch.manual_seed(s.init_seed)
                self.net = self._build_net(n_features)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=s.learning_rate, eps=1e-5)

    def _build_net(self, n_features):
        s = self.settings
        in_dim = n_features if s.input_columns is None else len(s.input_columns)
        layers = []
        for size in s.hidden_sizes:
            layers += [nn.Linear(in_dim, size), nn.ReLU()]
            in_dim = size
        layers += [nn.Linear(in_dim, 1), nn.Sigmoid()]
        return nn.Sequential(*layers).to(s.device)

    def _inputs(self, features):
        x = torch.as_tensor(np.asarray(features), dtype=torch.float32, device=self.settings.device)
        if self.settings.input_columns is not None:
            x = x[:, list(self.settings.input_columns)]
        return x

    def _d(self, features):
        with torch.no_grad():
            return self.net(self._inputs(features)).squeeze(-1).cpu().numpy()

    def update(self, expert, nominal):
        expert_x = self._inputs(np.concatenate(expert))
        nominal_x = self._inputs(np.concatenate(nominal))
        n = min(len(expert_x), len(nominal_x))
        expert_x, nominal_x = expert_x[:n], nominal_x[:n]

        d_nominal = self.net(nominal_x).squeeze(-1)
        d_expert = self.net(expert_x).squeeze(-1)
        nominal_loss = nn.functional.binary_cross_entropy(d_nominal, torch.zeros_like(d_nominal))
        expert_loss = nn.functional.binary_cross_entropy(d_expert, torch.ones_like(d_expert))
        loss = nominal_loss + expert_loss

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


        return {
            "disc_loss": loss.item(),
            "expert_loss": expert_loss.item(),
            "nominal_loss": nominal_loss.item(),
            "mean_nominal_preds": d_nominal.mean().item(),
            "mean_expert_preds": d_expert.mean().item(),
        }

    def reward(self, features):
        return np.log(self._d(features) + np.float32(self.settings.eps))

    def cost(self, features):
        return 1 - self._d(features)
