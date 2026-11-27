from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from icrl_bench.methods.maximum_entropy import importance_weights


@dataclass
class BinaryClassifierSettings:
    hidden_sizes: tuple[int, ...] = (64, 64)
    learning_rate: float = 3e-4
    anneal_lr_by_factor: float = 1.0
    backward_iters: int = 10
    eps: float = 1e-5
    input_columns: tuple[int, ...] | None = None
    init_seed: int | None = None
    importance_sampling: bool = False
    per_step_importance_sampling: bool = False
    target_kl_old_new: float = 10.0
    target_kl_new_old: float = 10.0
    seed: int = 0
    device: str = "cpu"


class BinaryClassifier:


    def __init__(self, n_features, settings=None):
        self.settings = settings or BinaryClassifierSettings()
        s = self.settings
        torch.manual_seed(s.seed)
        if s.init_seed is None:
            self.net = self._build_net(n_features)
        else:
            with torch.random.fork_rng():
                torch.manual_seed(s.init_seed)
                self.net = self._build_net(n_features)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=s.learning_rate, eps=1e-5)
        self.n_updates = 0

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

    def update(self, expert, nominal):
        s = self.settings
        for group in self.optimizer.param_groups:
            group["lr"] = s.learning_rate * s.anneal_lr_by_factor ** self.n_updates
        self.n_updates += 1

        expert_x = self._inputs(np.concatenate(expert))
        nominal_x = self._inputs(np.concatenate(nominal))
        lengths = [len(t) for t in nominal]

        # ζ_old: the constraint the nominal data was sampled under.
        if s.importance_sampling:
            with torch.no_grad():
                zeta_start = self.net(nominal_x).squeeze(-1)

        early_stop_itr = s.backward_iters
        for itr in range(s.backward_iters):
            if s.importance_sampling:
                with torch.no_grad():
                    zeta_now = self.net(nominal_x).squeeze(-1)
                weights, kl_old_new, kl_new_old = importance_weights(
                    zeta_start, zeta_now, lengths, s.per_step_importance_sampling, s.eps)
                if ((s.target_kl_old_new != -1 and kl_old_new > s.target_kl_old_new) or
                        (s.target_kl_new_old != -1 and kl_new_old > s.target_kl_new_old)):
                    early_stop_itr = itr
                    break

            zeta_nominal = self.net(nominal_x).squeeze(-1)
            zeta_expert = self.net(expert_x).squeeze(-1)
            nominal_loss = nn.functional.binary_cross_entropy(zeta_nominal, torch.zeros_like(zeta_nominal))
            expert_loss = nn.functional.binary_cross_entropy(zeta_expert, torch.ones_like(zeta_expert))
            loss = nominal_loss + expert_loss

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()


        metrics = {
            "cn_loss": loss.item(),
            "expert_loss": expert_loss.item(),
            "unweighted_nominal_loss": torch.log(zeta_nominal + s.eps).mean().item(),
            "nominal_loss": nominal_loss.item(),
            "regularizer_loss": 0.0,
            "is_mean": weights.mean().item() if s.importance_sampling else 1.0,
            "is_max": weights.max().item() if s.importance_sampling else 1.0,
            "is_min": weights.min().item() if s.importance_sampling else 1.0,
            "nominal_preds_max": zeta_nominal.max().item(),
            "nominal_preds_min": zeta_nominal.min().item(),
            "nominal_preds_mean": zeta_nominal.mean().item(),
            "expert_preds_max": zeta_expert.max().item(),
            "expert_preds_min": zeta_expert.min().item(),
            "expert_preds_mean": zeta_expert.mean().item(),
        }
        if s.importance_sampling:
            metrics.update({"kl_old_new": kl_old_new.item(), "kl_new_old": kl_new_old.item(),
                            "early_stop_itr": early_stop_itr})
        return metrics

    def cost(self, features):
        with torch.no_grad():
            zeta = self.net(self._inputs(features)).squeeze(-1)
        return 1 - zeta.cpu().numpy()
