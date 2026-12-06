"""Maximum Causal Entropy ICRL (MCE-ICRL, Baert et al., arXiv 2305.02857v1):
the cost of a step is λ · φ(step), with learned features φ (an encoder,
pre-trained as an autoencoder) and learned weights λ ≥ 0.

Follows his official code (gitlab.ilabt.imec.be/mwbaert/maxcausalent-icrl,
commit 4ab36b7): mce_icrl/cost_network.py CostNetwork and
mce_icrl/state_action_autoencoder.py StateActionAutoencoder, with
use_sa_ae true and leaky_alpha 0 / cost_scale 1 (his configs; not ported).
Paper-vs-code differences and his quirks: docs/methods.md §7; the quirk
settings default to the intended behaviour (docs/decisions.md 2026-12-06,
MCE-ICRL design 4)."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def softplus_inverse(y):
    """His np.log(max(np.exp(y) - 1, 1e-8)) (cost_network.py L103)."""
    return float(np.log(max(np.exp(y) - 1.0, 1e-8)))


@dataclass
class MCEICRLSettings:
    """Defaults: his CostNetwork / train.py parser defaults. Per-env values
    live in configs."""
    feature_dims: int = 64            # his cn_feature_dims
    hidden_sizes: tuple[int, ...] = (64, 64)  # his cn_layers
    theta_init: float = 1.0           # λ's starting value (his cn_theta_initial_value)
    batch_size: int | None = 64       # his cn_batch_size (pre-training and update); None = full batch
    # Pre-training (his train_phi_on_rec): epochs, lr, lr factor per epoch.
    pretrain_epochs: int = 200        # his cn_phi_warmup_iters
    pretrain_lr: float = 3e-4         # his cn_lr_phi_rec
    pretrain_lr_decay: float = 1.0    # his anneal_cn_lr_phi_rec_by_factor
    # Quirk (G): epoch e's lr = pretrain_lr * decay**(horizon * e / epochs);
    # his horizon is the number of ICRL rounds. None = pretrain_epochs
    # (decay**e, the intended per-epoch decay).
    pretrain_decay_horizon: int | None = None
    # Backward step (his CostNetwork.train): passes per update, θ's lr
    # (fixed), the encoder's lr (times decay**k in the k-th update).
    backward_iters: int = 10          # his backward_iters
    theta_lr: float = 3e-4            # his cn_lr_theta
    encoder_lr: float = 3e-4          # his cn_lr_phi_fm
    encoder_lr_decay: float = 1.0     # his anneal_cn_lr_phi_fm_by_factor
    # Quirk (B): one shared shuffle of the first min(N_nominal, N_expert)
    # steps, nominal step i paired with expert step i. False = every step
    # of both piles, each shuffled on its own (docs/decisions.md
    # 2026-12-06, "the intended backward step").
    truncate_to_shorter_pile: bool = False
    # Quirk (C): his θ floor applies softplus⁻¹ twice (λ ≥ 0.541 when
    # theta_init is 1); False = no floor (softplus keeps λ > 0).
    lambda_floor_bug: bool = False
    # Bug (12): every run of his starts from the same encoder / decoder
    # weights; a .npz of them (from scripts/compare_baert_mce.py) loads
    # them over the built networks. None = weights from the run's seed.
    init_weights: str | None = None
    seed: int = 0
    device: str = "cpu"


def mlp(in_dim, out_dim, hidden_sizes):
    """SB3's create_mlp: Linear + ReLU per hidden layer, then Linear;
    PyTorch's default initialisation."""
    layers = []
    for size in hidden_sizes:
        layers += [nn.Linear(in_dim, size), nn.ReLU()]
        in_dim = size
    layers.append(nn.Linear(in_dim, out_dim))
    return layers


class MCEICRL:
    """cost(step) = λ · φ(step); φ ∈ (0, 1)^feature_dims, λ = softplus(θ)."""

    def __init__(self, n_features, settings=None):
        self.settings = settings or MCEICRLSettings()
        s = self.settings
        torch.manual_seed(s.seed)
        # His StateActionAutoencoder: encoder ends in a sigmoid, decoder in
        # a plain Linear; both use the same hidden sizes, in the same order.
        self.encoder = nn.Sequential(*mlp(n_features, s.feature_dims, s.hidden_sizes),
                                     nn.Sigmoid()).to(s.device)
        self.decoder = nn.Sequential(*mlp(s.feature_dims, n_features, s.hidden_sizes)).to(s.device)
        if s.init_weights is not None:
            saved = np.load(s.init_weights)
            for name, module in [("encoder", self.encoder), ("decoder", self.decoder)]:
                module.load_state_dict({k[len(name) + 1:]: torch.as_tensor(saved[k])
                                        for k in saved.files if k.startswith(name + ".")})
        theta_start = softplus_inverse(s.theta_init)
        self.theta = nn.Parameter(torch.full((s.feature_dims,), theta_start,
                                             dtype=torch.float64, device=s.device))
        # Quirk (C): his clamp value is softplus⁻¹ of the already-inverted
        # start (cost_network.py L106 and L200-201).
        self.theta_floor = softplus_inverse(theta_start) if s.lambda_floor_bug else None
        # His phi_rec_optimizer (eps 1e-5 "to avoid NaN in Adam").
        self.pretrain_optimizer = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.decoder.parameters()),
            lr=s.pretrain_lr, eps=1e-5)
        # His theta_optimizer (torch's default eps) and phi_fm_optimizer. His
        # phi_fm_optimizer also holds the decoder, which this loss never
        # reaches (its Adam steps are 0), so only the encoder is here.
        self.theta_optimizer = torch.optim.Adam([self.theta], lr=s.theta_lr)
        self.encoder_optimizer = torch.optim.Adam(self.encoder.parameters(),
                                                  lr=s.encoder_lr, eps=1e-5)
        self.n_updates = 0  # the k-th update is ICRL round k

    @property
    def lambdas(self):
        return F.softplus(self.theta)

    def _cost(self, x):
        """His CostNetwork.forward: φ(x) in float64, times softplus(θ)."""
        return self.encoder(x).double() @ self.lambdas

    def pretrain(self, trajectories):
        """His train_phi_on_rec: train encoder + decoder to rebuild their
        input (mean squared error), on every step of `trajectories` (one
        (steps, n_features) array each; his loop passes the warmup agent's
        episodes, then the expert's). Each epoch: one shuffle, minibatches
        of batch_size (the last one smaller), one Adam step each.
        Shuffles on torch's global stream exactly as his DataLoader does in
        his torch 1.5 (newer DataLoaders use a private generator). Returns the first and last
        epoch's final-batch loss (what he prints)."""
        s = self.settings
        x = torch.as_tensor(np.concatenate(trajectories).astype(np.float32), device=s.device)
        horizon = s.pretrain_epochs if s.pretrain_decay_horizon is None else s.pretrain_decay_horizon
        losses = []
        for epoch in range(s.pretrain_epochs):
            lr = s.pretrain_lr * s.pretrain_lr_decay ** (horizon * epoch / s.pretrain_epochs)
            for group in self.pretrain_optimizer.param_groups:
                group["lr"] = lr
            # His DataLoader, per epoch (torch 1.5 dataloader.py L332, then
            # sampler.py L107): one unused draw (its workers' base seed),
            # then the shuffle.
            torch.empty((), dtype=torch.int64).random_()
            order = torch.randperm(len(x))
            for start in range(0, len(x), s.batch_size):
                batch = x[order[start:start + s.batch_size]]
                loss = F.mse_loss(self.decoder(self.encoder(batch)), batch)
                self.pretrain_optimizer.zero_grad()
                loss.backward()
                self.pretrain_optimizer.step()
            losses.append(loss.item())
        return {"pretrain/first_epoch_loss": losses[0], "pretrain/last_epoch_loss": losses[-1]}

    def _batches(self, n_nominal, n_expert):
        """Index pairs (nominal, expert) for one pass, from NumPy's global
        stream (his `get` uses np.random.permutation)."""
        s = self.settings
        if s.batch_size is None:
            yield np.arange(n_nominal), np.arange(n_expert)
        elif s.truncate_to_shorter_pile:          # his get, quirk (B)
            size = min(n_nominal, n_expert)
            order = np.random.permutation(size)
            for start in range(0, size, s.batch_size):
                yield order[start:start + s.batch_size], order[start:start + s.batch_size]
        else:                                     # decisions.md 2026-12-06, option A
            n_batches = -(-min(n_nominal, n_expert) // s.batch_size)
            nominal_order = np.random.permutation(n_nominal)
            expert_order = np.random.permutation(n_expert)
            yield from zip(np.array_split(nominal_order, n_batches),
                           np.array_split(expert_order, n_batches))

    def update(self, expert, nominal):
        """His CostNetwork.train: backward_iters passes over minibatches; per
        batch the loss -(cost on nominal - cost on expert), averaged, and one
        Adam step on θ and on the encoder; then the θ floor if quirk (C).
        expert, nominal: one (steps, n_features) array per trajectory."""
        s = self.settings
        lr = s.encoder_lr * s.encoder_lr_decay ** self.n_updates
        for group in self.encoder_optimizer.param_groups:
            group["lr"] = lr
        to_tensor = lambda arrays: torch.as_tensor(
            np.concatenate(arrays).astype(np.float32), device=s.device)
        nominal_x, expert_x = to_tensor(nominal), to_tensor(expert)
        for _ in range(s.backward_iters):
            for nominal_idx, expert_idx in self._batches(len(nominal_x), len(expert_x)):
                nominal_cost = self._cost(nominal_x[nominal_idx])
                expert_cost = self._cost(expert_x[expert_idx])
                if len(nominal_idx) == len(expert_idx):   # his form, same numbers
                    loss = torch.mean(-(nominal_cost - expert_cost))
                else:
                    loss = -(nominal_cost.mean() - expert_cost.mean())
                self.theta_optimizer.zero_grad()
                self.encoder_optimizer.zero_grad()
                loss.backward()
                self.theta_optimizer.step()
                self.encoder_optimizer.step()
                if self.theta_floor is not None:
                    self.theta.data.clamp_(min=self.theta_floor)
        self.n_updates += 1
        lambdas = self.lambdas.detach()
        # His metric names; "theta" there means λ = softplus(θ).
        return {"backward/cn_loss": loss.item(), "backward/theta_min": lambdas.min().item(),
                "backward/theta_max": lambdas.max().item(), "backward/encoder_lr": lr}

    def cost(self, features):
        """Per-step cost ≥ 0 (unbounded; docs/decisions.md 2026-12-06,
        MCE-ICRL design 3b): features (steps, n_features) -> (steps,)."""
        x = torch.as_tensor(np.asarray(features, dtype=np.float32), device=self.settings.device)
        with torch.no_grad():
            return self._cost(x).cpu().numpy()
