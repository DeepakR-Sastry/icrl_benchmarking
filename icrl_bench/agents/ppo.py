from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
from gymnasium import spaces
from torch import nn
from torch.nn import functional as F
from torch.distributions import Categorical, Independent, Normal


class ActorCritic(nn.Module):


    def __init__(self, observation_space, action_space):
        super().__init__()
        obs_dim = int(np.prod(observation_space.shape))

        self.policy_body = nn.Sequential(
            nn.Flatten(),
            nn.Linear(obs_dim, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
        )
        self.value_body = nn.Sequential(
            nn.Flatten(),
            nn.Linear(obs_dim, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
        )
        self.value_head = nn.Linear(64, 1)

        self.discrete = isinstance(action_space, spaces.Discrete)
        if self.discrete:
            self.action_head = nn.Linear(64, int(action_space.n))  # logits
        else:
            action_dim = int(np.prod(action_space.shape))
            self.action_head = nn.Linear(64, action_dim)  # Gaussian mean
            self.log_std = nn.Parameter(torch.zeros(action_dim))


        for module, gain in [
            (self.policy_body, np.sqrt(2)),
            (self.value_body, np.sqrt(2)),
            (self.action_head, 0.01),
            (self.value_head, 1.0),
        ]:
            for layer in module.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(layer.weight, gain=gain)
                    nn.init.zeros_(layer.bias)

    def distribution(self, obs):
        out = self.action_head(self.policy_body(obs.float()))
        if self.discrete:
            return Categorical(logits=out)
        return Independent(Normal(out, self.log_std.exp()), 1)

    def value(self, obs):
        return self.value_head(self.value_body(obs.float())).squeeze(-1)


def compute_gae(rewards, values, episode_starts, last_value, last_done, gamma, gae_lambda):
    n_steps = len(rewards)
    advantages = np.zeros_like(rewards)
    last_gae_lam = 0.0
    for step in reversed(range(n_steps)):
        if step == n_steps - 1:
            next_non_terminal = 1.0 - last_done
            next_value = last_value
        else:
            next_non_terminal = 1.0 - episode_starts[step + 1]
            next_value = values[step + 1]
        delta = rewards[step] + gamma * next_value * next_non_terminal - values[step]
        last_gae_lam = delta + gamma * gae_lambda * next_non_terminal * last_gae_lam
        advantages[step] = last_gae_lam
    returns = advantages + values
    return advantages, returns


class RunningMeanStd:
    def __init__(self, shape=()):
        self.mean = np.zeros(shape, np.float64)
        self.var = np.ones(shape, np.float64)
        self.count = 1e-4

    def update(self, batch):
        batch_mean, batch_var, batch_count = np.mean(batch, axis=0), np.var(batch, axis=0), batch.shape[0]
        delta = batch_mean - self.mean
        total = self.count + batch_count
        self.mean = self.mean + delta * batch_count / total
        m_2 = self.var * self.count + batch_var * batch_count + np.square(delta) * self.count * batch_count / total
        self.var = m_2 / total
        self.count = total


class Normalizer:

    CLIP, EPSILON = 10.0, 1e-8

    def __init__(self, obs_shape, normalize_obs, normalize_reward, gamma):
        self.normalize_obs_on = normalize_obs
        self.normalize_reward_on = normalize_reward
        self.gamma = gamma
        self.obs_rms = RunningMeanStd(obs_shape)
        self.reward_rms = RunningMeanStd()

    def reset(self, n_envs):
        self.reward_return = np.zeros(n_envs)
        self.reward_rms.update(self.reward_return)

    def normalize_obs(self, obs, fresh=False):
        """fresh=True: with never-updated statistics (mean 0, var 1), as an
        unsynced copy of the normaliser would (Baert's quirk (P))."""
        if not self.normalize_obs_on:
            return obs
        mean, var = (0.0, 1.0) if fresh else (self.obs_rms.mean, self.obs_rms.var)
        return np.clip((obs - mean) / np.sqrt(var + self.EPSILON), -self.CLIP, self.CLIP)

    def unnormalize_obs(self, obs):
        if not self.normalize_obs_on:
            return obs
        return obs * np.sqrt(self.obs_rms.var + self.EPSILON) + self.obs_rms.mean

    def step(self, obs, rewards, dones):
        self.obs_rms.update(obs)
        obs = self.normalize_obs(obs)
        running_return = self.reward_return * self.gamma + rewards
        self.reward_rms.update(running_return)
        running_return[dones] = 0
        self.reward_return = running_return
        if self.normalize_reward_on:
            rewards = np.clip(rewards / np.sqrt(self.reward_rms.var + self.EPSILON), -self.CLIP, self.CLIP)
        return obs, rewards


def step_costs(infos, n_envs):
    """Each env copy's info["cost"] for this step. At an episode's last step
    (same-step autoreset) it sits in infos["final_info"]. Copy of
    ppo_lagrangian.step_costs, in float64: Baert subtracts his network's
    float64 cost from the reward at that precision."""
    costs = np.zeros(n_envs, dtype=np.float64)
    found = np.zeros(n_envs, dtype=bool)
    for source in (infos, infos.get("final_info", {})):
        if "cost" in source:
            mask = source["_cost"]
            costs[mask] = source["cost"][mask]
            found |= mask
    if not found.all():
        raise KeyError('info["cost"] missing: wrap each env copy in CostWrapper')
    return costs


def collect_rollout(net, normalizer, envs, obs, episode_starts, n_steps, gamma, gae_lambda,
                    subtract_cost=False, entropy_reward_beta=0.0):
    device = next(net.parameters()).device
    action_space = envs.single_action_space
    rollout = {key: [] for key in
               ["observations", "actions", "rewards", "episode_starts", "values", "log_probs"]}
    episode_returns = []

    for _ in range(n_steps):
        with torch.no_grad():
            obs_tensor = torch.as_tensor(obs, device=device)
            dist = net.distribution(obs_tensor)
            actions = dist.sample()
            values = net.value(obs_tensor)
            log_probs = dist.log_prob(actions)
        actions = actions.cpu().numpy()

        env_actions = actions
        if isinstance(action_space, spaces.Box):
            env_actions = np.clip(actions, action_space.low, action_space.high)
        new_obs, rewards, terminated, truncated, infos = envs.step(env_actions)
        dones = np.logical_or(terminated, truncated)
        if subtract_cost:  # Baert's VecNormalizeAndAddCost: before normalising
            rewards = rewards - step_costs(infos, envs.num_envs)
        new_obs, rewards = normalizer.step(new_obs, rewards, dones)
        if entropy_reward_beta:  # Baert's maximize_entropy: after the env wrappers
            rewards = rewards - entropy_reward_beta * log_probs.cpu().numpy()
        final = infos.get("final_info", {})
        if "episode" in final:
            episode_returns.extend(final["episode"]["r"][final["_episode"]].tolist())

        rollout["observations"].append(obs)
        rollout["actions"].append(actions)
        rollout["rewards"].append(rewards)
        rollout["episode_starts"].append(episode_starts)
        rollout["values"].append(values.cpu().numpy())
        rollout["log_probs"].append(log_probs.cpu().numpy())

        obs = new_obs
        episode_starts = dones.astype(np.float32)

    rollout = {key: np.stack(arrays) for key, arrays in rollout.items()}
    for key in ["rewards", "episode_starts", "values", "log_probs"]:
        rollout[key] = rollout[key].astype(np.float32)


    rollout["last_value"] = values.cpu().numpy()
    rollout["last_done"] = episode_starts
    rollout["advantages"], rollout["returns"] = compute_gae(
        rollout["rewards"], rollout["values"], rollout["episode_starts"],
        last_value=rollout["last_value"], last_done=rollout["last_done"],
        gamma=gamma, gae_lambda=gae_lambda,
    )
    rollout["episode_returns"] = np.array(episode_returns, dtype=np.float32)
    return rollout, obs, episode_starts


def apply_reward_hook(rollout, reward_hook, normalizer, gamma, gae_lambda):
    observations = normalizer.unnormalize_obs(rollout["observations"])
    extra = reward_hook(observations, rollout["actions"])
    assert extra.shape == rollout["rewards"].shape
    rollout["rewards"] += extra  # in place: stays float32, as SB3's buffer
    rollout["advantages"], rollout["returns"] = compute_gae(
        rollout["rewards"], rollout["values"], rollout["episode_starts"],
        rollout["last_value"], rollout["last_done"], gamma, gae_lambda)


def ppo_update(net, optimizer, rollout, n_epochs, batch_size, clip_range,
               ent_coef, vf_coef, max_grad_norm, target_kl):
    device = next(net.parameters()).device
    n = rollout["rewards"].size
    data = {key: torch.as_tensor(rollout[key].reshape(n, *rollout[key].shape[2:]), device=device)
            for key in ["observations", "actions", "log_probs", "advantages", "returns"]}

    stats = {key: [] for key in
             ["policy_loss", "value_loss", "entropy_loss", "approx_kl", "clip_fraction"]}
    epochs_run = 0
    for _ in range(n_epochs):
        epoch_kls = []
        indices = torch.as_tensor(np.random.permutation(n), device=device)
        for start in range(0, n, batch_size):
            batch = {key: value[indices[start:start + batch_size]] for key, value in data.items()}

            dist = net.distribution(batch["observations"])
            log_prob = dist.log_prob(batch["actions"])
            values = net.value(batch["observations"])

            # Per-minibatch normalisation.
            advantages = batch["advantages"]
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            ratio = torch.exp(log_prob - batch["log_probs"])
            policy_loss_1 = advantages * ratio
            policy_loss_2 = advantages * torch.clamp(ratio, 1 - clip_range, 1 + clip_range)
            policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()

            value_loss = F.mse_loss(batch["returns"], values)
            entropy_loss = -dist.entropy().mean()
            loss = policy_loss + ent_coef * entropy_loss + vf_coef * value_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm)
            optimizer.step()


            approx_kl = torch.mean(batch["log_probs"] - log_prob).item()
            epoch_kls.append(approx_kl)
            stats["policy_loss"].append(policy_loss.item())
            stats["value_loss"].append(value_loss.item())
            stats["entropy_loss"].append(entropy_loss.item())
            stats["approx_kl"].append(approx_kl)
            stats["clip_fraction"].append(torch.mean((torch.abs(ratio - 1) > clip_range).float()).item())

        epochs_run += 1
        if target_kl is not None and np.mean(epoch_kls) > 1.5 * target_kl:
            break

    stats = {key: float(np.mean(values)) for key, values in stats.items()}
    stats["epochs"] = epochs_run
    return stats


@dataclass
class PPOSettings:
    learning_rate: float = 3e-4
    n_steps: int = 2048  # per env copy, per rollout
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = None
    normalize_obs: bool = False
    normalize_reward: bool = False
    # Baert's MCE-ICRL agent (docs/decisions.md 2026-12-06, MCE-ICRL design 1):
    # reward - info["cost"] - entropy_reward_beta * log pi(a|s).
    subtract_cost: bool = False
    entropy_reward_beta: float = 0.0
    seed: int = 0
    device: str = "cpu"


class PPO:

    def __init__(self, observation_space, action_space, settings=None):
        self.settings = settings or PPOSettings()
        self.observation_space = observation_space
        self.action_space = action_space
        self._build_networks()
        self.normalizer = Normalizer(observation_space.shape, self.settings.normalize_obs,
                                     self.settings.normalize_reward, self.settings.gamma)

    def _build_networks(self):
        np.random.seed(self.settings.seed)
        torch.manual_seed(self.settings.seed)
        self.net = ActorCritic(self.observation_space, self.action_space).to(self.settings.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.settings.learning_rate, eps=1e-5)

    def reset_networks(self):
        """A fresh agent that keeps the normaliser: re-seed and rebuild the
        network and optimiser exactly as the constructor does. Baert's loop
        builds a second agent with the same seed on the same normalising env
        (docs/decisions.md 2026-12-06, MCE-ICRL design 2b); only
        run_mce_icrl calls this."""
        self._build_networks()

    def train(self, envs, total_steps, callback=None, reward_hook=None):
        s = self.settings
        seeded = getattr(envs, "seeded", False)
        obs, _ = envs.reset(seed=None if seeded else s.seed)
        envs.seeded = True
        self.normalizer.reset(envs.num_envs)
        obs = self.normalizer.normalize_obs(obs)
        episode_starts = np.zeros(envs.num_envs, dtype=np.float32)
        recent_returns = deque(maxlen=100)  # SB3's ep_info_buffer
        log = []
        steps = 0
        while steps < total_steps:
            rollout, obs, episode_starts = collect_rollout(
                self.net, self.normalizer, envs, obs, episode_starts, s.n_steps, s.gamma, s.gae_lambda,
                s.subtract_cost, s.entropy_reward_beta)
            steps += s.n_steps * envs.num_envs
            if reward_hook is not None:
                apply_reward_hook(rollout, reward_hook, self.normalizer, s.gamma, s.gae_lambda)
            stats = ppo_update(
                self.net, self.optimizer, rollout, s.n_epochs, s.batch_size, s.clip_range,
                s.ent_coef, s.vf_coef, s.max_grad_norm, s.target_kl)
            recent_returns.extend(rollout["episode_returns"].tolist())
            ep_rew_mean = float(np.mean(recent_returns)) if recent_returns else float("nan")
            log.append({"steps": steps, "ep_rew_mean": ep_rew_mean, **stats})
            if callback is not None:
                callback(log[-1])
        return log

    def policy(self, obs, fresh_statistics=False):
        """fresh_statistics=True: normalise obs with mean 0 / var 1 instead of
        the running statistics (Baert's quirk (P): his warmup episodes are
        played in an env whose normaliser was never synced)."""
        obs = self.normalizer.normalize_obs(obs, fresh=fresh_statistics)
        with torch.no_grad():
            obs_tensor = torch.as_tensor(obs, device=self.settings.device).unsqueeze(0)
            action = self.net.distribution(obs_tensor).sample()[0].cpu().numpy()
        if isinstance(self.action_space, spaces.Box):
            return np.clip(action, self.action_space.low, self.action_space.high)
        return int(action)
