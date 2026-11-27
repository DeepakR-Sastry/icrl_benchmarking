from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
from gymnasium import spaces
from torch import nn

EPS = 1e-8


def mlp(in_dim, out_dim, hidden=(64, 64)):
    layers, last = [], in_dim
    for h in hidden:
        layers += [nn.Linear(last, h), nn.Tanh()]
        last = h
    layers.append(nn.Linear(last, out_dim))
    net = nn.Sequential(*layers)
    for layer in net:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    return net


def gaussian_log_likelihood(actions, mean, log_std):
    pre_sum = -0.5 * (((actions - mean) / (log_std.exp() + EPS)) ** 2
                      + 2 * log_std + np.log(2 * np.pi))
    return pre_sum.sum(dim=-1)


class ActorTwoCriticsRay(nn.Module):

    def __init__(self, observation_space, action_space):
        super().__init__()
        if not isinstance(action_space, spaces.Box):
            raise ValueError("PPOLagrangianRay supports Box (continuous) actions only")
        obs_dim = int(np.prod(observation_space.shape))
        action_dim = int(np.prod(action_space.shape))
        self.mean_net = mlp(obs_dim, action_dim)
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.5))
        self.reward_value_net = mlp(obs_dim, 1)
        self.cost_value_net = mlp(obs_dim, 1)

    def policy_parameters(self):
        return list(self.mean_net.parameters()) + [self.log_std]

    def value_parameters(self):
        return list(self.reward_value_net.parameters()) + list(self.cost_value_net.parameters())

    def mean(self, obs):
        return self.mean_net(obs.float())

    def sample(self, obs):
        mean = self.mean(obs)
        return mean + torch.randn_like(mean) * self.log_std.exp()

    def reward_value(self, obs):
        return self.reward_value_net(obs.float()).squeeze(-1)

    def cost_value(self, obs):
        return self.cost_value_net(obs.float()).squeeze(-1)


def gaussian_kl(mean0, log_std0, mean1, log_std1):
    var0, var1 = (2 * log_std0).exp(), (2 * log_std1).exp()
    pre_sum = 0.5 * (((mean1 - mean0) ** 2 + var0) / (var1 + EPS) - 1) + log_std1 - log_std0
    return pre_sum.sum(dim=-1).mean()


def gaussian_entropy(log_std):
    return (log_std + 0.5 * np.log(2 * np.pi * np.e)).sum(dim=-1)


def discount_cumsum(x, discount):
    out = np.zeros(len(x), dtype=np.float64)
    running = 0.0
    for t in reversed(range(len(x))):
        running = x[t] + discount * running
        out[t] = running
    return out


def path_targets(signal, predictions, last_value, gamma, lam):
    x = np.append(signal, last_value)
    v = np.append(predictions, last_value)
    deltas = x[:-1] + gamma * v[1:] - v[:-1]
    return discount_cumsum(deltas, gamma * lam), discount_cumsum(x, gamma)[:-1]


def step_cost(infos):
    for source in (infos.get("final_info", {}), infos):
        if "cost" in source and source["_cost"][0]:
            return float(source["cost"][0])
    raise KeyError('info["cost"] missing: wrap the env in CostWrapper')


def collect_epoch(net, envs, n_steps, gamma, lam, logp_from_other_draw):
    if envs.num_envs != 1:
        raise ValueError("PPOLagrangianRay runs one env copy, as his PPOLag")
    obs, _ = envs.reset()
    steps = {key: [] for key in ["observations", "actions", "log_probs", "means", "log_stds",
                                 "rewards", "costs", "reward_values", "cost_values"]}
    targets = {key: np.zeros(n_steps, dtype=np.float32) for key in
               ["reward_advantages", "reward_returns", "cost_advantages", "cost_returns"]}
    episodes = {key: [] for key in ["episode_returns", "episode_costs", "episode_lengths",
                                    "episode_discounted_costs"]}
    path_start = 0
    ep_ret, ep_cost, ep_dcost, ep_len, discount = 0.0, 0.0, 0.0, 0, 1.0

    for t in range(n_steps):
        with torch.no_grad():
            o = torch.as_tensor(obs, dtype=torch.float32)  # (1, obs_dim)
            if logp_from_other_draw:
                logged_action = net.sample(o)
                action = net.sample(o)
            else:
                action = net.sample(o)
                logged_action = action
            mean = net.mean(o)
            log_prob = gaussian_log_likelihood(logged_action, mean, net.log_std)
            reward_value, cost_value = net.reward_value(o), net.cost_value(o)

        space = envs.single_action_space
        env_action = np.clip(action.numpy(), space.low, space.high)
        new_obs, rewards, terminated, truncated, infos = envs.step(env_action)
        reward, cost = float(rewards[0]), step_cost(infos)
        for key, value in [("observations", obs[0]), ("actions", action[0].numpy()),
                           ("log_probs", log_prob.item()), ("means", mean[0].numpy()),
                           ("log_stds", net.log_std.detach().numpy().copy()),
                           ("rewards", reward), ("costs", cost),
                           ("reward_values", reward_value.item()),
                           ("cost_values", cost_value.item())]:
            steps[key].append(value)
        ep_ret += reward
        ep_cost += cost
        ep_dcost += discount * cost
        discount *= gamma
        ep_len += 1

        done = bool(terminated[0] or truncated[0])
        if done or t == n_steps - 1:
            if terminated[0] and not truncated[0]:
                last_reward_value, last_cost_value = 0.0, 0.0
            else:
                next_obs = infos["final_obs"][0] if done else new_obs[0]
                with torch.no_grad():
                    n = torch.as_tensor(next_obs, dtype=torch.float32).unsqueeze(0)
                    last_reward_value = net.reward_value(n).item()
                    last_cost_value = net.cost_value(n).item()
            path = slice(path_start, t + 1)
            for signal, values, last, adv_key, ret_key in [
                    ("rewards", "reward_values", last_reward_value, "reward_advantages", "reward_returns"),
                    ("costs", "cost_values", last_cost_value, "cost_advantages", "cost_returns")]:
                targets[adv_key][path], targets[ret_key][path] = path_targets(
                    np.array(steps[signal][path], dtype=np.float32),
                    np.array(steps[values][path], dtype=np.float32), last, gamma, lam)
            path_start = t + 1
            if done:
                episodes["episode_returns"].append(ep_ret)
                episodes["episode_costs"].append(ep_cost)
                episodes["episode_lengths"].append(ep_len)
                episodes["episode_discounted_costs"].append(ep_dcost)
            ep_ret, ep_cost, ep_dcost, ep_len, discount = 0.0, 0.0, 0.0, 0, 1.0
        obs = new_obs

    out = {key: np.array(steps[key], dtype=np.float32) for key in
           ["observations", "actions", "log_probs", "means", "log_stds"]}
    adv = targets["reward_advantages"]
    targets["reward_advantages"] = (adv - adv.mean()) / (adv.std() + EPS)
    targets["cost_advantages"] = targets["cost_advantages"] - targets["cost_advantages"].mean()
    out.update(targets)
    out.update({key: np.array(values, dtype=np.float64) for key, values in episodes.items()})
    out["average_cost"] = float(np.mean(steps["costs"]))  # cum_cost / steps (L318)
    return out


def update(net, penalty_param, pi_optimizer, value_optimizer, batch, clip_ratio,
           ent_coef, pi_iters, target_kl, kl_margin, vf_iters):
    t = lambda key: torch.as_tensor(batch[key], dtype=torch.float32)
    obs, actions = t("observations"), t("actions")
    adv, cost_adv = t("reward_advantages"), t("cost_advantages")
    old_log_probs, old_means, old_log_stds = t("log_probs"), t("means"), t("log_stds")
    reward_returns, cost_returns = t("reward_returns"), t("cost_returns")
    min_adv = torch.where(adv > 0, (1 + clip_ratio) * adv, (1 - clip_ratio) * adv)

    def policy_loss():
        mean = net.mean(obs)
        ratio = (gaussian_log_likelihood(actions, mean, net.log_std) - old_log_probs).exp()
        surr_adv = torch.minimum(ratio * adv, min_adv).mean()
        surr_cost = (ratio * cost_adv).mean()
        entropy = gaussian_entropy(net.log_std)
        penalty = torch.nn.functional.softplus(penalty_param)
        loss = -(surr_adv + ent_coef * entropy - penalty * surr_cost) / (1 + penalty)
        kl = gaussian_kl(mean, net.log_std, old_means, old_log_stds)
        return loss, kl, surr_cost, entropy

    def value_losses():
        return (((reward_returns - net.reward_value(obs)) ** 2).mean(),
                ((cost_returns - net.cost_value(obs)) ** 2).mean())

    with torch.no_grad():
        loss, _, surr_cost, entropy = policy_loss()
        v_loss, vc_loss = value_losses()
    stats = {"loss_pi": loss.item(), "surr_cost": surr_cost.item(), "loss_v": v_loss.item(),
             "loss_vc": vc_loss.item(), "entropy": entropy.item()}

    for i in range(pi_iters):
        loss, kl, _, _ = policy_loss()
        pi_optimizer.zero_grad()
        loss.backward()
        pi_optimizer.step()
        if kl.item() > kl_margin * target_kl:  # pre-step KL, (g)
            break
    stats.update({"pi_steps": i + 1, "kl": kl.item()})

    for _ in range(vf_iters):
        v_loss, vc_loss = value_losses()
        value_optimizer.zero_grad()
        (v_loss + vc_loss).backward()
        value_optimizer.step()
    return stats


class PenaltyRay:

    def __init__(self, initial_value, learning_rate, budget):
        p_init = float(np.log(max(np.exp(initial_value) - 1, 1e-8)))
        self.param = nn.Parameter(torch.tensor(p_init, dtype=torch.float32))
        self.budget = budget
        self.optimizer = torch.optim.Adam([self.param], lr=learning_rate, eps=1e-8)

    @property
    def value(self):
        return torch.nn.functional.softplus(self.param).item()

    def update(self, c):
        loss = -self.param * (c - self.budget)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


@dataclass
class PPOLagrangianRaySettings:
    n_steps: int = 4000              # steps_per_epoch (L129)
    gamma: float = 0.99              # discount_factor (reward and cost, L127)
    lam: float = 0.97                # gae_lambda (reward and cost, L128)
    clip_ratio: float = 0.2          # ppo_clip_param
    ent_coef: float = 0.0            # ppo_entropy_coef
    pi_lr: float = 5e-4              # PPOAgent pi_lr (hc.json's learning_rate is not passed)
    pi_iters: int = 80               # PPOAgent pi_iters
    kl_margin: float = 1.2           # PPOAgent kl_margin
    target_kl: float = 0.01          # L181
    vf_lr: float = 1e-3              # L187
    vf_iters: int = 80               # L214
    penalty_initial_value: float = 1.0   # penalty_init (L145)
    penalty_learning_rate: float = 0.05  # penalty_lr (L158)
    budget: float = 0.0              # his beta: per EPISODE, not per step as ours
    lambda_reads_reward: bool = False    # bug (8): λ's c = mean episode reward
    logp_from_other_draw: bool = False   # bug (9): stored log π from another draw
    seed: int = 0


class PPOLagrangianRay:


    def __init__(self, observation_space, action_space, settings=None):
        self.settings = settings or PPOLagrangianRaySettings()
        s = self.settings
        self.action_space = action_space

        np.random.seed(s.seed)
        torch.manual_seed(s.seed)
        self.net = ActorTwoCriticsRay(observation_space, action_space)
        self.penalty = PenaltyRay(s.penalty_initial_value, s.penalty_learning_rate, s.budget)
        self.pi_optimizer = torch.optim.Adam(self.net.policy_parameters() + [self.penalty.param],
                                             lr=s.pi_lr, eps=1e-8)
        self.value_optimizer = torch.optim.Adam(self.net.value_parameters(), lr=s.vf_lr, eps=1e-8)

    def train(self, envs, total_steps, callback=None):
        s = self.settings
        if not getattr(envs, "seeded", False):
            envs.reset(seed=s.seed)
            envs.seeded = True
        recent_returns = deque(maxlen=100)
        log, steps = [], 0
        while steps < total_steps:
            batch = collect_epoch(self.net, envs, s.n_steps, s.gamma, s.lam, s.logp_from_other_draw)
            steps += s.n_steps
            if len(batch["episode_returns"]) == 0:
                raise ValueError(f"no episode finished in an epoch of {s.n_steps} steps")
            episode_reward = float(batch["episode_returns"].mean())
            episode_cost = float(batch["episode_costs"].mean())
            penalty = self.penalty.value
            self.penalty.update(episode_reward if s.lambda_reads_reward else episode_cost)
            stats = update(self.net, self.penalty.param, self.pi_optimizer, self.value_optimizer,
                           batch, s.clip_ratio, s.ent_coef, s.pi_iters, s.target_kl,
                           s.kl_margin, s.vf_iters)
            recent_returns.extend(batch["episode_returns"].tolist())
            log.append({"steps": steps, "ep_rew_mean": float(np.mean(recent_returns)),
                        "average_cost": batch["average_cost"], "penalty": penalty,
                        "episode_reward": episode_reward, "episode_cost": episode_cost,
                        "episode_discounted_cost": float(batch["episode_discounted_costs"].mean()),
                        **stats})
            if callback is not None:
                callback(log[-1])
        return log

    def policy(self, obs):
        with torch.no_grad():
            o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            action = self.net.sample(o)[0].numpy()
        return np.clip(action, self.action_space.low, self.action_space.high)
