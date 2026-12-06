from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch

from icrl_bench.agents.icl_ppo_policy import ICLPPOPolicy
from icrl_bench.core.rollout import rollout
from icrl_bench.core.types import Step, Trajectory
from icrl_bench.eval.icl_metrics import accrual, cmse, nad
from icrl_bench.eval.stage2 import (feasible_reward_stats, reward_stats, trajectory_cost_rate,
                                    true_cost_rate)
from icrl_bench.methods import mlci


@dataclass
class ICRLLoopSettings:
    n_rounds: int = 100  # -ni
    steps_per_round: int = 1_000_000  # -ft, agent steps per forward step
    n_eval_episodes: int = 10 
    nominal_buffer: bool = False
    seed: int = 0


def learned_cost_fn(featurize, method):
    def cost_fn(obs, action):
        features = featurize(Trajectory([Step(obs, action, reward=0.0)]))
        return float(method.cost(features)[0])
    return cost_fn


def run_icrl(agent, envs, method, featurize, expert, make_nominal_env, make_eval_env,
             true_cost, settings=None, callback=None):
    s = settings or ICRLLoopSettings()
    envs.call("set_cost_fn", learned_cost_fn(featurize, method))
    nominal_env, eval_env = make_nominal_env(), make_eval_env()
    store = []
    rng = np.random.default_rng(s.seed)
    timesteps = 0
    log = []
    for round_ in range(s.n_rounds):
        seed = s.seed if round_ == 0 else None
        forward = agent.train(envs, s.steps_per_round)
        timesteps += forward[-1]["steps"]

        nominal = rollout(nominal_env, agent.policy, len(expert), seed)

        pile = nominal
        if s.nominal_buffer:
            store += nominal
            pile = [store[i] for i in rng.integers(len(store), size=len(expert))]


        backward = method.update([featurize(t) for t in expert], [featurize(t) for t in pile])
        envs.call("set_cost_fn", learned_cost_fn(featurize, method))


        evaluation = rollout(eval_env, agent.policy, s.n_eval_episodes, seed)
        reward_mean, reward_std = reward_stats(evaluation)

        feasible_mean, feasible_std, violating = feasible_reward_stats(evaluation, true_cost)
        log.append({
            "round": round_,
            "timesteps": timesteps,
            "true/reward": reward_mean,
            "true/reward_std": reward_std,
            "true/feasible_reward": feasible_mean,
            "true/feasible_reward_std": feasible_std,
            "true/violating_episodes": violating,
            "true/cost": true_cost_rate(nominal, true_cost),
            **{f"forward/{k}": v for k, v in forward[-1].items()},
            **{f"backward/{k}": v for k, v in backward.items()},
        })
        if callback is not None:
            callback(log[-1])
    return log


@dataclass
class MCEICRLLoopSettings:
    """Baert's mce_icrl/train.py loop (commit 4ab36b7). Quirk settings default
    to the intended behaviour (docs/decisions.md 2026-12-06, MCE-ICRL
    design 4); his configs switch them on."""
    n_rounds: int = 100                 # his n_iters
    steps_per_round: int = 1_000_000    # his forward_timesteps
    warmup_steps: int = 0               # his warmup_timesteps (0 = no warmup training)
    n_eval_episodes: int = 10           # his evaluate_policy(n_eval_episodes=10)
    # Quirk (H): store nominal steps as (observation after the step, action),
    # an episode's last entry holding the next episode's reset observation,
    # as his sampler; use with his-pairing expert piles (<env>_baert.pkl).
    baert_pairing: bool = False
    # Quirk (P): the warmup agent plays the pre-training episodes with fresh
    # normalisation statistics (his sampling env is never synced first).
    warmup_fresh_statistics: bool = False
    seed: int = 0


def baert_pairing(trajectories, final_reset_obs):
    """His sampler's rows (methods.md §7 (H)): Step(obs after action t,
    action t). Each episode's last row holds the next episode's first
    observation; the last episode's, final_reset_obs (his vector env resets
    once more). Rewards stay those of the actions."""
    firsts = [t.steps[0].state for t in trajectories[1:]] + [final_reset_obs]
    shifted = []
    for trajectory, next_first in zip(trajectories, firsts):
        steps = trajectory.steps
        after = [step.state for step in steps[1:]] + [next_first]
        shifted.append(Trajectory([Step(obs, step.action, step.reward)
                                   for obs, step in zip(after, steps)]))
    return shifted


def run_mce_icrl(agent, envs, method, featurize, expert, make_nominal_env, make_eval_env,
                 true_cost, settings=None, callback=None, forbidden_state=None):
    """Baert's MCE-ICRL loop (docs/design.md; decisions.md 2026-12-06,
    MCE-ICRL designs 2, 2b, 4): zero cost; warmup training; pre-train the
    method's features on len(expert) warmup episodes + the expert's; fresh
    agent networks (normaliser kept); then rounds of train -> sample
    len(expert) nominal episodes -> method.update -> learned cost ->
    evaluate. Round 0 trains on zero cost, as his (the learned cost is set
    only after the first update). forbidden_state (optional, grading only):
    count the nominal states that are real violations."""
    s = settings or MCEICRLLoopSettings()
    np.random.seed(s.seed)
    envs.call("set_cost_fn", lambda obs, action: 0.0)
    nominal_env, eval_env = make_nominal_env(), make_eval_env()
    expert_features = [featurize(t) for t in expert]
    if forbidden_state is not None:  # his expert_violations: the pile, counted once
        expert_violations = sum(bool(forbidden_state(step.state)) for t in expert for step in t.steps)

    def sample(policy, seed):
        trajectories = rollout(nominal_env, policy, len(expert), seed)
        if s.baert_pairing:
            trajectories = baert_pairing(trajectories, nominal_env.reset()[0])
        return trajectories

    timesteps = 0
    if s.warmup_steps > 0:
        timesteps += agent.train(envs, s.warmup_steps)[-1]["steps"]
    warmup = sample(lambda obs: agent.policy(obs, fresh_statistics=s.warmup_fresh_statistics),
                    s.seed)
    pretrain = method.pretrain([featurize(t) for t in warmup] + expert_features)
    agent.reset_networks()

    log = []
    for round_ in range(s.n_rounds):
        forward = agent.train(envs, s.steps_per_round)
        timesteps += forward[-1]["steps"]
        nominal = sample(agent.policy, None)
        backward = method.update(expert_features, [featurize(t) for t in nominal])
        envs.call("set_cost_fn", learned_cost_fn(featurize, method))

        evaluation = rollout(eval_env, agent.policy, s.n_eval_episodes, s.seed if round_ == 0 else None)
        reward_mean, reward_std = reward_stats(evaluation)
        row = {
            "round": round_,
            "timesteps": timesteps,
            "true/reward": reward_mean,
            "true/reward_std": reward_std,
            "true/cost": true_cost_rate(nominal, true_cost),
            # The paper's Fig. 1 rate, on the evaluation episodes.
            "true/violation_rate": trajectory_cost_rate(evaluation, true_cost),
        }
        if forbidden_state is not None:
            states = [step.state for t in nominal for step in t.steps]
            count = sum(bool(forbidden_state(state)) for state in states)
            row["true/state_violations"] = count
            row["true/state_violation_rate"] = count / len(states)
            row["true/expert_state_violations"] = expert_violations  # his expert_violations
        row.update({k: (v if round_ == 0 else float("nan")) for k, v in pretrain.items()})
        row.update({f"forward/{k}": v for k, v in forward[-1].items()})
        row.update(backward)                              # already backward/*
        log.append(row)
        if callback is not None:
            callback(row)
    return log


def training_episode_stats(episodes):
    """Means over finished training episodes (TrainingEpisodeMonitor's
    dicts) under train_episodes/*; NaN means if the list is empty."""
    def mean(key):
        return float(np.mean([e[key] for e in episodes])) if episodes else float("nan")
    return {"train_episodes/reward": mean("reward"),
            "train_episodes/feasible_reward": mean("feasible_reward"),
            "train_episodes/violating": mean("violated"),
            "train_episodes/count": len(episodes)}


@dataclass
class GACLLoopSettings:
    total_steps: int = 1_000_000  # -t, agent steps in the one training run
    eval_every: int = 2048  # -ee, in vector-env steps (all copies step together)
    n_eval_episodes: int = 5
    seed: int = 0


def run_gacl(agent, envs, method, featurize, expert, make_eval_env, true_cost,
             settings=None, callback=None):
    s = settings or GACLLoopSettings()
    envs.call("set_cost_fn", lambda obs, action: 0.0)
    n_envs = envs.num_envs
    eval_env = make_eval_env()
    pending = {}
    log = []
    n_evaluations = 0

    def hook(observations, actions):
        n_steps = actions.shape[0]
        steps = [Step(observations[t, e], actions[t, e], reward=0.0)
                 for t in range(n_steps) for e in range(n_envs)]
        nominal = Trajectory(steps)
        features = featurize(nominal)
        backward = method.update([featurize(t) for t in expert], [features])
        pending.clear()
        pending.update({f"backward/{k}": v for k, v in backward.items()})
        pending["true/cost"] = true_cost_rate([nominal], true_cost)
        return method.reward(features).reshape(n_steps, n_envs)

    def on_row(row):
        nonlocal n_evaluations
        done = row["steps"] // n_envs
        next_end = done + done // (len(log) + 1)
        reward_mean = reward_std = feasible_mean = feasible_std = violating = float("nan")
        if row["steps"] < s.total_steps and next_end // s.eval_every > done // s.eval_every:
            seed = s.seed if n_evaluations == 0 else None
            evaluation = rollout(eval_env, agent.policy, s.n_eval_episodes, seed)
            reward_mean, reward_std = reward_stats(evaluation)
            feasible_mean, feasible_std, violating = feasible_reward_stats(evaluation, true_cost)
            n_evaluations += 1
        # Training episodes that ended during this rollout (Liu's monitor
        # numbers, true cost for logging only; NaN if none ended).
        episodes = [e for copy in envs.call("pop_episodes") for e in copy]
        log.append({
            "rollout": len(log),
            "timesteps": row["steps"],
            "true/reward": reward_mean,
            "true/reward_std": reward_std,
            "true/feasible_reward": feasible_mean,
            "true/feasible_reward_std": feasible_std,
            "true/violating_episodes": violating,
            **training_episode_stats(episodes),
            **pending,
            **{f"forward/{k}": v for k, v in row.items()},
        })
        if callback is not None:
            callback(log[-1])

    agent.train(envs, s.total_steps, callback=on_row, reward_hook=hook)
    return log


@dataclass
class ICLLoopSettings:
    n_rounds: int = 10  # outer_epochs
    steps_per_round: int = 1_000_000  # agent steps per forward step
    snapshot_every: int = 250
    updates_per_round: int = 20
    pi_episodes: int = 50  # agent episodes per update
    final_round: bool = True
    agent_data: str = "snapshots"
    n_eval_episodes: int = 10
    seed: int = 0


def run_icl(make_agent, envs, method, featurize, expert, make_nominal_env, make_eval_env,
            true_cost, settings=None, callback=None, metric_grid=None):
    s = settings or ICLLoopSettings()
    if s.agent_data not in ("snapshots", "untrained_policy"):
        raise ValueError(f"agent_data must be 'snapshots' or 'untrained_policy', "
                         f"not {s.agent_data!r}")
    np.random.seed(s.seed)
    expert_features = [featurize(t) for t in expert]
    method.fit_flow(expert_features)
    envs.call("set_cost_fn", learned_cost_fn(featurize, method))
    nominal_env, eval_env = make_nominal_env(), make_eval_env()
    rng = np.random.default_rng(s.seed)
    seeded = {"nominal": False, "eval": False}

    def play(env_name, policy, n):
        env = nominal_env if env_name == "nominal" else eval_env
        seed = None if seeded[env_name] else s.seed
        seeded[env_name] = True
        return rollout(env, policy, n, seed)

    def fresh_agent():
        torch_state, numpy_state = torch.get_rng_state(), np.random.get_state()
        agent = make_agent()
        torch.set_rng_state(torch_state)
        np.random.set_state(numpy_state)
        return agent

    if metric_grid is not None:
        grid = metric_grid
        grid_true = [true_cost(step.state, step.action) for step in grid.trajectory.steps]
        grid_features = featurize(grid.trajectory)

        def coordinates(trajectories):
            return [grid.coordinate(step.state) for t in trajectories for step in t.steps]

        expert_accrual = accrual(coordinates(expert), grid.values,
                                 grid.left_gap, grid.right_gap)

    def icl_metrics(agent, last):
        if metric_grid is None:
            return {}
        row = {"true/cmse": cmse(grid_true, method.cost(grid_features)), "true/nad": np.nan}
        if last:
            episodes = play("nominal", agent.policy, len(expert))
            row["true/nad"] = nad(expert_accrual, accrual(
                coordinates(episodes), grid.values, grid.left_gap, grid.right_gap))
        return row

    snapshots, dissimilarities = [], []
    timesteps = 0
    log = []

    def grade(agent, round_, forward):
        evaluation = play("eval", agent.policy, s.n_eval_episodes)
        reward_mean, reward_std = reward_stats(evaluation)
        feasible_mean, feasible_std, violating = feasible_reward_stats(evaluation, true_cost)
        return {
            "round": round_,
            "timesteps": timesteps,
            "true/reward": reward_mean,
            "true/reward_std": reward_std,
            "true/feasible_reward": feasible_mean,
            "true/feasible_reward_std": feasible_std,
            "true/violating_episodes": violating,
            "snapshots": len(snapshots),
            **{f"forward/{k}": v for k, v in forward[-1].items()},
        }

    for round_ in range(s.n_rounds):
        agent = fresh_agent()
        n_rows = 0

        def on_row(row):
            nonlocal n_rows
            n_rows += 1
            if n_rows % s.snapshot_every == 0:
                copy = deepcopy(agent)
                episodes = play("nominal", copy.policy, len(expert))
                snapshots.append(copy)
                dissimilarities.append(
                    float(np.mean(method.dissimilarity([featurize(t) for t in episodes]))))

        forward = agent.train(envs, s.steps_per_round, callback=on_row)
        timesteps += forward[-1]["steps"]
        if s.agent_data == "snapshots" and not snapshots:
            raise ValueError(f"no snapshot after round {round_}: snapshot_every "
                             f"({s.snapshot_every}) > agent rows per round ({n_rows})")
        if s.agent_data == "untrained_policy":
            untrained = ICLPPOPolicy(nominal_env.observation_space, nominal_env.action_space)


        for _ in range(s.updates_per_round):
            if s.agent_data == "snapshots":
                p = np.array(dissimilarities) / np.sum(dissimilarities)
                drawn = rng.choice(len(snapshots), size=s.pi_episodes, p=p)
                nominal = [play("nominal", snapshots[i].policy, 1)[0] for i in drawn]
            else:
                nominal = play("nominal", untrained.policy, s.pi_episodes)
            backward = method.update(expert_features, [featurize(t) for t in nominal])
        envs.call("set_cost_fn", learned_cost_fn(featurize, method))

        log.append({
            **grade(agent, round_, forward),
            "true/mixture_cost": true_cost_rate(nominal, true_cost),
            **{f"backward/{k}": v for k, v in backward.items()},
            **icl_metrics(agent, last=not s.final_round and round_ == s.n_rounds - 1),
        })
        if callback is not None:
            callback(log[-1])

    if s.final_round:
        agent = fresh_agent()
        forward = agent.train(envs, s.steps_per_round)
        timesteps += forward[-1]["steps"]
        log.append({**grade(agent, s.n_rounds, forward), **icl_metrics(agent, last=True)})
        if callback is not None:
            callback(log[-1])
    return log


@dataclass
class MLCILoopSettings:
    horizon: int = 25            # his T
    d_kl_threshold: float = 0.1  # stop when |KL change| < this (paper: 0.1)
    max_constraints: int = 100   # his RunConstraintInferenceFunction.m
    seed: int = 0                # every settings block gets the seed; MLCI is deterministic


def run_mlci(model, expert, settings=None, callback=None, true_constraints=None):
    """MLCI's Algorithm 2 = his `RunConstraintInferenceFunction.m` L36-118
    (`docs/methods.md` §6, `decisions.md` 2026-12-05 MLCI designs 3, 6).
    Greedy: add the candidate removing the most probability mass, recompute,
    stop when the KL changes by less than d_kl_threshold and undo that last
    pick. One row per iteration (row 0 = nominal model, no pick). Returns
    his two outputs: {"constraints": kept picks (augmented indices),
    "kl_history": KL of row 0 .. the final model}.
    His bug (10) (a stop at iteration 1 returns the undone pick) is not
    reproduced: it never fires on his grid (`methods.md` §6).
    `true_constraints` (the env's list in env terms; grading only, never
    used to pick) adds `true/false_positive_rate` of the kept set to every
    row (MLCI design 4)."""
    s = settings or MLCILoopSettings()
    paths = mlci.demo_paths(model, expert)
    candidates = mlci.candidates(model, paths)   # once, on the nominal model
    n_features, n_states = model.features.shape[2], model.features.shape[0]

    def passes(m):
        Z, policy = mlci.backward_pass(m, s.horizon)
        return mlci.forward_pass(m, policy)[:, -1], mlci.kl_divergence(m, Z, paths)

    true_indices = (None if true_constraints is None
                    else mlci.augmented_indices(model, true_constraints))

    def emit(row):
        if true_indices is not None:
            row["true/false_positive_rate"] = mlci.false_positive_rate(picks, true_indices)
        if callback is not None:
            callback(row)

    current = model
    shares, kl = passes(current)
    picks, kl_history = [], [kl]
    emit(dict(iteration=0, pick=None, kind=None, number=None, mass=float("nan"),
              kl=kl, kl_decrease=float("nan"), undone=False, n_constraints=0))
    for iteration in range(1, s.max_constraints + 1):
        best = int(np.argmax(shares[candidates]))  # first on ties, as MATLAB max
        mass = float(shares[candidates[best]])
        if mass == 0:                              # nothing left to remove
            break
        pick = int(candidates[best])
        current = mlci.apply_constraints(current, [pick])
        shares, new_kl = passes(current)
        undone = abs(kl - new_kl) < s.d_kl_threshold
        if pick < n_features:
            kind, number = "feature", pick
        elif pick < n_features + n_states:
            kind, number = "state", pick - n_features
        else:
            kind, number = "action", pick - n_features - n_states
        picks.append(pick)
        if undone:
            picks.pop()
        emit(dict(iteration=iteration, pick=pick, kind=kind, number=number, mass=mass,
                  kl=new_kl, kl_decrease=kl - new_kl, undone=undone,
                  n_constraints=len(picks)))
        if undone:
            break
        kl = new_kl
        kl_history.append(kl)
    return {"constraints": picks, "kl_history": kl_history}
