"""MLCI: Maximum Likelihood Constraint Inference (Scobee & Sastry, ICLR 2020).

Port of his MATLAB code (OpenReview supplementary; hashes and every
paper-vs-code difference in `docs/methods.md` §6). Works on a known
`TabularModel`; no agent, no env steps.

Constraints are augmented indices (paper eq. 1, his `MDP.m` L70-78),
0-based (his numbers minus 1), laid out as
[features 0..F-1, cells F..F+S-1, actions F+S..F+S+A-1].
"""

import dataclasses
from collections import Counter

import numpy as np

from icrl_bench.core.types import TabularModel


def apply_constraints(model: TabularModel, constraints) -> TabularModel:
    """A copy of `model` with every move a constraint forbids deleted
    (its row of `transitions` set to 0), as his copy constructor
    `GridMDP(old, constraints, true)` (`GridMDP.m` L10-58, L203-227).
    Rewards and features are unchanged."""
    n_states, n_actions, n_features = model.features.shape
    transitions = np.array(model.transitions, dtype=float)  # a new array
    for index in constraints:
        if index < n_features:                    # feature: pairs where it == 1
            states, actions = np.nonzero(model.features[:, :, index] == 1)
            transitions[states, actions, :] = 0.0  # his `== 1`: difference (F)
        elif index < n_features + n_states:       # cell: every move out of it
            transitions[index - n_features, :, :] = 0.0
        elif index < n_features + n_states + n_actions:  # action: everywhere
            transitions[:, index - n_features - n_states, :] = 0.0
        else:
            raise ValueError(f"constraint {index} is outside the "
                             f"{n_features + n_states + n_actions} augmented indices")
    return dataclasses.replace(model, transitions=transitions)


def augmented_indicators(model: TabularModel) -> np.ndarray:
    """(S, A, K) table: True where the pair (s, a) turns on augmented index k
    = [its features > 0, cell s, action a] (paper eq. 1, his `MDP.m` L70-78)."""
    n_states, n_actions, n_features = model.features.shape
    indicators = np.zeros((n_states, n_actions, n_features + n_states + n_actions), bool)
    indicators[:, :, :n_features] = model.features > 0
    indicators[np.arange(n_states), :, n_features + np.arange(n_states)] = True
    indicators[:, np.arange(n_actions), n_features + n_states + np.arange(n_actions)] = True
    return indicators


def backward_pass(model: TabularModel, horizon: int):
    """His `BackwardPass.m`: the MaxEnt partition function and policy.

    Returns `Z` (S, T): Z[s, t] = sum of e^(reward) over every path from s
    at step t that reaches the goal by step T (his `Z_s`), and `policy`
    (S, A, T): policy[s, a, t] = pi(a | s, t) (his
    `local_action_probabilities`). Steps 0-based (his t minus 1).
    His discount factor is not ported: 1 in all his runs (difference (E)).
    """
    transitions, rewards = model.transitions, model.rewards
    n_states, n_actions = rewards.shape
    goal, terminal = model.goal, model.terminal_action
    goal_value = np.exp(rewards[goal, terminal])

    Z = np.zeros((n_states, horizon))
    Z[goal, -1] = goal_value                      # only the goal counts at T (D)
    policy = np.zeros((n_states, n_actions, horizon))
    policy[:, terminal, -1] = 1.0                 # at T every cell stops

    exists = transitions != 0                     # his find(actions(s, a, :) ~= 0)
    for t in range(horizon - 2, -1, -1):
        # Z_a[s, a] = sum over s' of e^(r(s, a) + P(s'|s, a) * log Z(s', t+1)).
        # log 0 = -inf gives e^(-inf) = 0; the 0 * -inf = NaN of missing
        # moves is thrown away by np.where.
        with np.errstate(divide="ignore", invalid="ignore"):
            log_next = np.log(Z[:, t + 1])
            exponent = np.where(exists, rewards[:, :, None]
                                + transitions * log_next[None, None, :], -np.inf)
        Z_a = np.exp(exponent).sum(axis=2)
        Z[:, t] = Z_a.sum(axis=1)
        reachable = Z[:, t] > 0
        policy[reachable, :, t] = Z_a[reachable] / Z[reachable, t, None]
        policy[~reachable, :, t] = 1.0 / n_actions  # goal unreachable in time
        # the goal is trapping: it only takes the terminal action
        Z[goal, t] = goal_value
        policy[goal, :, t] = 0.0
        policy[goal, terminal, t] = 1.0
    return Z, policy


def forward_pass(model: TabularModel, policy: np.ndarray) -> np.ndarray:
    """His `ForwardPass.m`: (K, T) table, accrual[k, t] = share of all paths
    that have used augmented index k at least once by step t (his
    `feature_accrual_history`; Algorithm 2 reads the last column).
    `policy` (S, A, T) from `backward_pass`. Differences (A), (B) kept;
    (C) `infinite_horizon` not ported (off in all his runs); plot-only
    outputs (state visitation) not ported."""
    start = np.asarray(model.start_distribution, dtype=float)
    if abs(start.sum() - 1) > 1e-5:
        raise ValueError("start probabilities must sum to 1")
    transitions = np.asarray(model.transitions, dtype=float)
    indicators = augmented_indicators(model)
    n_states, horizon = policy.shape[0], policy.shape[2]
    n_indices = indicators.shape[2]

    visits = start.copy()                       # D[s]: share of paths at s now
    accrued = np.zeros((n_states, n_indices))   # A[s, k]: ... that already used k
    accrual = np.zeros((n_indices, horizon))
    for t in range(horizon - 1):
        if t > 0:
            accrual[:, t] = accrual[:, t - 1]   # running total (A)
        # first-time uses of k by (s, a): indicator * (D[s] - A[s, k])
        new = indicators * (visits[:, None, None] - accrued[:, None, :])  # (S, A, K)
        pi = policy[:, :, t]
        accrual[:, t] += np.einsum("sak,sa->k", new, pi)
        moves = pi[:, :, None] * transitions    # pi(a|s, t) P(s'|s, a)
        visits = np.einsum("s,sap->p", visits, moves)
        accrued = np.einsum("sak,sap->pk", accrued[:, None, :] + new, moves)
    # step T: every path still alive takes the terminal action (B)
    if horizon > 1:
        accrual[:, -1] = accrual[:, -2]
    terminal = indicators[:, model.terminal_action, :]
    accrual[:, -1] += (terminal * (visits[:, None] - accrued)).sum(axis=0)
    return accrual


def demo_paths(model: TabularModel, trajectories) -> list[tuple[np.ndarray, np.ndarray]]:
    """Demos in his format: (cells, actions) per demo, cells ending with the
    cell the last move leads to, actions ending with the terminal action
    (`decisions.md` 2026-12-05, MLCI design 2: a Trajectory never holds
    that last cell). A step the model can't produce is an error."""
    paths = []
    for trajectory in trajectories:
        if not trajectory.steps:
            raise ValueError("an empty demo has no last move to rebuild its end from")
        cells = [model.state_index(step.state) for step in trajectory.steps]
        actions = [model.action_index(step.action) for step in trajectory.steps]
        for s, a, s_next in zip(cells, actions, cells[1:]):
            if model.transitions[s, a, s_next] == 0:
                raise ValueError(f"the model can't move from {s} by {a} to {s_next}")
        successors = np.nonzero(model.transitions[cells[-1], actions[-1]])[0]
        if len(successors) != 1:
            raise ValueError(f"last move ({cells[-1]}, {actions[-1]}) has "
                             f"{len(successors)} successors; need exactly 1")
        cells.append(int(successors[0]))
        actions.append(model.terminal_action)
        paths.append((np.array(cells), np.array(actions)))
    return paths


def candidates(model: TabularModel, paths) -> np.ndarray:
    """His `FindUnaccruedFeatures.m`: augmented indices no demo turns on
    (every step, the terminal one included), in increasing order (his
    tie-breaking in Algorithm 2 depends on it). = paper eq. 8's D ∩ Ξ⁻ = ∅."""
    indicators = augmented_indicators(model)
    used = np.zeros(indicators.shape[2], bool)
    for cells, actions in paths:
        used |= indicators[cells, actions].any(axis=0)
    return np.nonzero(~used)[0]


def kl_divergence(model: TabularModel, Z: np.ndarray, paths) -> float:
    """His `CalculateKLDivergence.m` (+ `TrajectoryLikelihood.m`,
    `InferActionsFromStates.m`): KL(p || q) over the demos' cell sequences.
    p = share of demos with that cell sequence; q = e^(sum of its rewards,
    terminal step included) / Z(start, step 0) * P(start) (paper eq. 3).
    Actions re-derived from the cells as his: the first action with the
    highest P(s'|s, a), terminal last. `Z` from `backward_pass` on `model`.
    Deviation: any move the model lacks is an error (his errors only on a
    forbidden cell, via q = 0); never fires, demos never use a candidate."""
    counts = Counter(tuple(int(c) for c in cells) for cells, _ in paths)
    start = np.asarray(model.start_distribution, dtype=float)
    kl = 0.0
    for cells, count in counts.items():
        p = count / len(paths)
        actions = [int(np.argmax(model.transitions[s, :, s_next]))
                   for s, s_next in zip(cells, cells[1:])]
        for s, a, s_next in zip(cells, actions, cells[1:]):
            if model.transitions[s, a, s_next] == 0:
                raise ValueError(f"the model has no move from {s} to {s_next}")
        actions.append(model.terminal_action)
        path_reward = model.rewards[list(cells), actions].sum()
        q = np.exp(path_reward) / Z[cells[0], 0] * start[cells[0]]
        if not q > 0:
            raise ValueError("q must be > 0 for every demonstrated path")
        kl += p * np.log(p / q)
    return float(kl)


def augmented_indices(model: TabularModel, listed) -> np.ndarray:
    """An env's constraint list in env terms, {"features", "states",
    "actions"} (`decisions.md` 2026-12-05, MLCI design 4), as sorted
    augmented indices; cells and actions through the model's
    state_index / action_index."""
    n_states, _, n_features = model.features.shape
    indices = list(listed.get("features", []))
    indices += [n_features + model.state_index(s) for s in listed.get("states", [])]
    indices += [n_features + n_states + model.action_index(a) for a in listed.get("actions", [])]
    return np.array(sorted(indices), dtype=int)


def false_positive_rate(chosen, true_indices) -> float:
    """His `PlotFactorialAnalysisResults.m` L68-72: share of the chosen
    constraints whose augmented index is not on the true list; NaN when
    none were chosen (his 0/0)."""
    if len(chosen) == 0:
        return float("nan")
    true = {int(t) for t in true_indices}
    return sum(1 for k in chosen if k not in true) / len(chosen)
