"""Load the expert rollouts made with Baert et al.'s own code (commit
4ab36b7: `run.py ppo_lag_test` writes <load_dir>/files/eval/rollouts/<i>.pkl;
we regenerated them, docs/results.md "MCE-ICRL (Baert) — his expert piles")
as our Trajectories.

Each file is one episode, a dict: `observations` (T, obs_dim), `actions`
(T,) or (T, act_dim), `rewards` (1,) = the episode's total, `lengths`
(1,) = T. His recorder (`utils.ppo_lag.sample_from_agent`, Malik's) stores
the obs *after* `env.step(action)`: row t = (obs that action t produced,
action t); the last row's obs is the next episode's reset (vector-env
autoreset). Per-step rewards are not stored, so Step.reward is None.

pairing="his":  Step(obs row t, action t), t = 0..T-1 - as he reads them
                (quirk (H), docs/methods.md §7).
pairing="ours": Step(obs row t-1, action t), t = 1..T-1 - our convention,
                as load_malik_rollouts: the first action is dropped (the
                reset obs it was chosen on is not stored), the last obs is
                never used."""

import pickle
from pathlib import Path

from icrl_bench.core.types import Step, Trajectory

PAIRINGS = ("his", "ours")


def load_baert_rollouts(expert_path, n_rollouts, pairing):
    """Files 0 ... n_rollouts-1 as Trajectories, in file order, as his
    `utils.ppo_lag.load_expert_data` reads them: `expert_path` is his
    config's `expert_path` (e.g. expert/GW-v0), `n_rollouts` his
    `expert_rollouts`."""
    if pairing not in PAIRINGS:
        raise ValueError(f"pairing must be one of {PAIRINGS}, not {pairing!r}")
    trajectories = []
    for i in range(n_rollouts):
        with open(Path(expert_path) / "files/eval/rollouts" / f"{i}.pkl", "rb") as f:
            data = pickle.load(f)
        obs, actions = data["observations"], data["actions"]
        assert len(obs) == len(actions) == data["lengths"][0], f"{i}.pkl is not one whole episode"
        if pairing == "his":
            steps = [Step(obs[t], actions[t], None) for t in range(len(obs))]
        else:
            steps = [Step(obs[t - 1], actions[t], None) for t in range(1, len(obs))]
        trajectories.append(Trajectory(steps))
    return trajectories
