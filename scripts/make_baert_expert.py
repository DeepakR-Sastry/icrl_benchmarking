"""Converts the expert rollouts made with Baert's own code (his README
commands, run from ~/refs/baert_runs: docs/results.md "MCE-ICRL (Baert) —
his expert piles") into two pile files per env, so configs point at them
like any other pile. As many rollouts as his MCE-ICRL config reads
(expert_rollouts):

gw  = expert/GW-v0,                  50 rollouts -> expert_data/gw_baert{,_repaired}.pkl
hc  = expert/HalfCheetahWithPos-v0,  10 rollouts -> expert_data/hc_baert{,_repaired}.pkl
ant = expert/AntWall-v0,             20 rollouts -> expert_data/ant_baert{,_repaired}.pkl

<env>_baert.pkl:          his pairing (quirk (H)), for reproducing his code.
<env>_baert_repaired.pkl: our pairing, for the corrected runs.

Run from anywhere: python scripts/make_baert_expert.py --env {gw,hc,ant}
    [--runs DIR]  his run folder; default ~/refs/baert_runs"""

import argparse
import hashlib
from datetime import date
from pathlib import Path

from icrl_bench.data.baert import load_baert_rollouts
from icrl_bench.data.piles import save_pile
from icrl_bench.envs import ant_wall, baert_grid_world, half_cheetah_with_pos

COMMIT = "4ab36b7"
OUT = Path(__file__).resolve().parents[1] / "expert_data"
# env -> (his expert folder, rollouts his config reads, true cost, env label, our name)
ENVS = {
    "gw": ("expert/GW-v0", 50, baert_grid_world.true_cost,
           "GW-v0 / CGW-v0 (Baert's gridworld, stoch 0.1)", "gw_baert"),
    "hc": ("expert/HalfCheetahWithPos-v0", 10, half_cheetah_with_pos.true_cost,
           "HalfCheetahWithPos-v0 (Baert's = Malik's, MuJoCo 2.1)", "hc_baert"),
    "ant": ("expert/AntWall-v0", 20, ant_wall.true_cost,
            "AntWall-v0 (Baert's = Malik's, MuJoCo 2.1)", "ant_baert"),
}
PAIRING_TEXT = {
    "his": "Step(his obs row t, his action t), t = 0..T-1 (obs after the step; "
           "last obs = next reset); reward None",
    "ours": "Step(his obs row t-1, his action t), t = 1..T-1; reward None",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", required=True, choices=ENVS)
    parser.add_argument("--runs", type=Path, default=Path.home() / "refs/baert_runs")
    args = parser.parse_args()
    folder, n_rollouts, true_cost, label, name = ENVS[args.env]
    source = args.runs.expanduser() / folder
    model_sha = hashlib.sha256((source / "files/expert_model.zip").read_bytes()).hexdigest()

    for pairing, suffix in [("his", ""), ("ours", "_repaired")]:
        trajectories = load_baert_rollouts(source, n_rollouts, pairing)
        costs = [sum(true_cost(step.state, step.action) for step in t.steps) for t in trajectories]
        metadata = {
            "env": label,
            "policy": "Baert's PPO-Lagrangian expert, his README commands (we ran them)",
            "source": f"{source}/files/eval/rollouts/0..{n_rollouts - 1}.pkl",
            "expert_model_sha256": model_sha,
            "commit": COMMIT,
            "n_episodes": n_rollouts,
            "pairing": pairing,
            "pairing_detail": PAIRING_TEXT[pairing],
            "created": date.today().isoformat(),
            "episode_true_costs": costs,
        }
        path = OUT / f"{name}{suffix}.pkl"
        save_pile(path, trajectories, metadata)
        lengths = [len(t.steps) for t in trajectories]
        print(f"{path.name}: {len(trajectories)} trajectories, steps {min(lengths)}-{max(lengths)} "
              f"(total {sum(lengths)}), true cost per episode max {max(costs):.3f}")


if __name__ == "__main__":
    main()
