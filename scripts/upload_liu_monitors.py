"""Upload Liu's GACL runs to wandb from their training monitors, to chart
them next to ours. His GACL path (interface/train_gail.py, patched with
~/refs/cluster/liu_gacl.patch) writes no training log and rarely or never
evaluates; what it keeps is one r<k>_monitor.csv per env copy in the run
folder: per finished training episode, reward, reward_nc (feasible reward),
len and constraint (0/1) (docs/methods.md §3).

    python scripts/upload_liu_monitors.py ~/scratch/liu_runs/save_model/GAIL-HC/*seed_* \
        --project icrl-hc-icrl --config hc/liu_gacl

Each training episode is put in the rollout it ended in, as our run_gacl
logs them (TrainingEpisodeMonitor + envs.call("pop_episodes")): episode i of
a copy ends at that copy's step len * (i + 1); rollout r covers its steps
(r * n_steps, (r + 1) * n_steps]. This needs every episode to have the same
length (true for HCWithPos, 1000, and AntWall, 500); a run where they differ
is refused. n_steps and the total steps come from the model_hyperparameters
.yaml his code saves in the folder; the number of copies from the monitor
files. A run whose copies hold fewer episodes than a finished run would is
skipped (unfinished).

One point per rollout, step = timesteps (all copies' steps after it), under
our names: train_episodes/reward, train_episodes/feasible_reward,
train_episodes/violating, train_episodes/count. Group liu__<folder>_<name>,
run liu__<folder>_<name>__seed<k> (k from the folder name ..._seed_<k>) as
upload_liu_logs.py. Monitor rewards are rounded to 2 decimals by his code.
"""
import argparse
import csv
import math
import re
from pathlib import Path

import numpy as np
import yaml

HIS_COMMIT = "0d79d2c+liu_gacl.patch"


def read_monitors(folder):
    """Per env copy, the list of its finished episodes in order."""
    copies = []
    for path in sorted(folder.glob("r*_monitor.csv"), key=lambda p: int(p.name[1:].split("_")[0])):
        with open(path) as f:
            next(f)  # his first line is a JSON comment ("#{"t_start": ...}")
            copies.append(list(csv.DictReader(f)))
    return copies


def rollout_rows(folder):
    """His run folder -> one dict per rollout (as our run_gacl rows), or
    None if the run didn't finish."""
    hyper = yaml.safe_load((folder / "model_hyperparameters.yaml").read_text())
    n_steps, total = hyper["PPO"]["n_steps"], hyper["PPO"]["timesteps"]
    copies = read_monitors(folder)
    n_envs = len(copies)
    lengths = {int(e["len"]) for episodes in copies for e in episodes}
    if not lengths:  # no episode finished at all
        return None
    if len(lengths) != 1:
        raise ValueError(f"{folder}: episode lengths vary {sorted(lengths)}; "
                         "rollouts can't be assigned from the monitors")
    [length] = lengths
    # SB3's learn: collect rollouts while num_timesteps < total.
    n_rollouts = math.ceil(total / (n_steps * n_envs))
    if any(len(episodes) < n_rollouts * n_steps // length for episodes in copies):
        return None
    rows = []
    for r in range(n_rollouts):
        ended = [e for episodes in copies for i, e in enumerate(episodes)
                 if r * n_steps < length * (i + 1) <= (r + 1) * n_steps]

        def mean(key):
            return float(np.mean([float(e[key]) for e in ended])) if ended else float("nan")

        rows.append({"rollout": r, "timesteps": (r + 1) * n_steps * n_envs,
                     "train_episodes/reward": mean("reward"),
                     "train_episodes/feasible_reward": mean("reward_nc"),
                     "train_episodes/violating": mean("constraint"),
                     "train_episodes/count": len(ended)})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--project", required=True)
    parser.add_argument("--config", required=True,
                        help="our config for this setup as <folder>/<name>, e.g. hc/liu_gacl")
    parser.add_argument("--entity", default="irl-chip")
    args = parser.parse_args()

    config_file = Path("configs") / f"{args.config}.yaml"
    if config_file.parent == Path("configs"):
        parser.error("--config needs a folder: <folder>/<name>, e.g. hc/liu_gacl")
    method = yaml.safe_load(config_file.read_text())["method"]["name"]  # refuses a missing file
    group = f"liu__{config_file.parent.name}_{config_file.stem}"

    import wandb

    for folder in map(Path, args.folders):
        seed = int(re.search(r"seed_(\d+)$", folder.name).group(1))
        rows = rollout_rows(folder)
        if rows is None:
            print(f"{folder.name}: unfinished, skipped")
            continue
        run = wandb.init(entity=args.entity, project=args.project,
                         group=group, name=f"{group}__seed{seed}",
                         config={"seed": seed, "source_dir": folder.name, "code": "liu",
                                 "config_file": str(config_file), "method": method,
                                 "git_commit": HIS_COMMIT})
        for row in rows:
            wandb.log({k: v for k, v in row.items() if not (isinstance(v, float) and math.isnan(v))},
                      step=row["timesteps"])
        run.finish()
        print(f"{folder.name}: seed {seed}, {len(rows)} rollouts")


if __name__ == "__main__":
    main()
