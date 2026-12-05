"""Load Scobee & Sastry's demonstrations as our Trajectories.

His code (OpenReview supplementary, MATLAB) never saves its demos; they
depend only on the seed, so ~/refs/mlci_runs/export_demos.m regenerates
every set with his own functions (rng(seed) + ProduceDemonstrations) and
saves them to one .mat file: Fig. 3's set (seed 100, 100 demos) first,
then Fig. 4's 950 (docs/decisions.md 2026-12-05, MLCI design 5).

Each set has padded `states` / `actions` (num_demos, longest; his 1-based
numbers, 0 past the end) and `lengths`. A demo's last step is (goal, his
terminal action); we drop it, because a Trajectory never holds the goal
cell (rollout stores the observation each action was chosen on) and MLCI
rebuilds that step from the model (MLCI design 2). Cells and actions
become 0-based. He stores no rewards: Step.reward is None."""

import numpy as np
import scipy.io

from icrl_bench.core.types import Step, Trajectory

HIS_TERMINAL_ACTION = 9  # his GridMDP: the last of 9 actions (1-based)


def load_scobee_demo_sets(path):
    """Return every set in the file, in file order, as dicts: seed,
    num_demos, d_kl_threshold, sample (0 = Fig. 3), trajectories."""
    runs = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)["runs"]
    sets = []
    for run in np.atleast_1d(runs):
        # squeeze_me flattens a 1-demo set's (1, L) matrices; undo that.
        states, actions = np.atleast_2d(run.states), np.atleast_2d(run.actions)
        trajectories = []
        for row, length in enumerate(np.atleast_1d(run.lengths)):
            assert actions[row, length - 1] == HIS_TERMINAL_ACTION, "a demo must end with terminal"
            steps = [Step(int(states[row, t]) - 1, int(actions[row, t]) - 1, None)
                     for t in range(length - 1)]
            trajectories.append(Trajectory(steps))
        assert len(trajectories) == run.num_demos
        sets.append({"seed": int(run.seed), "num_demos": int(run.num_demos),
                     "d_kl_threshold": float(run.d_kl_threshold), "sample": int(run.sample),
                     "trajectories": trajectories})
    return sets
