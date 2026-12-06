"""Featurizer for Baert's grid world: the observation and the one-hot
action, as his CostNetwork.prepare_data builds them on the grid world
(mce_icrl/cost_network.py, commit 4ab36b7; cn_normalize false)."""

import numpy as np

from icrl_bench.envs.baert_grid_world import N_ACTIONS, N_STATES


def featurize(trajectory):
    """One row per step: the 81 observation numbers (the one-hot cell) as the
    env gives them, then the action one-hot (4). 85 columns.

    His prepare_data also clips observations to +-20 (clip_obs), which never
    changes a 0/1 value, so it is left out."""
    rows = np.zeros((len(trajectory.steps), N_STATES + N_ACTIONS), dtype=np.float32)
    for i, step in enumerate(trajectory.steps):
        obs = np.asarray(step.state, dtype=np.float32)
        assert obs.shape == (N_STATES,), obs.shape
        rows[i, :N_STATES] = obs
        rows[i, N_STATES + int(step.action)] = 1.0
    return rows
