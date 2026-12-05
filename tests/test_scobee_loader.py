import numpy as np
import scipy.io

from icrl_bench.data.scobee import load_scobee_demo_sets

FIELDS = ["seed", "num_demos", "d_kl_threshold", "sample", "states", "actions", "lengths"]


def write_runs(path, runs):
    """A .mat file shaped like export_demos.m's: a 1 x n struct array."""
    array = np.zeros((1, len(runs)), dtype=[(f, object) for f in FIELDS])
    for i, run in enumerate(runs):
        for f in FIELDS:
            array[0, i][f] = run[f]
    scipy.io.savemat(path, {"runs": array})


def test_cells_and_actions_become_0_based_and_the_goal_step_is_dropped(tmp_path):
    # His numbers (1-based). Demo 1: 9 -> 8 -> 81 then terminal (9);
    # demo 2 is shorter, padded with 0. Then a 1-demo set, which loadmat
    # squeezes to flat arrays.
    two = {"seed": 100, "num_demos": 2, "d_kl_threshold": 0.1, "sample": 0,
           "states": np.array([[9, 8, 81], [9, 81, 0]]),
           "actions": np.array([[1, 4, 9], [4, 9, 0]]),
           "lengths": np.array([3, 2])}
    one = {"seed": 10, "num_demos": 1, "d_kl_threshold": 5.0, "sample": 1,
           "states": np.array([[9, 18, 81]]), "actions": np.array([[4, 8, 9]]),
           "lengths": np.array([3])}
    write_runs(tmp_path / "demos.mat", [two, one])

    sets = load_scobee_demo_sets(tmp_path / "demos.mat")

    assert [(s["seed"], s["num_demos"], s["d_kl_threshold"], s["sample"]) for s in sets] == [
        (100, 2, 0.1, 0), (10, 1, 5.0, 1)]
    as_pairs = lambda t: [(step.state, step.action) for step in t.steps]
    first, second = sets[0]["trajectories"]
    assert as_pairs(first) == [(8, 0), (7, 3)]  # (81, terminal) dropped
    assert as_pairs(second) == [(8, 3)]
    assert as_pairs(sets[1]["trajectories"][0]) == [(8, 3), (17, 7)]
    assert all(step.reward is None for step in first.steps)
