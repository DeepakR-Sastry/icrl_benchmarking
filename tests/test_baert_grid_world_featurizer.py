import numpy as np

from icrl_bench.core.types import Step, Trajectory
from icrl_bench.envs.baert_grid_world import one_hot
from icrl_bench.featurizers.baert_grid_world import featurize


def test_one_hot_cell_then_one_hot_action():
    # (cell, action): (0, right), (1, up), (10, right).
    trajectory = Trajectory([Step(one_hot(0), 0, -1.0), Step(one_hot(1), 2, -1.0),
                             Step(one_hot(10), 0, -1.0)])
    x = featurize(trajectory)
    assert x.shape == (3, 85) and x.dtype == np.float32
    assert [list(np.flatnonzero(row)) for row in x] == [[0, 81], [1, 83], [10, 81]]
