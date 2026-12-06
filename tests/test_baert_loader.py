import pickle

import numpy as np
import pytest

from icrl_bench.data.baert import load_baert_rollouts
from icrl_bench.envs.baert_grid_world import one_hot


def write_episode(folder, i, cells, actions):
    path = folder / "files/eval/rollouts"
    path.mkdir(parents=True, exist_ok=True)
    data = {"observations": np.array([one_hot(c) for c in cells], dtype=np.float64),
            "actions": np.array(actions), "rewards": np.array([-3.0]),
            "lengths": np.array([len(cells)])}
    with open(path / f"{i}.pkl", "wb") as f:
        pickle.dump(data, f)


def test_his_and_our_pairing(tmp_path):
    # His rows: cell after each step [1, 10, 0 (= next reset)], actions
    # [right, up, right]. Started in cell 0: right -> 1, up -> 10, right ...
    write_episode(tmp_path, 0, [1, 10, 0], [0, 2, 0])
    his, = load_baert_rollouts(tmp_path, 1, "his")
    ours, = load_baert_rollouts(tmp_path, 1, "ours")
    as_pairs = lambda t: [(int(np.argmax(s.state)), int(s.action)) for s in t.steps]
    assert as_pairs(his) == [(1, 0), (10, 2), (0, 0)]
    assert as_pairs(ours) == [(1, 2), (10, 0)]   # cell the action was chosen in
    assert all(s.reward is None for s in his.steps + ours.steps)


def test_unknown_pairing_is_refused(tmp_path):
    write_episode(tmp_path, 0, [1], [0])
    with pytest.raises(ValueError):
        load_baert_rollouts(tmp_path, 1, "malik")
