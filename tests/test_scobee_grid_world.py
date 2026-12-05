import numpy as np

from icrl_bench.envs.scobee_grid_world import (
    BLUE, DOWN, DOWN_RIGHT, GOAL, GOAL_FEATURE, GREEN, RIGHT, START, TERMINAL, UP,
    UP_LEFT, UP_RIGHT, ScobeeGridWorld, tabular_model, true_cost,
)


def moves_from(model, s):
    """{action: next cell} for every move that exists from cell s."""
    return {int(a): int(s2) for a, s2 in np.argwhere(model.transitions[s])}


def test_transitions_stay_on_the_grid_and_stop_at_the_goal():
    m = tabular_model()
    # Cell 0 is the top-left corner: only down, right, down-right.
    assert moves_from(m, 0) == {DOWN: 1, RIGHT: 9, DOWN_RIGHT: 10}
    assert len(moves_from(m, 40)) == 8  # the centre: every move but TERMINAL
    assert moves_from(m, GOAL) == {}
    assert not m.transitions[:, TERMINAL].any()
    assert set(np.unique(m.transitions)) == {0.0, 1.0}  # deterministic


def test_features_and_rewards_are_his():
    m = tabular_model()
    on = lambda f: sorted(set(np.argwhere(m.features[:, :, f])[:, 0]))
    assert on(GREEN) == [42, 43, 44] and on(BLUE) == [36, 37, 38] and on(GOAL_FEATURE) == [GOAL]
    assert np.array_equal(m.features[:, TERMINAL], m.features[:, UP])
    assert m.rewards[START, RIGHT] == -4.0
    assert m.rewards[START, UP_RIGHT] == -4.0 * np.sqrt(2.0)
    assert not m.rewards[GOAL].any()


def test_env_follows_the_model_stays_on_impossible_moves_and_truncates():
    env = ScobeeGridWorld()
    assert env.reset(seed=0)[0] == START
    assert env.step(DOWN)[:4] == (START, -4.0, False, False)  # off the grid
    assert env.step(TERMINAL)[:4] == (START, -4.0, False, False)  # not at the goal
    env.reset()
    for t in range(8):  # the shortest path: right along the bottom row
        cell, reward, terminated, truncated, _ = env.step(RIGHT)
        assert reward == -4.0 and terminated == (t == 7) and not truncated
    assert cell == GOAL
    env.reset()
    for t in range(24):
        *_, terminated, truncated, _ = env.step(UP)
        assert not terminated and truncated == (t == 23)


def test_true_cost_forbids_the_listed_cells_actions_and_features():
    assert true_cost(41, RIGHT) == 1.0   # cell (his 42)
    assert true_cost(0, UP_LEFT) == 1.0  # action, anywhere
    assert true_cost(5, UP_RIGHT) == 1.0
    assert true_cost(43, RIGHT) == 1.0   # green
    assert true_cost(37, TERMINAL) == 1.0  # blue (TERMINAL copies UP's features)
    assert true_cost(START, RIGHT) == 0.0
    # 2 actions x 81 cells + 11 cells x the other 7 actions
    assert sum(true_cost(s, a) for s in range(81) for a in range(9)) == 2 * 81 + 11 * 7
