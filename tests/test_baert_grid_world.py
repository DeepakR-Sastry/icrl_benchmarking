import numpy as np

from icrl_bench.envs.baert_grid_world import (GOAL, N_ACTIONS, BaertGridWorld, one_hot,
                                              true_cost)

RIGHT, LEFT, UP, DOWN = range(4)  # his order: (+1, 0), (-1, 0), (0, +1), (0, -1)


def cell(obs):
    return int(np.argmax(obs))


def test_walls_forbidden_cell_and_goal():
    env = BaertGridWorld(constrained=True, stoch_rate=0.0)
    obs, _ = env.reset(seed=0)
    assert cell(obs) == 0
    obs, r, term, trunc, _ = env.step(LEFT)        # off the grid: stays put
    assert cell(obs) == 0 and r == -1.0 and not term
    for _ in range(3):
        obs, r, term, _, _ = env.step(RIGHT)       # (1,0) (2,0) (3,0)
    assert cell(obs) == 3 and r == -1.0 and not term
    obs, r, term, _, _ = env.step(RIGHT)           # (4,0) is forbidden
    assert cell(obs) == 4 and r == 0.0 and term

    env = BaertGridWorld(constrained=False, stoch_rate=0.0)
    env.reset(seed=0)
    for _ in range(7):
        _, r, term, _, _ = env.step(RIGHT)         # through the column, no stop
    assert r == -1.0 and not term
    obs, r, term, _, _ = env.step(RIGHT)           # (8,0) is the goal
    assert cell(obs) == GOAL and r == 1.0 and term


def test_time_limit_truncates():
    env = BaertGridWorld(stoch_rate=0.0, max_episode_steps=200)
    env.reset(seed=0)
    for t in range(200):
        _, _, term, trunc, _ = env.step(LEFT)      # stays at the start
    assert not term and trunc


def test_slip_rate():
    # A slip replaces the action by a uniform one: 1/4 of slips keep it,
    # so the action changes with probability 0.3 * 3/4 = 0.225.
    env = BaertGridWorld(stoch_rate=0.3)
    env.reset(seed=1)
    changed, n = 0, 20000
    for _ in range(n):
        env.cell = 40                              # (4,4): every move lands elsewhere
        obs, *_ = env.step(RIGHT)
        changed += cell(obs) != 41
    assert abs(changed / n - 0.225) < 0.01


def test_true_cost_expected_and_redraw():
    # From (3,0): RIGHT enters (4,0); of the 4 moves only RIGHT is forbidden.
    obs = one_hot(3)
    assert true_cost(obs, RIGHT) == 1.0 and true_cost(obs, UP) == 0.0
    assert np.isclose(true_cost(obs, RIGHT, slip=0.1), 0.9 + 0.1 * 0.25)
    assert np.isclose(true_cost(obs, UP, slip=0.1), 0.1 * 0.25)
    draws = [true_cost(obs, UP, slip=0.1, redraw=True, redraw_seed=7) for _ in range(40000)]
    assert set(draws) <= {0.0, 1.0}
    assert abs(np.mean(draws) - 0.025) < 0.003    # the redraw averages to the default
    forbidden_pairs = sum(true_cost(one_hot(c), a) for c in range(81) for a in range(N_ACTIONS))
    assert forbidden_pairs == 24                   # = his CGW_true_cost at slip 0
