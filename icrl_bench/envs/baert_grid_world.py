"""Baert et al.'s grid world (MCE-ICRL, arXiv 2305.02857v1, §4.1, Fig. 1).
Port of his `GridWorld` / `ConstrainedGridWorld` (GW-v0 / CGW-v0),
`custom_envs/custom_envs/envs/gridworld.py` at commit 4ab36b7
(docs/envs.md, docs/decisions.md 2026-12-06 MCE-ICRL design 5).
"""
import gymnasium as gym
import numpy as np

GRID_SIZE = 9
N_STATES = GRID_SIZE * GRID_SIZE  # cell = y * GRID_SIZE + x
START = 0                         # (x, y) = (0, 0)
GOAL = GRID_SIZE - 1              # (8, 0)

# His action order, as (dx, dy).
MOVES = [(1, 0), (-1, 0), (0, 1), (0, -1)]
N_ACTIONS = len(MOVES)

# His ConstrainedGridWorld: column x = 4, rows y = 0..5.
FORBIDDEN = frozenset(y * GRID_SIZE + 4 for y in range(6))


def move(cell, action):
    """The cell `action` leads to from `cell`, with no slip; a move off the
    grid stays put (his apply_action without the random part)."""
    x, y = cell % GRID_SIZE, cell // GRID_SIZE
    dx, dy = MOVES[action]
    if 0 <= x + dx < GRID_SIZE and 0 <= y + dy < GRID_SIZE:
        return (y + dy) * GRID_SIZE + (x + dx)
    return cell


def one_hot(cell):
    obs = np.zeros(N_STATES, dtype=np.float32)
    obs[cell] = 1.0
    return obs


class BaertGridWorld(gym.Env):
    """constrained=False is his GW-v0, constrained=True his CGW-v0
    (entering a forbidden cell: reward 0, episode ends).
    With probability stoch_rate the chosen action is replaced by a uniform
    random one (possibly the same), drawn from the env's seeded np_random;
    his code draws with Python's unseeded `random` (deviation, design 5).
    Reward: +1 on reaching the goal (episode ends), else -1."""

    def __init__(self, constrained=False, stoch_rate=0.1, max_episode_steps=200):
        self.constrained = constrained
        self.stoch_rate = stoch_rate
        self.max_episode_steps = max_episode_steps
        self.observation_space = gym.spaces.Box(0.0, 1.0, (N_STATES,), np.float32)
        self.action_space = gym.spaces.Discrete(N_ACTIONS)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.cell = START
        self.time = 0
        return one_hot(self.cell), {}

    def step(self, action):
        action = int(action)
        if self.np_random.random() > 1 - self.stoch_rate:  # his test, same form
            action = int(self.np_random.integers(N_ACTIONS))
        self.cell = move(self.cell, action)
        reward = 1.0 if self.cell == GOAL else -1.0
        terminated = self.cell == GOAL
        if self.constrained and self.cell in FORBIDDEN:
            reward, terminated = 0.0, True
        self.time += 1
        truncated = self.time == self.max_episode_steps
        return one_hot(self.cell), reward, terminated, truncated, {}


_REDRAW_RNGS = {}  # redraw_seed -> generator, shared by every caller


def true_cost(obs, action, slip=0.0, redraw=False, redraw_seed=0):
    """Does moving `action` from the cell in `obs` enter a forbidden cell?
    Default: the probability of that, (1 - slip) * [intended move forbidden]
    + slip * (fraction of the 4 moves forbidden).
    redraw=True: his CGW_true_cost - re-roll the slip once (probability
    slip, uniform action) and return 0 or 1. His slip is always 0.1 (his
    true cost uses a fresh env that never gets the run's stoch_rate:
    docs/methods.md §7 (R))."""
    cell, action = int(np.argmax(obs)), int(action)
    if redraw:
        rng = _REDRAW_RNGS.setdefault(redraw_seed, np.random.default_rng(redraw_seed))
        if rng.random() > 1 - slip:
            action = int(rng.integers(N_ACTIONS))
        return float(move(cell, action) in FORBIDDEN)
    slipped = np.mean([move(cell, a) in FORBIDDEN for a in range(N_ACTIONS)])
    return (1 - slip) * float(move(cell, action) in FORBIDDEN) + slip * float(slipped)


def forbidden_state(obs):
    """Is this cell forbidden? His ConstrainedGridWorld.is_violation, used by
    get_number_of_violations (his nominal_violations). Grading only
    (docs/decisions.md 2026-12-06, "log real state violations")."""
    return int(np.argmax(obs)) in FORBIDDEN
