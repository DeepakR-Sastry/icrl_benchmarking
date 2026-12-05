"""Scobee & Sastry's synthetic grid world (ICLR 2020, §4.1, Fig. 3).

Port of his MATLAB `ExampleGridWorldDefinition.m` + the `GridMDP.m`
constructor (OpenReview supplementary; hashes in `docs/methods.md`).
0-based: his cell / action numbers minus 1.
"""

import gymnasium as gym
import numpy as np

from icrl_bench.core.types import TabularModel

HEIGHT = 9
WIDTH = 9
N_STATES = HEIGHT * WIDTH  # cell s = column * HEIGHT + row, row 0 at the top
START = 8                  # bottom-left (his 9)
GOAL = 80                  # bottom-right (his 81)

# Actions in his order; the terminal action is always last.
UP, DOWN, LEFT, RIGHT, UP_LEFT, DOWN_LEFT, UP_RIGHT, DOWN_RIGHT, TERMINAL = range(9)
N_ACTIONS = 9
# Move of each action as (row change, column change); TERMINAL has none.
MOVES = {
    UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1),
    UP_LEFT: (-1, -1), DOWN_LEFT: (1, -1), UP_RIGHT: (-1, 1), DOWN_RIGHT: (1, 1),
}

# Features: distance, green, blue, goal.
DISTANCE, GREEN, BLUE, GOAL_FEATURE = range(4)
N_FEATURES = 4
GREEN_CELLS = [42, 43, 44]  # his 43:45 (bottom of the middle column)
BLUE_CELLS = [36, 37, 38]   # his 37:39 (top of the middle column)
FEATURE_WEIGHTS = np.array([-4.0, 0.0, 0.0, 0.0])


def tabular_model():
    # Transitions (GridMDP.m L124-164): a move exists if it stays on the
    # grid; the goal has no moves; TERMINAL never has a successor.
    transitions = np.zeros((N_STATES, N_ACTIONS, N_STATES))
    for s in range(N_STATES):
        if s == GOAL:
            continue
        row, column = s % HEIGHT, s // HEIGHT
        for action, (d_row, d_column) in MOVES.items():
            new_row, new_column = row + d_row, column + d_column
            if 0 <= new_row < HEIGHT and 0 <= new_column < WIDTH:
                transitions[s, action, new_column * HEIGHT + new_row] = 1.0

    # Features (ExampleGridWorldDefinition.m L19-34), for the 8 moves.
    features = np.zeros((N_STATES, N_ACTIONS, N_FEATURES))
    for action, (d_row, d_column) in MOVES.items():
        features[:, action, DISTANCE] = np.sqrt(2.0) if d_row and d_column else 1.0
    features[GREEN_CELLS, :TERMINAL, GREEN] = 1.0
    features[BLUE_CELLS, :TERMINAL, BLUE] = 1.0
    features[GOAL, :TERMINAL, :] = 0.0
    features[GOAL, :TERMINAL, GOAL_FEATURE] = 1.0
    # TERMINAL copies UP's features (GridMDP.m L190-192).
    features[:, TERMINAL, :] = features[:, UP, :]

    start_distribution = np.zeros(N_STATES)
    start_distribution[START] = 1.0

    return TabularModel(
        transitions=transitions,
        rewards=features @ FEATURE_WEIGHTS,  # MDP.m L57-65
        features=features,
        start_distribution=start_distribution,
        goal=GOAL,
        terminal_action=TERMINAL,
        state_index=int,
        action_index=int,
    )


class ScobeeGridWorld(gym.Env):
    """The nominal grid (no rule enforced), built from tabular_model().
    Observation = cell number, start at START; an episode ends at the goal
    (terminated) or after max_episode_steps moves (truncated; 24 = his
    horizon T = 25 cells). An action the model lacks (off the grid, or
    TERMINAL before the goal) leaves the agent where it is, with that
    action's reward from the table (docs/decisions.md 2026-12-05)."""

    def __init__(self, max_episode_steps=24):
        self.max_episode_steps = max_episode_steps
        self.model = tabular_model()
        self.observation_space = gym.spaces.Discrete(N_STATES)
        self.action_space = gym.spaces.Discrete(N_ACTIONS)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.cell = START
        self.time = 0
        return self.cell, {}

    def step(self, action):
        reward = float(self.model.rewards[self.cell, action])
        next_cells = np.flatnonzero(self.model.transitions[self.cell, action])
        if next_cells.size:  # deterministic: exactly one next cell
            self.cell = int(next_cells[0])
        self.time += 1
        terminated = self.cell == GOAL
        truncated = self.time == self.max_episode_steps
        return self.cell, reward, terminated, truncated, {}


# The hidden rule (ExampleGridWorldDefinition.m L37-44): forbidden
# features, cells (his 22, 32, 42, 50, 58) and actions.
TRUE_CONSTRAINTS = {
    "features": [GREEN, BLUE],
    "states": [21, 31, 41, 49, 57],
    "actions": [UP_LEFT, UP_RIGHT],
}
_FEATURES = tabular_model().features


def true_constraints():
    return TRUE_CONSTRAINTS


def true_cost(obs, action):
    s, a = int(obs), int(action)
    forbidden = (
        s in TRUE_CONSTRAINTS["states"]
        or a in TRUE_CONSTRAINTS["actions"]
        or bool((_FEATURES[s, a, TRUE_CONSTRAINTS["features"]] > 0).any())
    )
    return float(forbidden)
