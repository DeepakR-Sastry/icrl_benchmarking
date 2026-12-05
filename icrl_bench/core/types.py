from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Step:
    state: Any
    action: Any
    reward: float | None


@dataclass(frozen=True)
class Trajectory:
    steps: list[Step]


@dataclass(frozen=True)
class MetricGrid:
    values: Any
    trajectory: Trajectory
    coordinate: Any
    left_gap: float
    right_gap: float


@dataclass(frozen=True)
class TabularModel:
    transitions: Any         # (S, A, S): transitions[s, a, s'] = P(s'|s, a)
    rewards: Any             # (S, A)
    features: Any            # (S, A, F)
    start_distribution: Any  # (S,)
    goal: int
    terminal_action: int
    state_index: Any         # obs -> int in [0, S)
    action_index: Any        # action -> int in [0, A)
