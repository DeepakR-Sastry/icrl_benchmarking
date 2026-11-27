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
