"""FSRS-7 (`fsrs7.py`) on arrays of memories at once, for forecasts that follow many cards through
many reviews. The same equations with the default parameters and the grades Again and Good only;
`tests/test_fsrs7.py` holds them to the scalar functions.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from leveler.scheduling.fsrs7 import (
    BISECTION_ITERATIONS,
    DIFFICULTY_MAX,
    DIFFICULTY_MIN,
    FAST_STABILITY_BLOCK,
    INTERVAL_MIN_DAYS,
    NEWTON_ACCEPT_TOLERANCE,
    NEWTON_ITERATIONS,
    SLOW_STABILITY_BLOCK,
    STABILITY_MAX,
    STABILITY_MIN,
    Grade,
    MemoryState,
    initial_difficulty,
)
from leveler.scheduling.fsrs7 import DEFAULT_PARAMETERS as W


@dataclass(frozen=True)
class MemoryStates:
    """Arrays of one length; the fields of `MemoryState`, inside its bounds."""

    stability: np.ndarray
    difficulty: np.ndarray
    stability_fast: np.ndarray

    @classmethod
    def of(cls, states: Iterable[MemoryState]) -> MemoryStates:
        rows = [(s.stability, s.difficulty, s.stability_fast) for s in states]
        values = np.array(rows, dtype=float).reshape(-1, 3).T
        if not np.isfinite(values).all():
            raise ValueError("a memory state that is not finite")
        return cls(
            np.clip(values[0], STABILITY_MIN, STABILITY_MAX),
            np.clip(values[1], DIFFICULTY_MIN, DIFFICULTY_MAX),
            np.clip(values[2], STABILITY_MIN, STABILITY_MAX),
        )

    def __getitem__(self, rows: np.ndarray) -> MemoryStates:
        return MemoryStates(self.stability[rows], self.difficulty[rows], self.stability_fast[rows])


class _Curves:
    """The forgetting curves of the states: two power curves each, and their weights."""

    def __init__(self, states: MemoryStates) -> None:
        self.decay_fast = -np.clip(W[23] * states.stability_fast ** (W[33] - 0.3), 0.01, 0.95)
        factor_fast = np.exp(np.minimum(np.log(W[25]) / self.decay_fast, 60.0)) - 1.0
        self.rate_fast = factor_fast / states.stability_fast
        self.decay_slow = -min(max(W[24], 0.01), 0.95)
        timescale = np.exp((states.difficulty - 5.0) * (W[32] - 0.3))
        self.rate_slow = (W[26] ** (1.0 / self.decay_slow) - 1.0) * timescale / states.stability
        self.weight_fast = W[27] * states.stability_fast ** (-W[29])
        self.weight_slow = (
            W[28] * states.stability ** W[30] * np.exp((states.difficulty - 5.0) * (W[31] - 0.5))
        )
        self.weight_sum = np.maximum(self.weight_fast + self.weight_slow, 1e-9)

    def __getitem__(self, rows: np.ndarray) -> _Curves:
        part = object.__new__(_Curves)
        for name, value in vars(self).items():
            setattr(part, name, value[rows] if isinstance(value, np.ndarray) else value)
        return part

    def fast_recall(self, days: np.ndarray) -> np.ndarray:
        return (1.0 + self.rate_fast * days) ** self.decay_fast

    def recall_and_slope(self, days: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The recall after `days`, and its derivative in days."""
        base_fast, base_slow = 1.0 + self.rate_fast * days, 1.0 + self.rate_slow * days
        fast = self.weight_fast * base_fast**self.decay_fast
        slow = self.weight_slow * base_slow**self.decay_slow
        slope = (
            fast * self.decay_fast * self.rate_fast / base_fast
            + slow * self.decay_slow * self.rate_slow / base_slow
        )
        squeeze = (1.0 - 2e-5) / self.weight_sum
        return (fast + slow) * squeeze + 1e-5, slope * squeeze


def retrievabilities(states: MemoryStates, elapsed_days: np.ndarray) -> np.ndarray:
    return _Curves(states).recall_and_slope(np.maximum(elapsed_days, 0.0))[0]


def _next_stabilities(
    stability: np.ndarray,
    difficulty: np.ndarray,
    recall: np.ndarray,
    passed: np.ndarray,
    block: int,
) -> np.ndarray:
    after_lapse = (
        W[block + 3]
        * ((stability + 1.0) ** W[block + 4] - 1.0)
        * np.exp((1.0 - recall) * W[block + 5])
    )
    lapse_capped = np.minimum(stability, after_lapse)
    growth = (
        np.exp(W[block] - 1.5)
        * (11.0 - difficulty)
        * stability ** (-W[block + 1])
        * (np.exp((1.0 - recall) * W[block + 2]) - 1.0)
        + 1.0
    )
    after = np.where(passed, np.maximum(lapse_capped, stability * growth), lapse_capped)
    return np.clip(after, STABILITY_MIN, STABILITY_MAX)


def next_states(states: MemoryStates, elapsed_days: np.ndarray, passed: np.ndarray) -> MemoryStates:
    """The memories after a review each, graded Good where `passed` and Again elsewhere."""
    days = np.maximum(elapsed_days, 0.0)
    curves = _Curves(states)
    recall = curves.recall_and_slope(days)[0]
    stability = _next_stabilities(
        states.stability, states.difficulty, recall, passed, SLOW_STABILITY_BLOCK
    )
    fast = _next_stabilities(
        states.stability_fast,
        states.difficulty,
        curves.fast_recall(days),
        passed,
        FAST_STABILITY_BLOCK,
    )
    fast = np.where(passed, fast, np.minimum(fast, 0.8 * stability))
    change = np.where(passed, 0.0, 2.0 * W[6] * (recall + 0.1))
    damped = states.difficulty + (10.0 - states.difficulty) * change / 9.0
    difficulty = 0.01 * initial_difficulty(W, Grade.EASY) + 0.99 * damped
    return MemoryStates(
        stability,
        np.clip(difficulty, DIFFICULTY_MIN, DIFFICULTY_MAX),
        np.clip(fast, STABILITY_MIN, STABILITY_MAX),
    )


def intervals_for_retention(states: MemoryStates, desired_retention: float) -> np.ndarray:
    """The days until each recall falls to `desired_retention`: Newton's method on log(time), and
    bisection where that does not arrive."""
    if not 0.0 < desired_retention < 1.0:
        raise ValueError(f"not a retention: {desired_retention!r}")
    curves = _Curves(states)
    lowest, highest = np.log(INTERVAL_MIN_DAYS), np.log(STABILITY_MAX)
    log_time = np.log(np.maximum(states.stability, states.stability_fast))
    rows, part = np.arange(len(log_time)), curves  # those that have not arrived yet
    for _ in range(NEWTON_ITERATIONS):
        log_time[rows] = np.clip(log_time[rows], lowest, highest)
        time = np.exp(log_time[rows])
        recall, slope = part.recall_and_slope(time)
        step = (recall - desired_retention) / np.minimum(slope * time, -1e-12)
        step = np.clip(step, -4.0, 4.0)
        log_time[rows] -= step
        on_the_way = np.abs(step) > 1e-8
        if not on_the_way.any():
            break
        rows, part = rows[on_the_way], part[on_the_way]
    interval = np.minimum(np.exp(log_time), STABILITY_MAX)
    recall = curves.recall_and_slope(interval)[0]
    missed = np.flatnonzero(~(np.abs(recall - desired_retention) <= NEWTON_ACCEPT_TOLERANCE))
    if len(missed):
        low, high = np.zeros(len(missed)), np.full(len(missed), STABILITY_MAX)
        part = curves[missed]
        # from the whole range, where the scalar function first widens a narrow one: more steps
        for _ in range(BISECTION_ITERATIONS + 20):
            middle = (low + high) / 2
            above = part.recall_and_slope(middle)[0] > desired_retention
            low, high = np.where(above, middle, low), np.where(above, high, middle)
        interval[missed] = (low + high) / 2
    return interval
