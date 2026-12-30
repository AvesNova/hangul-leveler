"""FSRS-7 memory model: memory-state updates, retrievability and intervals.

Ported from the Rust crate fsrs-rs (https://github.com/open-spaced-repetition/fsrs-rs), tag
v7.0.0, commit 47b8a16fd7c670ba25c5a06dfd46609d8d212046 (2026-11-10). Source files:
`src/inference_v7.rs` (default parameters), `src/model_v7.rs` (curve, state update, interval
solver), `src/model.rs` (`FSRS::step`, first-review state), `src/parameter_clipper_v7.rs`
(parameter bounds) and `src/simulation.rs` (stability and difficulty bounds). fsrs-rs is
BSD-3-Clause licensed; its notice is in `LICENSES/fsrs-rs-BSD-3-Clause.txt`.

FSRS-7 keeps three numbers per item: a long-term ("slow") stability, a short-term ("fast")
stability and a difficulty. Retrievability is a weighted mix of two power-law forgetting curves,
one per stability, so stability is no longer "the time until 90% recall";
`interval_for_retention` solves for that time numerically. Elapsed time is in fractional days
(seconds / 86400), so same-day repeats minutes apart are modelled directly.

Differences from the reference:
- Arithmetic is float64 where fsrs-rs inference uses float32 (its training code uses float64).
  Checked against fsrs-rs output (`tests/data/fsrs7/`), relative agreement is about 1e-6
  typically, up to about 6e-5 for ordinary states, 3e-4 for intervals and 1e-3 for states near
  the 1e-4-day stability floor; the differences are float32 rounding in the reference.
- Non-finite inputs (NaN or infinite elapsed time, desired retention or state values) raise
  `ValueError` instead of propagating.
- When retrievability is still above the desired retention at the 36500-day bound,
  `interval_for_retention` returns exactly 36500.0 (the reference's bisection lands a hair
  below it).
- Left out: parameter training and the optimiser, evaluation, the simulator and
  desired-retention optimisation, the SM-2 bridge (`memory_state_from_sm2`), FSRS-6, batch
  APIs, and rating 0 ("manual", which leaves the state unchanged in the reference).

For callers: like fsrs-rs, this is the memory model only; the scheduler around it must decide
- a minimum interval: after Again the model interval can be well under a second;
- any maximum interval policy beyond the 36500-day bound;
- rounding of intervals and fuzz;
- what to do with two reviews at the same timestamp: a passing second review leaves stability
  essentially unchanged (within about 2e-4) but still lowers difficulty (Good, Easy) or moves it
  (Hard, Again), so deduplicate same-timestamp events before calling `next_state`.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

DEFAULT_PARAMETERS: tuple[float, ...] = (
    0.1104, 2.2395, 3.9221, 11.7841, 6.1686, 0.6457, 3.6807, 1.9795, 0.0, 1.3826, 0.7024, 0.5999,
    0.8146, 0.6398, 1.0, 1.3207, 0.6707, 3.8668, 0.4416, 0.0934, 1.8631, 0.6162, 1.0869, 0.1567,
    0.0801, 0.2421, 0.9464, 0.1433, 0.7145, 0.0, 0.5667, 0.3734, 0.5333, 0.3048,
)  # fmt: skip
PARAMETER_COUNT = 34

# Bounds from fsrs-rs src/simulation.rs (stability in days, difficulty on a 1-10 scale).
STABILITY_MIN = 0.0001
STABILITY_MAX = 36500.0
DIFFICULTY_MIN = 1.0
DIFFICULTY_MAX = 10.0

# Interval-solver settings from fsrs-rs src/model_v7.rs.
DESIRED_RETENTION_MIN = 0.0001
DESIRED_RETENTION_MAX = 0.9999
INTERVAL_MIN_DAYS = 1.0 / 86_400.0  # one second
NEWTON_ITERATIONS = 7
BISECTION_ITERATIONS = 50
NEWTON_ACCEPT_TOLERANCE = 1e-3

# Parameter blocks for the stability update: 7..14 update the slow (long-term) stability,
# 15..22 the fast (short-term) stability.
SLOW_STABILITY_BLOCK = 7
FAST_STABILITY_BLOCK = 15
# Upper bound on initial stabilities used by the parameter clipper (parameter_initialization.rs).
INITIAL_STABILITY_MAX = 100.0


class Grade(IntEnum):
    """Review answer, numbered as in fsrs-rs."""

    AGAIN = 1
    HARD = 2
    GOOD = 3
    EASY = 4


@dataclass(frozen=True)
class MemoryState:
    """FSRS-7 memory of one item; stabilities in days, difficulty in [1, 10]."""

    stability: float  # long-term ("slow") stability
    difficulty: float
    stability_fast: float  # short-term stability


def _clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


def _require_finite(**values: float) -> None:
    for name, value in values.items():
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value!r}")


def _require_finite_state(state: MemoryState) -> None:
    _require_finite(
        stability=state.stability,
        difficulty=state.difficulty,
        stability_fast=state.stability_fast,
    )


def _clamped_state(state: MemoryState) -> MemoryState:
    return MemoryState(
        stability=_clamp(state.stability, STABILITY_MIN, STABILITY_MAX),
        difficulty=_clamp(state.difficulty, DIFFICULTY_MIN, DIFFICULTY_MAX),
        stability_fast=_clamp(state.stability_fast, STABILITY_MIN, STABILITY_MAX),
    )


def clip_parameters(parameters: Sequence[float]) -> list[float]:
    """Clamp 34 parameters to the bounds fsrs-rs applies when a model is built.

    Ported from `clip_fsrs7_parameters`; non-finite values go to the lower bound. The defaults
    are already inside the bounds. Every other function here assumes clipped parameters.
    """
    if len(parameters) != PARAMETER_COUNT:
        raise ValueError(f"FSRS-7 needs {PARAMETER_COUNT} parameters, got {len(parameters)}")
    clipped = list(parameters)

    def clamp_safe(index: int, low: float, high: float) -> None:
        low = low if math.isfinite(low) else 0.0
        high = high if math.isfinite(high) else low
        low, high = min(low, high), max(low, high)
        value = clipped[index] if math.isfinite(clipped[index]) else low
        clipped[index] = _clamp(value, low, high)

    clamp_safe(0, STABILITY_MIN, INITIAL_STABILITY_MAX / 2.0)
    clamp_safe(1, clipped[0], INITIAL_STABILITY_MAX)
    clamp_safe(2, clipped[1], INITIAL_STABILITY_MAX)
    clamp_safe(3, clipped[2], INITIAL_STABILITY_MAX)
    bounds = {
        4: (1.0, 10.0), 5: (0.001, 4.0), 6: (0.1, 4.0),
        7: (0.0, 4.0), 8: (0.0, 1.2), 9: (0.3, 3.0), 10: (0.01, 1.5), 11: (0.1, 1.0),
        12: (0.0, 3.5), 13: (0.0, 1.0), 14: (1.0, 7.0),
        15: (0.0, 4.0), 16: (0.0, 2.0), 17: (0.5, 6.0), 18: (0.001, 1.5), 19: (0.001, 1.0),
        20: (0.0, 5.0), 21: (0.0, 1.0), 22: (1.0, 7.0),
        23: (0.01, 0.25), 24: (0.01, 0.95), 25: (0.2, 0.85),
    }  # fmt: skip
    for index, (low, high) in bounds.items():
        clamp_safe(index, low, high)
    clamp_safe(26, max(clipped[25], 0.5), 0.99)  # w26 >= w25, as in srs-benchmark
    bounds = {
        27: (0.01, 1.0), 28: (0.1, 1.0), 29: (0.0, 0.9), 30: (0.1, 1.1),
        31: (0.0, 1.0), 32: (0.0, 0.6), 33: (0.0, 0.6),
    }  # fmt: skip
    for index, (low, high) in bounds.items():
        clamp_safe(index, low, high)
    return clipped


def _fast_curve_shape(parameters: Sequence[float], stability_fast: float) -> tuple[float, float]:
    """Decay (negative) and scale factor of the short-term power curve."""
    decay = -_clamp(parameters[23] * stability_fast ** (parameters[33] - 0.3), 0.01, 0.95)
    factor = math.exp(min(math.log(parameters[25]) / decay, 60.0)) - 1.0
    return decay, factor


@dataclass(frozen=True)
class _CurveTerms:
    """What the forgetting curve of a state is made of: two power curves and their weights."""

    decay_fast: float
    rate_fast: float  # per day
    decay_slow: float
    rate_slow: float  # per day
    weight_fast: float
    weight_slow: float
    # The reference guards only the derivative's denominator with 1e-9; weights are positive
    # for clipped parameters, so one guarded sum serves both.
    weight_sum: float


def _curve_terms(parameters: Sequence[float], state: MemoryState) -> _CurveTerms:
    stability = max(state.stability, STABILITY_MIN)
    stability_fast = max(state.stability_fast, STABILITY_MIN)
    difficulty = _clamp(state.difficulty, DIFFICULTY_MIN, DIFFICULTY_MAX)
    decay_fast, factor_fast = _fast_curve_shape(parameters, stability_fast)
    decay_slow = -_clamp(parameters[24], 0.01, 0.95)
    factor_slow = parameters[26] ** (1.0 / decay_slow) - 1.0
    difficulty_timescale = math.exp((difficulty - 5.0) * (parameters[32] - 0.3))
    weight_fast = parameters[27] * stability_fast ** (-parameters[29])
    weight_slow = (
        parameters[28]
        * stability ** parameters[30]
        * math.exp((difficulty - 5.0) * (parameters[31] - 0.5))
    )
    return _CurveTerms(
        decay_fast,
        factor_fast / stability_fast,
        decay_slow,
        factor_slow * difficulty_timescale / stability,
        weight_fast,
        weight_slow,
        max(weight_fast + weight_slow, 1e-9),
    )


def _forgetting_curve_parts(
    parameters: Sequence[float], elapsed_days: float, state: MemoryState
) -> tuple[float, float]:
    """Retrievability and its derivative in days (`fsrs7_forgetting_curve_and_derivative`)."""
    elapsed_days = max(elapsed_days, 0.0)
    terms = _curve_terms(parameters, state)
    base_fast = 1.0 + terms.rate_fast * elapsed_days
    base_slow = 1.0 + terms.rate_slow * elapsed_days
    recall_fast = base_fast**terms.decay_fast
    recall_slow = base_slow**terms.decay_slow
    slope_fast = terms.decay_fast * base_fast ** (terms.decay_fast - 1.0) * terms.rate_fast
    slope_slow = terms.decay_slow * base_slow ** (terms.decay_slow - 1.0) * terms.rate_slow
    retention = (
        terms.weight_fast * recall_fast + terms.weight_slow * recall_slow
    ) / terms.weight_sum
    derivative = (
        terms.weight_fast * slope_fast + terms.weight_slow * slope_slow
    ) / terms.weight_sum
    # Squeeze into [1e-5, 1 - 1e-5], as the reference does.
    return retention * (1.0 - 2e-5) + 1e-5, derivative * (1.0 - 2e-5)


def recall_curve(
    state: MemoryState,
    elapsed_days: np.ndarray,
    parameters: Sequence[float] = DEFAULT_PARAMETERS,
) -> np.ndarray:
    """`retrievability` of one state at many elapsed times at once."""
    _require_finite_state(state)
    elapsed_days = np.asarray(elapsed_days, dtype=float)
    if not np.isfinite(elapsed_days).all():
        raise ValueError("elapsed_days must be finite")
    elapsed_days = np.maximum(elapsed_days, 0.0)
    terms = _curve_terms(parameters, state)
    retention = (
        terms.weight_fast * (1.0 + terms.rate_fast * elapsed_days) ** terms.decay_fast
        + terms.weight_slow * (1.0 + terms.rate_slow * elapsed_days) ** terms.decay_slow
    ) / terms.weight_sum
    return retention * (1.0 - 2e-5) + 1e-5


def retrievability(
    state: MemoryState,
    elapsed_days: float,
    parameters: Sequence[float] = DEFAULT_PARAMETERS,
) -> float:
    """Predicted recall probability after `elapsed_days` (fractional; negative counts as 0).

    Lies in [1e-5, 1 - 1e-5]: at zero elapsed time it is 1 - 1e-5, not exactly 1.
    """
    _require_finite(elapsed_days=elapsed_days)
    _require_finite_state(state)
    return _forgetting_curve_parts(parameters, elapsed_days, state)[0]


def initial_state(grade: Grade, parameters: Sequence[float] = DEFAULT_PARAMETERS) -> MemoryState:
    """Memory state after the first ever review of an item."""
    grade = Grade(grade)
    stability = _clamp(parameters[grade - 1], STABILITY_MIN, STABILITY_MAX)
    return MemoryState(
        stability=stability,
        difficulty=_clamp(initial_difficulty(parameters, grade), DIFFICULTY_MIN, DIFFICULTY_MAX),
        stability_fast=_clamp(stability * 0.8, STABILITY_MIN, STABILITY_MAX),
    )


def initial_difficulty(parameters: Sequence[float], grade: int) -> float:
    # Unclamped on purpose: the Easy value (below 1 with the defaults) is the mean-reversion
    # target of every difficulty update.
    return parameters[4] - math.exp(parameters[5] * (grade - 1)) + 1.0


def _next_difficulty(
    parameters: Sequence[float], difficulty: float, grade: int, retention: float
) -> float:
    difficulty_change = -parameters[6] * (grade - 3.0)
    if grade == Grade.AGAIN:
        difficulty_change *= retention + 0.1
    damped = difficulty + (10.0 - difficulty) * difficulty_change / 9.0
    reverted = 0.01 * initial_difficulty(parameters, Grade.EASY) + 0.99 * damped
    return _clamp(reverted, DIFFICULTY_MIN, DIFFICULTY_MAX)


def _next_stability(
    parameters: Sequence[float],
    stability: float,
    difficulty: float,
    retention: float,
    grade: int,
    block: int,
) -> float:
    """Stability update shared by the slow and fast stabilities (`stability_for_set_scalar`)."""
    hard_penalty = parameters[block + 6] if grade == Grade.HARD else 1.0
    easy_bonus = parameters[block + 7] if grade == Grade.EASY else 1.0
    stability_after_lapse = (
        parameters[block + 3]
        * ((stability + 1.0) ** parameters[block + 4] - 1.0)
        * math.exp((1.0 - retention) * parameters[block + 5])
    )
    # Never let a review lower stability below the post-lapse value, nor a lapse raise it.
    lapse_capped = min(stability, stability_after_lapse)
    growth = (
        math.exp(parameters[block] - 1.5)
        * (11.0 - difficulty)
        * stability ** (-parameters[block + 1])
        * (math.exp((1.0 - retention) * parameters[block + 2]) - 1.0)
        * hard_penalty
        * easy_bonus
        + 1.0
    )
    after_success = max(lapse_capped, stability * growth)
    new_stability = after_success if grade > Grade.AGAIN else lapse_capped
    return _clamp(new_stability, STABILITY_MIN, STABILITY_MAX)


def next_state(
    state: MemoryState,
    elapsed_days: float,
    grade: Grade,
    parameters: Sequence[float] = DEFAULT_PARAMETERS,
) -> MemoryState:
    """Memory state after a review graded `grade`, `elapsed_days` after the previous review.

    `elapsed_days` is fractional (seconds / 86400); same-day repeats use the same formula.
    The incoming state is clamped to the stability and difficulty bounds first, as in
    `FSRS::step`. Use `initial_state` for an item's first review.
    """
    grade = Grade(grade)
    _require_finite(elapsed_days=elapsed_days)
    _require_finite_state(state)
    state = _clamped_state(state)
    elapsed_days = max(elapsed_days, 0.0)
    retention = retrievability(state, elapsed_days, parameters)
    new_stability = _next_stability(
        parameters, state.stability, state.difficulty, retention, grade, SLOW_STABILITY_BLOCK
    )
    # The fast stability is updated from the short-term curve's recall alone.
    stability_fast = state.stability_fast
    decay_fast, factor_fast = _fast_curve_shape(parameters, stability_fast)
    retention_fast = (1.0 + factor_fast * (elapsed_days / stability_fast)) ** decay_fast
    new_stability_fast = _next_stability(
        parameters, stability_fast, state.difficulty, retention_fast, grade, FAST_STABILITY_BLOCK
    )
    if grade == Grade.AGAIN:
        new_stability_fast = min(new_stability_fast, new_stability * 0.8)
    return MemoryState(
        stability=new_stability,
        difficulty=_next_difficulty(parameters, state.difficulty, grade, retention),
        stability_fast=_clamp(new_stability_fast, STABILITY_MIN, STABILITY_MAX),
    )


def _interval_by_bisection(
    parameters: Sequence[float], state: MemoryState, desired_retention: float
) -> float:
    low = 0.0
    high = max(state.stability, state.stability_fast, 1.0)
    while retrievability(state, high, parameters) > desired_retention and high < STABILITY_MAX:
        high = min(high * 2.0, STABILITY_MAX)
    for _ in range(BISECTION_ITERATIONS):
        middle = (low + high) * 0.5
        if retrievability(state, middle, parameters) > desired_retention:
            low = middle
        else:
            high = middle
    return _clamp((low + high) * 0.5, 0.0, STABILITY_MAX)


def interval_for_retention(
    state: MemoryState,
    desired_retention: float,
    parameters: Sequence[float] = DEFAULT_PARAMETERS,
) -> float:
    """Fractional days until retrievability falls to `desired_retention`.

    `desired_retention` is clamped to [0.0001, 0.9999]; at 0.9999 the answer is 0. Solved by
    Newton's method on log(time) with a bisection fallback, as in
    `fsrs7_next_interval_scalar_for_state`. Returns exactly 36500.0 when retrievability is
    still above `desired_retention` at that bound.
    """
    _require_finite(desired_retention=desired_retention)
    _require_finite_state(state)
    interval = _solve_interval(parameters, state, desired_retention)
    # Both solvers approach the bound from below and stop a rounding error short of it.
    return STABILITY_MAX if interval >= STABILITY_MAX * (1.0 - 1e-9) else interval


def _solve_interval(
    parameters: Sequence[float], state: MemoryState, desired_retention: float
) -> float:
    desired_retention = _clamp(desired_retention, DESIRED_RETENTION_MIN, DESIRED_RETENTION_MAX)
    if desired_retention >= DESIRED_RETENTION_MAX:
        return 0.0
    state = _clamped_state(state)
    min_log_time = math.log(INTERVAL_MIN_DAYS)
    max_log_time = math.log(STABILITY_MAX)
    log_time = math.log(max(state.stability, state.stability_fast, INTERVAL_MIN_DAYS))
    for _ in range(NEWTON_ITERATIONS):
        log_time = _clamp(log_time, min_log_time, max_log_time)
        time = _clamp(math.exp(log_time), INTERVAL_MIN_DAYS, STABILITY_MAX)
        retention, derivative = _forgetting_curve_parts(parameters, time, state)
        # d retention / d log(time), kept strictly negative; steps limited to a factor e^4.
        slope = min(derivative * time, -1e-12)
        log_time -= _clamp((retention - desired_retention) / slope, -4.0, 4.0)
        if not math.isfinite(log_time):
            return _interval_by_bisection(parameters, state, desired_retention)
    interval = _clamp(math.exp(log_time), 0.0, STABILITY_MAX)
    retention = retrievability(state, interval, parameters)
    if math.isfinite(retention) and abs(retention - desired_retention) <= NEWTON_ACCEPT_TOLERANCE:
        return interval
    return _interval_by_bisection(parameters, state, desired_retention)
