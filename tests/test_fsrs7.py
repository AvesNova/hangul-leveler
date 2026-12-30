"""Tests for the FSRS-7 port in leveler.scheduling.fsrs7."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from leveler.scheduling.fsrs7 import (
    DEFAULT_PARAMETERS,
    Grade,
    MemoryState,
    clip_parameters,
    initial_state,
    interval_for_retention,
    next_state,
    retrievability,
)
from leveler.scheduling.fsrs7_arrays import (
    MemoryStates,
    intervals_for_retention,
    next_states,
    retrievabilities,
)

MINUTE = 1.0 / 1440.0

# Reference vectors from the fsrs-rs v7.0.0 doctest of `FSRS::next_states` (src/inference.rs,
# commit 47b8a16fd7c670ba25c5a06dfd46609d8d212046): a new card with default parameters and
# desired retention 0.9. Values are (stability, difficulty, stability_fast, interval in days).
# fsrs-rs computes in float32 and this port in float64, hence the relative tolerance.
FSRS_RS_FIRST_REVIEW = {
    Grade.AGAIN: (0.1104, 6.1686, 0.08832, 3.8275626e-5),
    Grade.HARD: (2.2395, 5.261278, 1.7916001, 0.5974598),
    Grade.GOOD: (3.9221, 3.5307243, 3.13768, 4.7777247),
    Grade.EASY: (11.7841, 1.0, 9.427279, 53.869392),
}
FLOAT32_TOLERANCE = 1e-5


@pytest.mark.parametrize("grade", list(Grade))
def test_first_review_matches_fsrs_rs(grade: Grade) -> None:
    stability, difficulty, stability_fast, interval = FSRS_RS_FIRST_REVIEW[grade]
    state = initial_state(grade)
    assert state.stability == pytest.approx(stability, rel=FLOAT32_TOLERANCE)
    assert state.difficulty == pytest.approx(difficulty, rel=FLOAT32_TOLERANCE)
    assert state.stability_fast == pytest.approx(stability_fast, rel=FLOAT32_TOLERANCE)
    assert interval_for_retention(state, 0.9) == pytest.approx(interval, rel=FLOAT32_TOLERANCE)


def test_s90_hits_ninety_percent() -> None:
    """fsrs-rs test_s90_fsrs7_hits_90_retrievability (src/inference_v7.rs)."""
    state = MemoryState(stability=10.0, difficulty=5.0, stability_fast=8.0)
    interval = interval_for_retention(state, 0.9)
    assert abs(retrievability(state, interval) - 0.9) <= 1e-3


def test_retrievability_does_not_depend_on_w20() -> None:
    """fsrs-rs test_fsrs7_retrievability_does_not_depend_on_w20 (src/inference_v7.rs)."""
    state = MemoryState(stability=12.0, difficulty=5.0, stability_fast=9.6)
    low, high = list(DEFAULT_PARAMETERS), list(DEFAULT_PARAMETERS)
    low[20], high[20] = 0.001, 5.0
    assert retrievability(state, 10.0, clip_parameters(low)) == pytest.approx(
        retrievability(state, 10.0, clip_parameters(high)), abs=1e-7
    )


def test_default_parameters_are_inside_the_clip_bounds() -> None:
    assert len(DEFAULT_PARAMETERS) == 34
    assert clip_parameters(DEFAULT_PARAMETERS) == list(DEFAULT_PARAMETERS)


# Reference output of fsrs-rs v7.0.0 itself for multi-review histories: same-day repeats seconds
# to minutes apart, Again then relearn, long Good/Hard/Easy streaks, lapses, long gaps and random
# histories. Produced by the small Rust program in tests/data/fsrs7/oracle/ (see README.md
# there); the file's header records how. The reference computes in float32, so the tolerance is
# its rounding: larger for histories that touch the 1e-4-day stability floor.
REFERENCE_VECTORS = json.loads(
    (Path(__file__).parent / "data" / "fsrs7" / "reference_vectors.json").read_text()
)
REFERENCE_HISTORIES = {entry["name"]: entry for entry in REFERENCE_VECTORS["histories"]}


def _reference_tolerance(entry: dict) -> float:
    lowest_stability = min(min(state[0], state[2]) for state in entry["states"])
    return 1e-4 if lowest_stability >= 0.01 else 2e-3


@pytest.mark.parametrize("name", list(REFERENCE_HISTORIES))
def test_history_matches_fsrs_rs(name: str) -> None:
    entry = REFERENCE_HISTORIES[name]
    tolerance = _reference_tolerance(entry)
    (first_grade, _), *later_reviews = entry["history"]
    state = initial_state(Grade(first_grade))
    states = [state]
    for grade, elapsed_days in later_reviews:
        state = next_state(state, elapsed_days, Grade(grade))
        states.append(state)
    actual_states = [[item.stability, item.difficulty, item.stability_fast] for item in states]
    for actual, expected in zip(actual_states, entry["states"], strict=True):
        assert actual == pytest.approx(expected, rel=tolerance)
    intervals = [
        interval_for_retention(state, retention)
        for retention in REFERENCE_VECTORS["desired_retentions"]
    ]
    assert intervals == pytest.approx(entry["intervals"], rel=tolerance)
    recall = [retrievability(state, days) for days in REFERENCE_VECTORS["retrievability_days"]]
    assert recall == pytest.approx(entry["retrievability"], rel=tolerance)


def test_reference_vectors_cover_the_structured_histories() -> None:
    names = set(REFERENCE_HISTORIES)
    assert {f"port_{name}" for name in ("same_day_minutes", "long_good_streak")} <= names
    assert {"sameday_zero_gap_x30_good", "good_streak_40", "lapse_after_streak_40"} <= names
    assert len(names) > 100


STATES = [
    initial_state(grade) for grade in Grade
] + [
    MemoryState(stability=stability, difficulty=difficulty, stability_fast=stability_fast)
    for stability in (0.01, 1.0, 30.0, 3000.0)
    for difficulty in (1.0, 5.0, 10.0)
    for stability_fast in (0.001, 1.0, 100.0)
]  # fmt: skip
ELAPSED_DAYS = [0.0, 1 / 86400, MINUTE, 10 * MINUTE, 0.5, 1.0, 7.0, 100.0, 5000.0]


def test_retrievability_is_one_at_zero_and_decreases() -> None:
    for state in STATES:
        # The reference squeezes retrievability into [1e-5, 1 - 1e-5].
        assert retrievability(state, 0.0) == pytest.approx(1.0 - 1e-5, abs=1e-12)
        values = [retrievability(state, elapsed_days) for elapsed_days in ELAPSED_DAYS]
        assert all(later < earlier for earlier, later in zip(values, values[1:], strict=False))
        assert all(1e-5 <= value <= 1.0 - 1e-5 for value in values)


def test_again_never_gives_more_stability_than_good() -> None:
    for state in STATES:
        for elapsed_days in ELAPSED_DAYS:
            after_again = next_state(state, elapsed_days, Grade.AGAIN)
            after_good = next_state(state, elapsed_days, Grade.GOOD)
            assert after_again.stability <= after_good.stability
            assert after_again.stability_fast <= after_good.stability_fast
            assert after_again.stability_fast <= 0.8 * after_again.stability + 1e-12


def test_interval_for_retention_inverts_retrievability() -> None:
    for state in STATES:
        for desired_retention in (0.5, 0.8, 0.9, 0.97):
            interval = interval_for_retention(state, desired_retention)
            assert 0.0 < interval <= 36500.0
            if retrievability(state, 36500.0) > desired_retention:
                # The long-term curve has a heavy tail: with the defaults, high-stability states
                # stay above 50% (some above 80%) for the whole 100-year cap.
                assert interval == 36500.0
            else:
                assert retrievability(state, interval) == pytest.approx(desired_retention, abs=1e-3)


def test_interval_shortens_as_desired_retention_rises() -> None:
    state = initial_state(Grade.GOOD)
    intervals = [interval_for_retention(state, retention) for retention in (0.7, 0.8, 0.9, 0.95)]
    assert intervals == sorted(intervals, reverse=True)
    assert interval_for_retention(state, 0.99999) == 0.0


def test_states_stay_in_bounds_and_finite() -> None:
    for state in STATES:
        for elapsed_days in ELAPSED_DAYS:
            for grade in Grade:
                updated = next_state(state, elapsed_days, grade)
                assert 0.0001 <= updated.stability <= 36500.0
                assert 0.0001 <= updated.stability_fast <= 36500.0
                assert 1.0 <= updated.difficulty <= 10.0
                assert all(
                    math.isfinite(value)
                    for value in (updated.stability, updated.difficulty, updated.stability_fast)
                )


def test_unreachable_retention_returns_exactly_the_cap() -> None:
    state = MemoryState(stability=3000.0, difficulty=5.0, stability_fast=100.0)
    assert retrievability(state, 36500.0) > 0.8
    assert interval_for_retention(state, 0.8) == 36500.0


NON_FINITE = [math.nan, math.inf, -math.inf]


@pytest.mark.parametrize("bad_value", NON_FINITE)
def test_non_finite_inputs_are_rejected(bad_value: float) -> None:
    good_state = initial_state(Grade.GOOD)
    bad_states = [
        MemoryState(stability=bad_value, difficulty=5.0, stability_fast=1.0),
        MemoryState(stability=1.0, difficulty=bad_value, stability_fast=1.0),
        MemoryState(stability=1.0, difficulty=5.0, stability_fast=bad_value),
    ]
    with pytest.raises(ValueError):
        next_state(good_state, bad_value, Grade.GOOD)
    with pytest.raises(ValueError):
        retrievability(good_state, bad_value)
    with pytest.raises(ValueError):
        interval_for_retention(good_state, bad_value)
    for bad_state in bad_states:
        with pytest.raises(ValueError):
            next_state(bad_state, 1.0, Grade.GOOD)
        with pytest.raises(ValueError):
            retrievability(bad_state, 1.0)
        with pytest.raises(ValueError):
            interval_for_retention(bad_state, 0.9)


def test_same_timestamp_review_keeps_stability_but_lowers_difficulty() -> None:
    """Documents why callers must deduplicate reviews that share a timestamp."""
    state = next_state(initial_state(Grade.GOOD), 3.0, Grade.GOOD)
    repeated = next_state(state, 0.0, Grade.GOOD)
    # Retrievability at zero elapsed time is 1 - 1e-5, not 1, so stability creeps up slightly.
    assert repeated.stability == pytest.approx(state.stability, rel=1e-3)
    assert repeated.stability_fast == state.stability_fast
    assert repeated.difficulty < state.difficulty


def test_the_equations_on_arrays_are_the_scalar_ones() -> None:
    generator = np.random.default_rng(1)
    stabilities = np.exp(generator.uniform(-9, 10, (2, 500)))
    states = [
        MemoryState(slow, difficulty, fast)
        for slow, fast, difficulty in zip(*stabilities, generator.uniform(1, 10, 500), strict=True)
    ]
    elapsed, passed = np.exp(generator.uniform(-9, 6, 500)), generator.random(500) < 0.5
    arrays = MemoryStates.of(states)
    recall = [retrievability(state, days) for state, days in zip(states, elapsed, strict=True)]
    assert retrievabilities(arrays, elapsed) == pytest.approx(recall, abs=1e-12)
    intervals = [interval_for_retention(state, 0.8) for state in states]
    assert intervals_for_retention(arrays, 0.8) == pytest.approx(intervals, rel=1e-6)
    after = next_states(arrays, elapsed, passed)
    for number, state in enumerate(states):
        grade = Grade.GOOD if passed[number] else Grade.AGAIN
        expected = next_state(state, elapsed[number], grade)
        for name in ("stability", "difficulty", "stability_fast"):
            assert getattr(after, name)[number] == pytest.approx(getattr(expected, name), rel=1e-9)
    with pytest.raises(ValueError, match="not finite"):
        MemoryStates.of([MemoryState(math.nan, 5.0, 1.0)])
