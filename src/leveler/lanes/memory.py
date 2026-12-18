"""The scheduler around the FSRS-7 memory model: grades, the state update, the due time.

FSRS-7 (`leveler.scheduling.fsrs7`) is used as it is, with its default parameters: no minimum
interval and no maximum beyond its own 36500-day bound. Elapsed time is the real time between
reviews in fractional days. Only the due time is fuzzed, the way Anki fuzzes intervals, so the
next card is not predictable; the memory state never sees the fuzz.

Fuzz rule: the delta of Anki's `fuzz_delta` and `FUZZ_RANGES` (`rslib/src/scheduler/states/
fuzz.rs`, read on 2026-12-16; only the rule is taken, no code). An interval under 2.5 days is
not fuzzed; otherwise the due interval is uniform within plus or minus
delta = 1 day + 15% of the part of the interval between 2.5 and 7 days + 10% of the part
between 7 and 20 days + 5% of the part above 20 days.
Difference from Anki: it rounds the two bounds to whole days and draws a whole day between
them; here cards fall due at any time of day, so the draw is continuous between the bounds.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from leveler.learner.observations import MATCH_GRADES
from leveler.learner.reading_evidence import CHECK, NO_TAP, TAP
from leveler.scheduling.fsrs7 import (
    STABILITY_MAX,
    Grade,
    MemoryState,
    initial_state,
    interval_for_retention,
    next_state,
)

SECONDS_PER_DAY = 86_400.0
FUZZ_FROM_DAYS = 2.5
# (from, to, share): the share of the part of the interval between `from` and `to` days.
FUZZ_RANGES = ((2.5, 7.0, 0.15), (7.0, 20.0, 0.10), (20.0, float("inf"), 0.05))

READING_GRADES = {NO_TAP: Grade.GOOD, CHECK: Grade.HARD, TAP: Grade.AGAIN}

# The two answers of a card in recall format, given after the meaning was shown.
RECALLED_DID_NOT_KNOW = "did_not_know"
RECALLED_KNEW = "knew"
# Each with the text of its button, in the order the buttons stand: the positive answer on the
# left, as on every other screen (know / familiar / new, matched / missed).
RECALL_ANSWER_LABELS = {RECALLED_KNEW: "Knew it", RECALLED_DID_NOT_KNOW: "Didn't know"}
RECALL_ANSWERS = tuple(RECALL_ANSWER_LABELS)


def card_grade(answer: str, self_grade: str) -> Grade:
    """The scheduler grade of a card in first-meeting format: "know" then "match" (known, then
    right) is Good; every other combination, familiar then recognized included, is Again.
    Never Hard or Easy."""
    return Grade.GOOD if answer == "know" and self_grade == MATCH_GRADES[1] else Grade.AGAIN


def recall_grade(recalled: str) -> Grade:
    """The scheduler grade of a card in recall format: "knew" is Good, "did_not_know" Again."""
    return Grade.GOOD if recalled == RECALLED_KNEW else Grade.AGAIN


def fuzz_delta(interval_days: float) -> float:
    """Half the width, in days, of the range the due interval is drawn from (0: no fuzz)."""
    if interval_days < FUZZ_FROM_DAYS:
        return 0.0
    return 1.0 + sum(
        share * max(min(interval_days, end) - start, 0.0) for start, end, share in FUZZ_RANGES
    )


def fuzzed_interval(interval_days: float, draw: float) -> float:
    """The due interval for a uniform `draw` in [0, 1): `interval_days` moved by up to
    `fuzz_delta` either way, never past the model's 36500-day bound."""
    delta = fuzz_delta(interval_days)
    return min(interval_days + (2.0 * draw - 1.0) * delta, STABILITY_MAX)


@dataclass(frozen=True)
class CardMemory:
    """A word's place in the scheduler after its latest review."""

    state: MemoryState
    last_review: datetime
    interval_days: float  # what FSRS-7 gave for the desired retention
    fuzzed_interval_days: float  # what the due time uses
    due: datetime

    def to_dict(self) -> dict:
        return {
            "stability": self.state.stability,
            "difficulty": self.state.difficulty,
            "stability_fast": self.state.stability_fast,
            "last_review": self.last_review.isoformat(),
            "interval_days": self.interval_days,
            "fuzzed_interval_days": self.fuzzed_interval_days,
            "due": self.due.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> CardMemory:
        return cls(
            MemoryState(data["stability"], data["difficulty"], data["stability_fast"]),
            datetime.fromisoformat(data["last_review"]),
            data["interval_days"],
            data["fuzzed_interval_days"],
            datetime.fromisoformat(data["due"]),
        )


def review(
    memory: CardMemory | None,
    grade: Grade,
    at: datetime,
    desired_retention: float,
    fuzz_draw: float,
) -> tuple[CardMemory, float | None]:
    """The memory after a review graded `grade` at `at`, and the elapsed days fed to the model
    (None for a first review, which creates the state with `initial_state`). `fuzz_draw` is a
    uniform number in [0, 1) that places the due time inside the fuzz range."""
    if memory is None:
        elapsed_days = None
        state = initial_state(grade)
    else:
        elapsed_days = (at - memory.last_review).total_seconds() / SECONDS_PER_DAY
        state = next_state(memory.state, elapsed_days, grade)
    interval_days = interval_for_retention(state, desired_retention)
    fuzzed = fuzzed_interval(interval_days, fuzz_draw)
    return CardMemory(state, at, interval_days, fuzzed, at + timedelta(days=fuzzed)), elapsed_days
