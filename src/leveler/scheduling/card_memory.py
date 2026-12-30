"""The scheduler around the FSRS-7 memory model: grades and the due time.

FSRS-7 (`leveler.scheduling.fsrs7`) is used as it is, with its default parameters: no minimum
interval and no maximum beyond its own 36500-day bound. Elapsed time is the real time between
reviews in fractional days. How a word's memory follows from what happened to it is in
`study/word_memory.py`; here a memory gets its due time. Only the due time is fuzzed, the way Anki
fuzzes intervals, so the next card is not predictable; the memory state never sees the fuzz.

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

from leveler.learner.observations import FOUR_BUTTON_ANSWERS, SECOND_TAPS
from leveler.learner.reading_evidence import CHECK, NO_TAP, TAP
from leveler.scheduling.fsrs7 import (
    STABILITY_MAX,
    Grade,
    MemoryState,
    interval_for_retention,
)

SECONDS_PER_DAY = 86_400.0
FUZZ_FROM_DAYS = 2.5
# (from, to, share): the share of the part of the interval between `from` and `to` days.
FUZZ_RANGES = ((2.5, 7.0, 0.15), (7.0, 20.0, 0.10), (20.0, float("inf"), 0.05))

# None: read without a tap, a part of a review (`knowledge_start.after_untapped_reading`)
READING_GRADES = {NO_TAP: None, CHECK: Grade.HARD, TAP: Grade.AGAIN}


def card_grade(first_tap: str, second_tap: str) -> Grade:
    """The scheduler grade of a card from its two taps (the first of unknown / familiar / guess
    / known, the second, after the meaning, of unknown / known): known then known is Good,
    guess then known is Hard, everything else is Again. The second tap can lower the grade the
    first tap claims and never raise it. Never Easy. Raises ValueError for any other tap."""
    if first_tap not in FOUR_BUTTON_ANSWERS or second_tap not in SECOND_TAPS:
        raise ValueError(f"not the taps of a card: {first_tap!r} then {second_tap!r}")
    if second_tap != "known":
        return Grade.AGAIN
    return {"known": Grade.GOOD, "guess": Grade.HARD}.get(first_tap, Grade.AGAIN)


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
    """The place in the scheduler of a word the blocks chose, after its latest event."""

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


def scheduled(
    state: MemoryState, clock: datetime, desired_retention: float, fuzz_draw: float
) -> CardMemory:
    """The place in the scheduler of a memory whose clock stands at `clock`: due when its recall
    falls to `desired_retention`, moved by the fuzz. `fuzz_draw` is a uniform number in [0, 1) that
    places the due time inside the fuzz range."""
    interval_days = interval_for_retention(state, desired_retention)
    fuzzed = fuzzed_interval(interval_days, fuzz_draw)
    return CardMemory(state, clock, interval_days, fuzzed, clock + timedelta(days=fuzzed))
