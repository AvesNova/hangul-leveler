"""FSRS-7 with two additions: a first state that knows what the learner model knew about the word,
and an untapped reading that counts as part of a review.

First state. FSRS starts every word from its first grade alone. Here the first stability is also
scaled by the learner model's reading forecast q, the chance that the word is read without being
looked up, as forecast from just before the reader saw the word's answer for the first time, on a
card, in a quiz or by a tap while reading. All that was seen of the word until then is in q: its
front-only tests, which are no reviews because they show no answer, and its readings without a tap.
The first sight itself is not.

    S = S_grade * exp(shift + slope * logit(q)),   S_fast = 0.8 S,   difficulty = that of the grade

with q kept within 1% and 99%, and one pair (shift, slope) for a passed first sight and one for a
failed one (`KnowledgeStart`). The four numbers are fitted on a reader's own history and are read
from the private data checkout.

Untapped reading. A word read without a tap was perhaps recalled and perhaps not looked at. With
R the recall just before and a = `READING_WEIGHT`, the reading counts as the share

    g = a R / (1 - a + a R)

of a review graded Good: a is the chance that the reader really tried to recall the word, a failed
try always ends in a tap, and g is then the chance of a recall given that there was no tap. The
state moves that share of the way to the state after the review (stabilities on a log scale,
difficulty on its own) and the clock moves that share of the elapsed time, so a reading that counts
for nothing leaves the forecast as it was. A lookup ("tap") is a whole review graded Again and "just
checking" a whole one graded Hard (`scheduling/card_memory.py`).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from leveler.scheduling.fsrs7 import (
    STABILITY_MAX,
    STABILITY_MIN,
    Grade,
    MemoryState,
    initial_state,
    next_state,
    retrievability,
)

READING_WEIGHT = 0.8
_LEAST_CHANCE, _GREATEST_CHANCE = 0.01, 0.99
START_FILE = "card_start.json"  # in the learner folder of the private data checkout


@dataclass(frozen=True)
class KnowledgeStart:
    """How the first stability depends on the reading forecast (module docstring)."""

    passed_shift: float
    passed_slope: float
    failed_shift: float
    failed_slope: float

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError(f"{name} must be a number, got {value!r}")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value!r}")

    @classmethod
    def load(cls, path: Path) -> KnowledgeStart:
        """From a JSON object with exactly the four fields."""
        fields = json.loads(path.read_text(encoding="utf-8"))
        if set(fields) != set(cls.__dataclass_fields__):
            raise ValueError(f"{path}: not the four numbers of a card's start: {sorted(fields)}")
        return cls(**fields)

    def first_state(self, grade: Grade, read_without_lookup: float) -> MemoryState:
        """The memory after the first sight of a word's answer. `read_without_lookup`: 1 minus the
        learner model's forecast of a lookup if the word is met now, with its meetings so far
        (`StrengthLearner.reading_outcomes`), made with the evidence from before the sight."""
        if not 0.0 <= read_without_lookup <= 1.0:
            raise ValueError(f"not a chance: {read_without_lookup!r}")
        chance = min(max(read_without_lookup, _LEAST_CHANCE), _GREATEST_CHANCE)
        failed = grade == Grade.AGAIN
        shift = self.failed_shift if failed else self.passed_shift
        slope = self.failed_slope if failed else self.passed_slope
        plain = initial_state(grade)
        stability = plain.stability * math.exp(shift + slope * math.log(chance / (1 - chance)))
        stability = min(max(stability, STABILITY_MIN), STABILITY_MAX)
        return MemoryState(stability, plain.difficulty, max(0.8 * stability, STABILITY_MIN))


def after_untapped_reading(
    state: MemoryState, last_review: datetime, read_at: datetime
) -> tuple[MemoryState, datetime]:
    """The memory after a reading without a tap at `read_at`, and the time its clock then stands
    at: between `last_review` and `read_at`, not the time of the reading."""
    elapsed = read_at - last_review
    if elapsed.total_seconds() < 0:
        raise ValueError("a reading before the clock of the memory it is applied to")
    elapsed_days = elapsed.total_seconds() / 86_400.0
    recall = retrievability(state, elapsed_days)
    share = READING_WEIGHT * recall / (1 - READING_WEIGHT + READING_WEIGHT * recall)
    reviewed = next_state(state, elapsed_days, Grade.GOOD)

    def between(before: float, after: float) -> float:
        return before * (after / before) ** share

    return (
        MemoryState(
            between(state.stability, reviewed.stability),
            state.difficulty + share * (reviewed.difficulty - state.difficulty),
            between(state.stability_fast, reviewed.stability_fast),
        ),
        last_review + elapsed * share,
    )
