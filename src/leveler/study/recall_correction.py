"""How the reader's own answers differ from the recall FSRS forecasts, for the forecast of the
coming reviews.

The time of every showing is FSRS's alone (`card_timing.py`). But how many showings come depends on
how often a card is really passed, and there the log can say more than the default FSRS. With R the
forecast recall at a showing, the chance of a pass is taken as

    logistic(logit(R) + shift)

with one shift for each kind of showing: a repeat on the day of the word's first card, a repeat on a
later day, and the first showing of a day (the first card of a word that had a memory before it is
one of these). Each is the shift that fits the answers best, with
a normal prior around no shift (`PRIOR_DEVIATION`), so that a new reader has FSRS's own forecast.
It is no
larger than `FARTHEST`, and is rounded, so that one answer more does not change every forecast.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from leveler.study.state import Card
from leveler.study.word_memory import Step

PRIOR_DEVIATION = 0.5
STEP = 0.1
FARTHEST = 1.5  # a log that says more than this has another cause than the reader's memory

FIRST_DAY_REPEAT, LATER_REPEAT, NEW_DAY = range(3)  # the kinds of showing


@dataclass(frozen=True)
class RecallCorrection:
    shifts: tuple[float, float, float] = (0.0, 0.0, 0.0)  # by kind, in log odds

    def passed(self, recall: np.ndarray, kind: np.ndarray) -> np.ndarray:
        """The chance of a pass at each showing."""
        odds = recall / (1 - recall) * np.exp(np.array(self.shifts)[kind])
        return odds / (1 + odds)

    @classmethod
    def from_cards(cls, cards: Iterable[Card], steps: Mapping[str, Step]) -> RecallCorrection:
        """From every card answer whose word had a memory before it. `steps`: what each event did to
        its word's memory, by its id."""
        seen: tuple[list, list, list] = ([], [], [])
        for card in cards:
            earlier_day, first_day = None, card.answers[0].study_day
            for answer in card.answers:
                kind = NEW_DAY
                if answer.study_day == earlier_day:
                    kind = FIRST_DAY_REPEAT if answer.study_day == first_day else LATER_REPEAT
                earlier_day = answer.study_day
                step = steps.get(answer.event_id)
                if step is not None and step.recall is not None:
                    seen[kind].append((step.recall, answer.passed))
        return cls(tuple(_shift(np.array(rows, dtype=float).reshape(-1, 2)) for rows in seen))


def _shift(rows: np.ndarray) -> float:
    """The most likely shift given (forecast recall, passed) rows, by bisection on the slope."""
    odds, passed = rows[:, 0] / (1 - rows[:, 0]), rows[:, 1]
    low, high = -FARTHEST, FARTHEST
    for _ in range(40):
        shift = (low + high) / 2
        shifted = odds * np.exp(shift)
        too_low = (passed - shifted / (1 + shifted)).sum() - shift / PRIOR_DEVIATION**2 > 0
        low, high = (shift, high) if too_low else (low, shift)
    return round(round(low / STEP) * STEP, 2)
