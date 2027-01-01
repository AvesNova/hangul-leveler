"""The chance that a word the reader does not know is looked up at its k-th meeting from now.

    c(k) = sigmoid(level + slope * ln k),    k = 1, 2, ...

fitted on the reader's own later meetings: a word's first tap in a book says it was not known, and
each later meeting of the word in that book is a yes/no outcome (looked up again or not) at
k = 1, 2, ... after that tap. A book's own words (names) are left out, as none is ever taught. A
check ("just checking") is no lookup: the word was known. The
fit is a logistic regression with a small ridge (`RIDGE`) on both numbers, so a reader with no such
meetings has c = 1/2 at every k.

What it assumes: a word picked as unknown today loses its lookups at later meetings the way a word
that was just looked up does.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from leveler.learner.own_words import is_own
from leveler.learner.reading_evidence import GLOSSED, TAP
from leveler.learner.rolling_origin import BookOccurrence

RIDGE = 0.01
LONGEST_COUNT = 20_000  # more meetings of one word than any book holds


@dataclass(frozen=True)
class LookupCurve:
    level: float
    slope: float

    def cumulative(self) -> np.ndarray:
        """Expected lookups in the first 0, 1, ..., `LONGEST_COUNT` meetings."""
        count = np.arange(1, LONGEST_COUNT + 1)
        return np.concatenate([[0.0], np.cumsum(expit(self.level + self.slope * np.log(count)))])

    @classmethod
    def fit(cls, meetings: Sequence[tuple[int, bool]]) -> LookupCurve:
        """From (k, looked up again) of every meeting after a word's first tap."""
        if not meetings:
            return cls(0.0, 0.0)
        log_count = np.log([count for count, _ in meetings])
        looked_up = np.array([outcome for _, outcome in meetings], dtype=float)

        def loss(parameters: np.ndarray) -> float:
            logits = parameters[0] + parameters[1] * log_count
            return float(
                np.logaddexp(0, logits).sum() - looked_up @ logits + RIDGE * parameters @ parameters
            )

        level, slope = minimize(loss, np.zeros(2)).x
        return cls(float(level), float(slope))


def meetings_after_first_tap(
    texts: Mapping[str, Sequence[BookOccurrence]],
) -> list[tuple[int, bool]]:
    """(k, looked up again) of every meeting with an outcome after a word's first tap in the
    same book, each book's occurrences in reading order (`rolling_origin.book_texts`)."""
    found = []
    for text in texts.values():
        since_first_tap: dict[str, int] = {}
        for occurrence in text:
            word = occurrence.unit.word
            if occurrence.outcome == GLOSSED or is_own(word):
                continue
            tapped = occurrence.outcome == TAP
            if word in since_first_tap:
                since_first_tap[word] += 1
                found.append((since_first_tap[word], tapped))
            elif tapped:
                since_first_tap[word] = 0
    return found
