"""Gain and value per second of testing, teaching and reviewing a word.

A meeting is one time the reader comes across a word, a days from now. An action on the word
raises the chance that the word is understood at that meeting by `rise(a)`. Its gain is

    G = sum over the future meetings m of  weight(m) * D(a_m) * rise(a_m),    D(a) = 2^(-a / H)

with H the half-life of the discount: understood meetings, a later one counting less. The weight
of a meeting is how much a reader who does not know the word loses there: the chance c(k) that an
unknown word is looked up at its k-th meeting from now (`lookup_curve.py`). It falls with k,
because the meetings themselves teach the word.

Meetings come from the unread rest of the book, dated by the reading pace, and from Korean outside
the app, a steady rate. The reader is taken to be the same in both and only the words differ, so
the two share one count k.

Both are put on one grid of days (`STEP_EDGES`) as expected numbers: a step in which the word's
count goes from k to k + n is worth the area under the curve there, at the middle of the step.

Teaching a word (`TeachingCourse.rise`) is worth its gain only if the word is not known. With p
the chance known, seconds t, and t_failed and t_passed what a card of the word is forecast to take
in its first seven days after a failed and a passed first showing (`review_load.NewCardForecast`):

    test of a word:             gain (1 - p) G     seconds t_test + (1 - p) t_failed
    teaching after a failed
    test (p after that test):   gain (1 - p) G     seconds (1 - p) t_failed + p t_passed
    review of a card at recall R:                  seconds R r_passed + (1 - R) r_failed

with r the measured seconds of a review day of a card (`answer_times.py`).

The test's gain and seconds include the teaching that follows a failure: a test alone changes
nothing the reader knows. A review's rise is the forecast recall after it (averaged over passing
and failing) minus the forecast recall if it is skipped (`ReviewForecast.rise`).

Because the weight falls with k and a taught word takes days to learn, one more early meeting can
lower a teaching's gain a little: it uses up a high weight before the word is learned. More
meetings after all others never lower it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from leveler.scheduling.fsrs7 import (
    DEFAULT_PARAMETERS,
    Grade,
    MemoryState,
    next_state,
    recall_curve,
    retrievability,
)

DISCOUNT_HALF_LIFE_DAYS = 14.6  # an average look-ahead of 21 days
# After a failed review the card comes back within the session and is passed.
RELEARNING_GAP_DAYS = 5 / 1440
# The steps of the days ahead: quarter days for two weeks, days to day 60, then weeks. The last
# edge is two years, 50 half-lives; a meeting after it counts for nothing.
STEP_EDGES = np.concatenate(
    [np.arange(0, 14, 0.25), np.arange(14, 60, 1.0), np.arange(60, 60 + 96 * 7 + 1, 7.0)]
)
STEP_DAYS = (STEP_EDGES[1:] + STEP_EDGES[:-1]) / 2

# Days from now -> the rise in the chance understood at a meeting then.
type Rise = Callable[[np.ndarray], np.ndarray]


def discount(days: np.ndarray, half_life_days: float = DISCOUNT_HALF_LIFE_DAYS) -> np.ndarray:
    """D(a): what a meeting `days` from now counts for, against one now."""
    return np.exp2(-np.asarray(days, dtype=float) / half_life_days)


def expected_meetings(
    word_in_book: np.ndarray, days: np.ndarray, outside_per_day: np.ndarray
) -> np.ndarray:
    """(words, steps): the meetings expected of each word in each step of days. Meeting i in the
    book is of word number `word_in_book[i]`, `days[i]` days from now, in any order.
    `outside_per_day`, (words,): the rate outside the app."""
    word, days = np.asarray(word_in_book, dtype=int), np.asarray(days, dtype=float)
    outside = np.asarray(outside_per_day, dtype=float)
    if len(word) != len(days):
        raise ValueError("the words and the days of the meetings differ in number")
    if len(word) and (word.min() < 0 or word.max() >= len(outside)):
        raise ValueError("a meeting of a word that is not listed")
    if not np.isfinite(days).all() or (days < 0).any():
        raise ValueError("a meeting lies in the past or has no day")
    if not np.isfinite(outside).all() or (outside < 0).any():
        raise ValueError("a negative number of meetings outside")
    steps = len(STEP_DAYS)
    near = days < STEP_EDGES[-1]
    step = np.searchsorted(STEP_EDGES, days[near], side="right") - 1
    in_book = np.bincount(word[near] * steps + step, minlength=len(outside) * steps)
    return in_book.reshape(-1, steps) + outside[:, None] * np.diff(STEP_EDGES)


def expected_lookups(meetings: np.ndarray, cumulative_lookups: np.ndarray) -> np.ndarray:
    """(words, steps): the lookups expected of a reader who does not know the word, the rise of
    the cumulative lookup curve over the step's stretch of the word's count k. Meetings beyond the
    curve's reach (`LONGEST_COUNT`) count for nothing."""
    until = np.cumsum(meetings, axis=1)
    lookups = np.interp(until, np.arange(len(cumulative_lookups)), cumulative_lookups)
    return np.diff(lookups, axis=1, prepend=0.0)


def gain(
    lookups: np.ndarray, rise: Rise, half_life_days: float = DISCOUNT_HALF_LIFE_DAYS
) -> np.ndarray:
    """The gain of an action with this rise, for each row of `expected_lookups`."""
    return lookups @ (discount(STEP_DAYS, half_life_days) * rise(STEP_DAYS))


@dataclass(frozen=True)
class ActionValue:
    """The gain and the expected seconds of an action on each word (arrays, one entry each)."""

    gain: np.ndarray
    seconds: np.ndarray

    @property
    def per_second(self) -> np.ndarray:
        return self.gain / self.seconds


def _checked_chance(chance: np.ndarray) -> np.ndarray:
    chance = np.asarray(chance, dtype=float)
    if not ((chance >= 0) & (chance <= 1)).all():
        raise ValueError("a chance known outside 0 to 1")
    return chance


def value_of_test(
    chance_known: np.ndarray,
    teaching_gain: np.ndarray,
    test_seconds: float,
    failed_seconds: np.ndarray,
) -> ActionValue:
    """A test, with the teaching of the word when it fails. `teaching_gain`: G of a word that
    is not known."""
    unknown = 1 - _checked_chance(chance_known)
    return ActionValue(unknown * teaching_gain, test_seconds + unknown * failed_seconds)


def value_of_teaching(
    chance_known: np.ndarray,
    teaching_gain: np.ndarray,
    failed_seconds: np.ndarray,
    passed_seconds: np.ndarray,
) -> ActionValue:
    """Starting a card of a word that failed a test (`chance_known` after that test)."""
    known = _checked_chance(chance_known)
    return ActionValue(
        (1 - known) * teaching_gain, (1 - known) * failed_seconds + known * passed_seconds
    )


@dataclass(frozen=True)
class ReviewForecast:
    """What a review of a card now would do: the recall before it and the states after."""

    recall: float
    skipped: MemoryState
    elapsed_days: float  # since the last review
    passed: MemoryState
    failed: MemoryState  # after the relearning pass

    @classmethod
    def of(cls, state: MemoryState, elapsed_days: float) -> ReviewForecast:
        failed = next_state(state, elapsed_days, Grade.AGAIN)
        return cls(
            retrievability(state, elapsed_days),
            state,
            elapsed_days,
            next_state(state, elapsed_days, Grade.GOOD),
            next_state(failed, RELEARNING_GAP_DAYS, Grade.GOOD),
        )

    def rise(self, days: np.ndarray) -> np.ndarray:
        """The forecast recall `days` from now with the review, minus that without it."""
        passed, failed, skipped = (
            recall_curve(state, days + elapsed, DEFAULT_PARAMETERS)
            for state, elapsed in (
                (self.passed, 0.0),
                (self.failed, 0.0),
                (self.skipped, self.elapsed_days),
            )
        )
        return self.recall * passed + (1 - self.recall) * failed - skipped

    def seconds(self, passed_seconds: float, failed_seconds: float) -> float:
        return self.recall * passed_seconds + (1 - self.recall) * failed_seconds
