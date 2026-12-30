"""Expected seconds of tests, teaching and reviews, and how fast a taught word is learned, from the
answers in the study log.

An answer's seconds are the time its screens were on show with the page visible, counted up to
`LONGEST_ANSWER_SECONDS`: a screen left open with the phone awake looks like a long answer, and
nothing in the log tells the two apart. The capped mean is used and not the median, because the
length of a block is a sum of seconds and slow answers are part of it.

    test            one front-only item (the first tap, no meaning)
    review          a word's card answers of one study day after the day of its first card, by
                    whether the first of them was passed: a failed one comes back the same day
    card showing    one card answer
    learning        one card answer in the seven days from a word's first card, that card included,
      showing       when that first card was failed

How many showings a new card takes is not measured here but forecast (`review_load.py`). Only words
whose first card is at least seven days older than the last answer in the log count for the
learning showings. Every mean is mixed with `GUESS_WEIGHT` answers at a round guess
(`FIRST_GUESS`), so that a new reader has numbers; as answers come in the guess fades out.

`TeachingCourse.rise(a)` is the chance that a word taught now is understood a days later because of
it: the share of a failed word's first-week card seconds spent by then, times the recall those words
reach. The recall is FSRS's forecast from their memory at day seven if no review followed, averaged
over the words. Both are assumptions: seconds spent stand for learning done, and later reviews
are not foreseen, because each of them is an action with a gain of its own (`value.py`).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np

from leveler.scheduling.card_memory import SECONDS_PER_DAY
from leveler.scheduling.fsrs7 import Grade, MemoryState, initial_state, recall_curve
from leveler.study.state import (
    ACTION_TEST,
    LONGEST_ANSWER_SECONDS,
    StudyState,
    seconds_on_screen,
)
from leveler.study.word_memory import Step

FIRST_WEEK_DAYS = 7.0
GUESS_WEIGHT = 5.0  # answers (or words, or study days) the first guess counts as


@dataclass(frozen=True)
class ExpectedSeconds:
    """What each action costs, in seconds (module docstring)."""

    test: float
    review_passed: float
    review_failed: float
    card_showing: float
    learning_showing: float


# Priors from general knowledge of flashcard programs, where a showing of a card is commonly said
# to take 5 to 10 seconds; no reader's log went into them. They take 6 seconds a showing: a passed
# review is one showing, a failed one three. A test has no reveal: 4 seconds.
# `GUESS_WEIGHT` real answers already count as much.
FIRST_GUESS = ExpectedSeconds(
    test=4.0,
    review_passed=6.0,
    review_failed=18.0,
    card_showing=6.0,
    learning_showing=6.0,
)
# What a failed word's first week is guessed to take, as the weight of the guess in
# `TeachingCourse.share_done`: ten showings.
GUESSED_FIRST_WEEK_SECONDS = 60.0


@dataclass(frozen=True)
class TimedAnswer:
    """One finished item of a block."""

    word: str
    at: datetime
    study_day: date
    seconds: float  # as shown, not capped
    # None for a front-only item; else whether the card was passed, after any correction
    card_passed: bool | None
    state: MemoryState | None  # of a card: the word's memory after the answer

    @property
    def counted_seconds(self) -> float:
        return min(self.seconds, LONGEST_ANSWER_SECONDS)


def timed_answers(state: StudyState, steps: Mapping[str, Step]) -> list[TimedAnswer]:
    """Every card answer and front-only answer, by time. A corrected card counts as corrected. A
    test with a reveal, a form that is no longer shown, is neither and is left out, and so is a card
    answer that a repair left out. `steps`: what each event did to its word's memory, by its id."""
    return [
        TimedAnswer(
            item.word,
            item.answered_at,
            item.study_day,
            seconds_on_screen(item.answer_line),
            None if item.action == ACTION_TEST else item.passed,
            None if item.action == ACTION_TEST else steps[item.event_id].state,
        )
        for item in state.answered()
        if not item.left_out
        and (item.action != ACTION_TEST or len(item.answer_line["screens"]) == 1)
    ]


def _cards_by_word(answers: Sequence[TimedAnswer]) -> dict[str, list[TimedAnswer]]:
    by_word: dict[str, list[TimedAnswer]] = defaultdict(list)
    for answer in answers:
        if answer.card_passed is not None:
            by_word[answer.word].append(answer)
    return by_word


def _elapsed_days(first: TimedAnswer, answer: TimedAnswer) -> float:
    return (answer.at - first.at).total_seconds() / SECONDS_PER_DAY


def _first_weeks(answers: Sequence[TimedAnswer]) -> list[list[TimedAnswer]]:
    """The first week's card answers of each word that was followed for one and whose first card
    was failed."""
    if not answers:
        return []
    last = answers[-1]
    return [
        [answer for answer in cards if _elapsed_days(cards[0], answer) < FIRST_WEEK_DAYS]
        for cards in _cards_by_word(answers).values()
        if not cards[0].card_passed and _elapsed_days(cards[0], last) >= FIRST_WEEK_DAYS
    ]


def _mean_with_guess(values: Sequence[float], guess: float) -> float:
    return (sum(values) + GUESS_WEIGHT * guess) / (len(values) + GUESS_WEIGHT)


def expected_seconds(answers: Sequence[TimedAnswer]) -> ExpectedSeconds:
    """The costs estimated from `answers` (by time, as `timed_answers` gives them)."""
    reviews: dict[bool, list[float]] = {True: [], False: []}
    for cards in _cards_by_word(answers).values():
        days: dict[date, list[TimedAnswer]] = defaultdict(list)
        for answer in cards:
            days[answer.study_day].append(answer)
        del days[cards[0].study_day]
        for of_day in days.values():
            reviews[of_day[0].card_passed].append(sum(a.counted_seconds for a in of_day))
    tests = [answer.counted_seconds for answer in answers if answer.card_passed is None]
    showings = [answer.counted_seconds for answer in answers if answer.card_passed is not None]
    learning = [answer.counted_seconds for week in _first_weeks(answers) for answer in week]
    return ExpectedSeconds(
        _mean_with_guess(tests, FIRST_GUESS.test),
        _mean_with_guess(reviews[True], FIRST_GUESS.review_passed),
        _mean_with_guess(reviews[False], FIRST_GUESS.review_failed),
        _mean_with_guess(showings, FIRST_GUESS.card_showing),
        _mean_with_guess(learning, FIRST_GUESS.learning_showing),
    )


@dataclass(frozen=True)
class TeachingCourse:
    """How a taught word is learned over its first week and forgotten after it."""

    answer_days: np.ndarray  # days since the word's first card of each answer, increasing
    seconds: np.ndarray  # the counted seconds of each of those answers
    # the memory of each followed word at its last answer of the week, and the days from
    # that answer to the end of the week
    states: tuple[tuple[MemoryState, float], ...]

    @classmethod
    def from_answers(cls, answers: Sequence[TimedAnswer]) -> TeachingCourse:
        """From the words that failed their first card and were followed for a week."""
        weeks = _first_weeks(answers)
        rows = sorted(
            (_elapsed_days(week[0], answer), answer.counted_seconds)
            for week in weeks
            for answer in week
        )
        days, seconds = np.array(rows, dtype=float).reshape(-1, 2).T
        ends = tuple(
            (week[-1].state, FIRST_WEEK_DAYS - _elapsed_days(week[0], week[-1])) for week in weeks
        )
        return cls(days, seconds, ends)

    def share_done(self, days: np.ndarray) -> np.ndarray:
        """The share of the first week's seconds spent `days` after the first card: the
        counted share mixed with the guess of a third at once and the rest evenly."""
        days = np.asarray(days, dtype=float)
        spent = np.concatenate([[0.0], np.cumsum(self.seconds)])
        guessed_total = GUESS_WEIGHT * GUESSED_FIRST_WEEK_SECONDS
        guess = 1 / 3 + 2 / 3 * np.clip(days / FIRST_WEEK_DAYS, 0.0, 1.0)
        done = spent[np.searchsorted(self.answer_days, days, side="right")]
        return (done + guessed_total * guess) / (spent[-1] + guessed_total)

    def recall_after_week(self, days: np.ndarray) -> np.ndarray:
        """The mean recall forecast `days` after the end of the first week without a review;
        the guess is a memory passed once at the end of it."""
        total = GUESS_WEIGHT * recall_curve(initial_state(Grade.GOOD), days)
        for state, since_last_answer in self.states:
            total = total + recall_curve(state, days + since_last_answer)
        return total / (len(self.states) + GUESS_WEIGHT)

    def rise(self, days: np.ndarray) -> np.ndarray:
        """The chance that a word not known before is understood `days` after its first card."""
        days = np.asarray(days, dtype=float)
        return self.share_done(days) * self.recall_after_week(
            np.maximum(days - FIRST_WEEK_DAYS, 0.0)
        )
