"""How many seconds of reviews each coming day will bring, what a new card costs, and whether one
still fits.

A card's coming showings are those FSRS will ask for, followed through passes and failures
(`card_timing.showings_ahead`), and each costs the mean seconds of one card showing. With n(d) the
showings expected on day d,

    seconds(d) = card_showing * sum over cards of n(d)

A new card is counted by the same schedule from its first showing on, its days of learning among
them (`NewCardForecast`). For a chance p that the word is known after all, and the first states FSRS
starts from after a failed and a passed first showing (`KnowledgeStart`),

    new(d) = s(d) * ( [d = 0] + (1 - p) n_failed(d) + p n_passed(d) )

with s(d) the seconds of a showing of a word being learned in the first week and those of any card
after it. A word that has a memory already is not started but reviewed, now: its n(d) are those FSRS
asks for after a review of that memory (`remembered_card_seconds`). new(0) + ... + new(6) is what
the ranking of new work counts as the cost of teaching the word, so the ranking and the rule below
never disagree about a card.

It fits when new(0) fits into the block (`next_item.py`) and, for every coming day d of the
look-ahead,

    seconds(d) + new(d) <= daily commitment

where what does not fit today, or on a day before d, is counted on the next day (`with_overflow`).

Due times to come are taken without their fuzz: it moves reviews between neighbouring days and the
expected sum hardly. A reading before the next review is not foreseen; it would put the review off.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import lru_cache

import numpy as np

from leveler.scheduling.card_memory import SECONDS_PER_DAY, CardMemory
from leveler.scheduling.fsrs7 import Grade
from leveler.scheduling.knowledge_start import KnowledgeStart
from leveler.study.answer_times import FIRST_WEEK_DAYS, ExpectedSeconds
from leveler.study.card_timing import CourseStart, showings_ahead
from leveler.study.chance_known import days_since_review
from leveler.study.recall_correction import RecallCorrection
from leveler.study.state import Card
from leveler.study.study_day import study_day
from leveler.study.word_memory import WordMemory

# New cards are followed from first states on this grid of reading forecasts, with many courses
# each, and the forecasts of the words between them are interpolated on the log odds, which the log
# of the first stability is linear in.
_READING_FORECASTS = 1 / (1 + np.exp(-np.linspace(-4.6, 4.6, 25)))  # 0.01 to 0.99
_NEW_CARD_PATHS = 2000


def review_seconds_ahead(
    cards: Iterable[Card],
    schedule: Mapping[str, CardMemory],
    now: datetime,
    time_zone: str,
    card_showing_seconds: float,
    days: int,
    desired_retention: float,
    correction: RecallCorrection,
) -> np.ndarray:
    """(days,): the expected seconds of reviews on each of the `days` after today, when every
    card due today is reviewed today. `schedule`: when each card's word is due. Today's own seconds
    are the block's to count."""
    today = study_day(now, time_zone)
    starts, first_days = [], []
    for card in cards:
        memory = schedule[card.word]
        until_due = (study_day(memory.due, time_zone) - today).days
        answered_today = card.answers[-1].study_day == today
        first_day = card.answers[0].study_day == today
        if until_due > 0:
            elapsed = (memory.due - memory.last_review).total_seconds() / SECONDS_PER_DAY
            start = CourseStart(memory.state, elapsed)
        elif answered_today and memory.due > now:
            # its next showing, if the block has none for it, is tomorrow's
            start = CourseStart(memory.state, None, first_day=first_day, repeat=True)
        else:
            elapsed = round(days_since_review(memory, now), 1)
            start = CourseStart(memory.state, elapsed, first_day=first_day, repeat=answered_today)
        starts.append(start)
        first_days.append(max(until_due, 0))
    showings = np.zeros(days + 1)
    for course, first in zip(
        showings_ahead(starts, days, desired_retention, correction), first_days, strict=True
    ):
        if first <= days:
            showings[first:] += course[: days + 1 - first]
    return card_showing_seconds * showings[1:]


@dataclass(frozen=True, eq=False)
class NewCardForecast:
    """The seconds a card started now takes today and on each of the coming days, by the grid of
    reading forecasts its first state starts from."""

    after_failing: np.ndarray  # (grid, days + 1); the first showing included
    after_passing: np.ndarray

    @classmethod
    def of(
        cls,
        start: KnowledgeStart,
        seconds: ExpectedSeconds,
        days: int,
        desired_retention: float,
        correction: RecallCorrection,
    ) -> NewCardForecast:
        return cls(
            *(
                _seconds_per_showing(seconds, days) * showings
                for showings in _new_card_showings(start, days, desired_retention, correction)
            )
        )

    def after(self, passed: bool, read_without_lookup: np.ndarray) -> np.ndarray:
        """(words, days + 1): when the first showing is passed, or failed. `read_without_lookup`:
        the forecast the first state starts from."""
        grid = self.after_passing if passed else self.after_failing
        edges = _log_odds(_READING_FORECASTS)
        chances = np.clip(read_without_lookup, _READING_FORECASTS[0], _READING_FORECASTS[-1])
        place = np.interp(_log_odds(chances), edges, np.arange(len(edges)))
        right = np.clip(np.ceil(place).astype(int), 1, len(edges) - 1)
        share = (place - (right - 1))[:, None]
        return (1 - share) * grid[right - 1] + share * grid[right]

    def seconds(self, read_without_lookup: np.ndarray, chance_known: np.ndarray) -> np.ndarray:
        """(words, days + 1): new(d) of the module docstring."""
        failing, passing = (self.after(passed, read_without_lookup) for passed in (False, True))
        return new_card_seconds(failing, passing, chance_known)


def new_card_seconds(
    failing: np.ndarray, passing: np.ndarray, chance_known: np.ndarray
) -> np.ndarray:
    """(words, days + 1): new(d) of the module docstring, from `NewCardForecast.after` a failed and
    a passed first showing."""
    known = np.asarray(chance_known, dtype=float)[:, None]
    return (1 - known) * failing + known * passing


def _seconds_per_showing(seconds: ExpectedSeconds, days: int) -> np.ndarray:
    """(days + 1,): s(d) of the module docstring."""
    first_week = np.arange(days + 1) < FIRST_WEEK_DAYS
    return np.where(first_week, seconds.learning_showing, seconds.card_showing)


def remembered_card_seconds(
    memories: Sequence[WordMemory],
    now: datetime,
    seconds: ExpectedSeconds,
    days: int,
    desired_retention: float,
    correction: RecallCorrection,
) -> np.ndarray:
    """(memories, days + 1): new(d) of words that have a memory, when each is chosen now and its
    first showing is the next review of that memory. The time since the last event is taken at the
    start of the present tenth of a day, so that the courses are worked out once in 2.4 hours and
    not at every call."""
    start_of_tenth = now - (now - datetime(2000, 1, 1, tzinfo=UTC)) % timedelta(days=0.1)
    since = [(start_of_tenth - memory.last_review) / timedelta(days=1) for memory in memories]
    starts = [
        CourseStart(memory.state, max(elapsed, 0.0), first_day=True)
        for memory, elapsed in zip(memories, since, strict=True)
    ]
    showings = showings_ahead(starts, days, desired_retention, correction)
    return _seconds_per_showing(seconds, days) * showings


def _log_odds(chances: np.ndarray) -> np.ndarray:
    return np.log(chances / (1 - chances))


def first_week(seconds: np.ndarray) -> np.ndarray:
    """(words,): the seconds of the first seven days, from (words, days + 1)."""
    return seconds[:, : int(FIRST_WEEK_DAYS)].sum(axis=1)


@lru_cache(maxsize=8)
def _new_card_showings(
    start: KnowledgeStart, days: int, desired_retention: float, correction: RecallCorrection
) -> tuple[np.ndarray, np.ndarray]:
    """The showings of a new card after a failed and after a passed first one, (grid, days + 1)."""
    grades = (Grade.AGAIN, Grade.GOOD)
    starts = [
        CourseStart(start.first_state(grade, float(chance)), None, first_day=True, repeat=True)
        for grade in grades
        for chance in _READING_FORECASTS
    ]
    showings = showings_ahead(starts, days, desired_retention, correction, _NEW_CARD_PATHS)
    showings[:, 0] += 1
    failed, passed = np.split(showings, 2)
    return failed, passed


def with_overflow(ahead: np.ndarray, left_from_today: float, daily_seconds: float) -> np.ndarray:
    """The coming days' seconds with what does not fit on a day moved to the next: first what is
    left from today. A day over `daily_seconds` stays over it here, so that nothing new fits."""
    loads = np.array(ahead, dtype=float)
    over = max(left_from_today, 0.0)
    for day in range(len(loads)):
        loads[day] += over
        over = max(loads[day] - daily_seconds, 0.0)
    return loads
