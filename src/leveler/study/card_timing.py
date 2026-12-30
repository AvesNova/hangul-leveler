"""When a card that has been started is shown next: FSRS decides, within a block as between days.

FSRS's moment for a card is its due time, when the recall it forecasts has fallen to the desired
retention r. What the block can do about it (`moment_in_block`), at a time t with the block ending
at e:

    due already, or due today with an interval long     now
    enough to be fuzzed (2.5 days)
    due before e                                        at its due time, not before
    due after e, and |R(e) - r| < |R(t + 1 day) - r|    at the end of the block, once a block
    anything else                                       not in this block

A fuzzed due time is not compared with other days: that would undo the fuzz. The comparison takes
the next opportunity to come a day later; with a second block on the same day the card is asked
about again there.

`showings_ahead` follows the same rules through the coming answers and so gives the showings each
coming day is expected to bring. Each answer is drawn, passed with the chance R as the reader's own
log corrects it (`recall_correction.py`), and the mean is taken over many such courses: unlikely
strings of failures bring many showings, so leaving them out would make the forecast too low. The
draws are fixed by the card's memory, so the same card has the same forecast every time. It takes
one block a day, `WAIT_IN_BLOCK_DAYS` of which are left on average after a showing, and
`LEAST_GAP_DAYS` between two showings at the least, for the other items that must come between; so
no card has more than `MOST_SHOWINGS_A_DAY`, also one that is failed every time.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import count

import numpy as np

from leveler.scheduling.card_memory import FUZZ_FROM_DAYS, SECONDS_PER_DAY, CardMemory
from leveler.scheduling.fsrs7 import MemoryState, retrievability
from leveler.scheduling.fsrs7_arrays import (
    MemoryStates,
    intervals_for_retention,
    next_states,
    retrievabilities,
)
from leveler.study.recall_correction import (
    FIRST_DAY_REPEAT,
    LATER_REPEAT,
    NEW_DAY,
    RecallCorrection,
)

WAIT_IN_BLOCK_DAYS = 7.5 / 1440  # half a block of 15 minutes
LEAST_GAP_DAYS = 1 / 1440
MOST_SHOWINGS_A_DAY = 30  # what a block of 15 minutes has time for with two items in between
PATHS = 64  # courses drawn for each card
NEXT_OPPORTUNITY = timedelta(days=1)
_DRAWS = 64  # random numbers of a course; a longer one, which is very rare, uses them again
_GOLDEN_RATIO = 0.6180339887
_MOST_COURSES = 50_000
_COURSES: dict[tuple, np.ndarray] = {}


@dataclass(frozen=True)
class Moment:
    """When a card is to be shown in the block: not before `at`; `closing`: as late in it as can
    be, because FSRS's moment comes after its end and tomorrow is further from it."""

    at: datetime
    closing: bool


def _elapsed_days(memory: CardMemory, at: datetime) -> float:
    return max((at - memory.last_review).total_seconds(), 0.0) / SECONDS_PER_DAY


def moment_in_block(
    memory: CardMemory,
    now: datetime,
    block_end: datetime,
    day_end: datetime,
    desired_retention: float,
    closed_before: bool = False,
) -> Moment | None:
    """The card's moment in a block that ends at `block_end` (module docstring), or None.
    `day_end`: the end of the study day. `closed_before`: the card had its closing showing in this
    block."""
    if memory.due <= now:
        return Moment(now, False)
    if memory.interval_days >= FUZZ_FROM_DAYS:
        return Moment(now, False) if memory.due < day_end else None
    if memory.due <= block_end:
        return Moment(memory.due, False)
    if closed_before:
        return None
    if closer_to_target(memory, block_end, now + NEXT_OPPORTUNITY, desired_retention):
        return Moment(block_end, True)
    return None


def closer_to_target(
    memory: CardMemory, one: datetime, other: datetime, desired_retention: float
) -> bool:
    """Whether the recall is closer to the desired retention at `one` time than at the `other`."""
    miss_at_one, miss_at_other = (
        abs(retrievability(memory.state, _elapsed_days(memory, at)) - desired_retention)
        for at in (one, other)
    )
    return miss_at_one < miss_at_other


@dataclass(frozen=True)
class CourseStart:
    """Where the coming showings of a card are followed from. With `elapsed_days` the card is shown
    on day 0, so long after the answer that left `state`; None: it was answered just now, and that
    showing is not counted."""

    state: MemoryState
    elapsed_days: float | None
    closed: bool = False  # the closing showing of day 0's block is used up
    first_day: bool = False  # day 0 is the day of the word's first card
    repeat: bool = False  # the card was answered on day 0 already


def showings_ahead(
    starts: Sequence[CourseStart],
    days: int,
    desired_retention: float,
    correction: RecallCorrection,
    paths: int = PATHS,
) -> np.ndarray:
    """(starts, days + 1): the showings expected on day 0 and on each of the `days` after it, the
    mean over `paths` courses drawn for each start. A course is kept once it is known."""
    known = {
        start: _COURSES.get((start, days, desired_retention, correction, paths)) for start in starts
    }
    missing = [start for start, course in known.items() if course is None]
    if missing:
        drawn = _draw_courses(missing, days, desired_retention, correction, paths)
        if len(_COURSES) > _MOST_COURSES:
            _COURSES.clear()
        for start, course in zip(missing, drawn, strict=True):
            known[start] = course
            _COURSES[(start, days, desired_retention, correction, paths)] = course
    return np.array([known[start] for start in starts]).reshape(-1, days + 1)


def _random_numbers(starts: Sequence[CourseStart], paths: int) -> np.ndarray:
    """(starts * paths, _DRAWS): uniform numbers that depend on the start alone, so that a course is
    the same whichever others are drawn with it. The first ones of a start are spread evenly."""
    numbers = np.empty((len(starts), paths, _DRAWS))
    for row, start in enumerate(starts):
        state, elapsed = start.state, start.elapsed_days
        values = [state.stability, state.difficulty, state.stability_fast, elapsed or -1.0]
        generator = np.random.default_rng(np.array(values).view(np.uint64))
        numbers[row] = generator.random((paths, _DRAWS))
        numbers[row, :, 0] = (np.arange(paths) + numbers[row, :, 0]) / paths
    return numbers.reshape(-1, _DRAWS)


def _draw_courses(
    starts: Sequence[CourseStart],
    days: int,
    desired_retention: float,
    correction: RecallCorrection,
    paths: int,
) -> np.ndarray:
    draws = _random_numbers(starts, paths)
    card = np.repeat(np.arange(len(starts)), paths)
    states = MemoryStates.of([start.state for start in starts])[card]
    closed = np.array([start.closed for start in starts])[card]
    first_day = np.array([start.first_day for start in starts])[card]
    repeat = np.array([start.repeat for start in starts])[card]
    shown = np.array([start.elapsed_days is not None for start in starts])[card]
    elapsed = np.array([start.elapsed_days or 0.0 for start in starts])[card]
    day = np.zeros(len(card), dtype=int)
    if not shown.all():
        until, wait, closed_after = _next_showings(states, closed, desired_retention)
        day = np.where(shown, 0, until)
        elapsed = np.where(shown, elapsed, wait)
        closed = np.where(shown, closed, closed_after)
        repeat = repeat | ~shown
    shown_that_day = np.zeros(len(card), dtype=int)
    expected = np.zeros((len(starts), days + 1))
    for number in count():
        kept = np.flatnonzero(day <= days)
        if not len(kept):
            break
        states, draws = states[kept], draws[kept]
        card, closed, first_day, repeat, elapsed, day, shown_that_day = (
            values[kept]
            for values in (card, closed, first_day, repeat, elapsed, day, shown_that_day)
        )
        np.add.at(expected, (card, day), 1.0 / paths)
        first_day = first_day & (day == 0)
        kind = np.where(repeat, np.where(first_day, FIRST_DAY_REPEAT, LATER_REPEAT), NEW_DAY)
        chance = correction.passed(retrievabilities(states, elapsed), kind)
        # used again, the numbers are shifted: a course that repeated them could go in circles
        draw = (draws[:, number % _DRAWS] + number // _DRAWS * _GOLDEN_RATIO) % 1.0
        passed = draw < chance
        states = next_states(states, elapsed, passed)
        until, elapsed, closed = _next_showings(states, closed, desired_retention)
        shown_that_day = np.where(repeat, shown_that_day, 0) + 1
        enough = (until == 0) & (shown_that_day >= MOST_SHOWINGS_A_DAY)
        until, elapsed = np.where(enough, 1, until), np.where(enough, 1.0, elapsed)
        closed = closed & ~enough
        day = day + until
        repeat = until == 0
    expected.setflags(write=False)
    return expected


def _next_showings(
    states: MemoryStates, closed: np.ndarray, desired_retention: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """After answers that left `states`: the days until the next showing (0: the same block), the
    time from the answer to it in days, and whether the block's closing showing is used up."""
    interval = intervals_for_retention(states, desired_retention)
    in_block = interval <= WAIT_IN_BLOCK_DAYS
    at_end = retrievabilities(states, np.full(len(interval), WAIT_IN_BLOCK_DAYS))
    tomorrow = retrievabilities(states, np.ones(len(interval)))
    closing = (
        ~in_block
        & ~closed
        & (interval < FUZZ_FROM_DAYS)
        & (np.abs(at_end - desired_retention) < np.abs(tomorrow - desired_retention))
    )
    later = np.maximum(1, np.rint(interval)).astype(int)
    until = np.where(in_block | closing, 0, later)
    elapsed = np.where(in_block, np.maximum(interval, LEAST_GAP_DAYS), np.maximum(interval, 1.0))
    elapsed = np.where(closing, WAIT_IN_BLOCK_DAYS, elapsed)
    return until, elapsed, np.where(in_block, closed, closing)
