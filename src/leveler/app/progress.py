"""What the results page's charts of progress show, from the same logs as its counts.

By study day (`study_day.py`): the eojeol read, the minutes read, the minutes on cards and tests and
the words known, every day from the first one with anything to count up to today; and the reading
pace of the last `PACE_WINDOW_DAYS` days, on the days of reading that have one.
Over the whole log: how long page views lasted, and whether the tests came out as forecast.
Each function gives no rows when there is nothing to show.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np

from leveler.learner.current_strength import StrengthLearner
from leveler.learner.event_replay import Occasion
from leveler.learner.proportions import wilson_interval
from leveler.learner.reading_evidence import PageView
from leveler.scheduling.card_memory import SECONDS_PER_DAY
from leveler.scheduling.fsrs7_arrays import MemoryStates, retrievabilities
from leveler.study.chance_known import counted_from
from leveler.study.checks import forecast_items
from leveler.study.reading_pace import counted_seconds, typical_eojeol_per_minute
from leveler.study.state import ACTION_TEST, StudyState
from leveler.study.study_day import end_of_study_day, study_day
from leveler.study.word_memory import WordMemory

PACE_WINDOW_DAYS = 7  # study days a point of the reading pace is taken over
# a window with less reading of new text has no pace: one page would decide it
LEAST_SECONDS_OF_PACE = 300.0
VIEW_BIN_SECONDS = 10
LAST_VIEW_BIN = 180  # the last bar holds every view this long or longer
CALIBRATION_BINS = 10


def _day(at: date) -> str:
    """Midnight without a time zone, which the browser takes as its own: a bare date it would read
    as UTC, the day before in the west."""
    return f"{at.isoformat()}T00:00:00"


def days_until(first: date, last: date) -> list[date]:
    """Every day from `first` to `last`, both included."""
    return [first + timedelta(days=number) for number in range((last - first).days + 1)]


def _rows_by_day(name: str, amounts: Mapping[date, float], today: date) -> list[dict]:
    """One row a day, 0 on a day without an amount; no rows when nothing was counted at all."""
    counted = [day for day, amount in amounts.items() if amount > 0]
    if not counted:
        return []
    days = days_until(min(counted), max(today, *counted))
    return [{"day": _day(day), name: round(amounts.get(day, 0), 2)} for day in days]


def eojeol_by_day(views: Sequence[PageView], time_zone: str, today: date) -> list[dict]:
    """Rows day, eojeol: text read for the first time."""
    eojeol: dict[date, float] = defaultdict(int)
    for view in views:
        if view.first_reading:
            eojeol[study_day(view.completed_at, time_zone)] += view.counted_groups
    return _rows_by_day("eojeol", eojeol, today)


def reading_minutes_by_day(views: Sequence[PageView], time_zone: str, today: date) -> list[dict]:
    """Rows day, minutes: of every page view, as in the page's reading time."""
    minutes: dict[date, float] = defaultdict(float)
    for view in views:
        minutes[study_day(view.end.time, time_zone)] += counted_seconds(view) / 60
    return _rows_by_day("minutes", minutes, today)


def pace_by_day(views: Sequence[PageView], time_zone: str) -> list[dict]:
    """Rows day, pace: on each study day with reading of new text, the typical eojeol a minute
    (`typical_eojeol_per_minute`) of the `PACE_WINDOW_DAYS` study days ending on it, if they hold
    enough reading. The last row is the page's pace figure."""
    by_day: dict[date, list[PageView]] = defaultdict(list)
    for view in views:
        if view.first_reading:
            by_day[study_day(view.completed_at, time_zone)].append(view)
    rows = []
    for day in sorted(by_day):
        window = [
            view
            for back in range(PACE_WINDOW_DAYS)
            for view in by_day.get(day - timedelta(days=back), ())
        ]
        if sum(map(counted_seconds, window)) < LEAST_SECONDS_OF_PACE:
            continue
        if (pace := typical_eojeol_per_minute(window)) is not None:
            rows.append({"day": _day(day), "pace": round(pace, 1)})
    return rows


def card_minutes_by_day(state: StudyState, today: date) -> list[dict]:
    """Rows day, minutes: of the card answers and tests, as in the page's time on them."""
    minutes: dict[date, float] = defaultdict(float)
    for item in state.answered():
        minutes[item.study_day] += item.counted_seconds / 60
    return _rows_by_day("minutes", minutes, today)


def views_by_length(views: Sequence[PageView]) -> list[dict]:
    """Rows start, end (seconds), views: how many page views were on screen so long. The last row
    holds all longer ones too."""
    if not views:
        return []
    counts = [0] * (LAST_VIEW_BIN // VIEW_BIN_SECONDS + 1)
    for view in views:
        counts[min(int(view.seconds_on_screen // VIEW_BIN_SECONDS), len(counts) - 1)] += 1
    return [
        {"start": n * VIEW_BIN_SECONDS, "end": (n + 1) * VIEW_BIN_SECONDS, "views": count}
        for n, count in enumerate(counts)
    ]


def test_calibration(state: StudyState) -> list[dict]:
    """Rows forecast, known, low, high, tests: the tests of the blocks in tenths of the chance known
    they were chosen with, the mean of it, the share answered known and its 95% interval. A test a
    repair left out, because it did not show the word, is not counted."""
    bins: dict[int, list[tuple[float, bool]]] = defaultdict(list)
    for item in forecast_items(state, ACTION_TEST):
        if not item.left_out:
            chance = item.shown["forecast"]["chance_known"]
            number = min(int(chance * CALIBRATION_BINS), CALIBRATION_BINS - 1)
            bins[number].append((chance, item.passed))
    rows = []
    for _, tests in sorted(bins.items()):
        known = sum(passed for _, passed in tests)
        low, high = wilson_interval(known, len(tests))
        rows.append(
            {
                "forecast": round(sum(chance for chance, _ in tests) / len(tests), 4),
                "known": round(known / len(tests), 4),
                "low": round(low, 4),
                "high": round(high, 4),
                "tests": len(tests),
            }
        )
    return rows


def _put_recalls(
    known: np.ndarray,
    memories: Sequence[tuple[int, WordMemory]],
    ends: Sequence[datetime],
    day_of: Callable[[datetime], int],
) -> None:
    """Puts into `known`, (words, days), the recall at the end of each day of the words that have a
    memory by then; `memories` gives the row of each."""
    steps, cell_rows, cell_days, cell_steps = [], [], [], []
    for row, memory in memories:
        step_of_day = np.full(len(ends), -1)
        for step in memory.steps:  # by time: the last one of a day stays
            step_of_day[day_of(step.event.at)] = len(steps)
            steps.append(step)
        latest = np.maximum.accumulate(step_of_day)
        days = np.flatnonzero(latest >= 0)
        cell_rows.append(np.full(len(days), row))
        cell_days.append(days)
        cell_steps.append(latest[days])
    if not steps:
        return
    rows, days, taken = map(np.concatenate, (cell_rows, cell_days, cell_steps))
    clocks = np.array([step.last_review.timestamp() for step in steps])
    elapsed = np.array([end.timestamp() for end in ends])[days] - clocks[taken]
    states = MemoryStates.of([step.state for step in steps])[taken]
    known[rows, days] = retrievabilities(states, elapsed / SECONDS_PER_DAY)


def chances_before_memories(
    fitted: StrengthLearner, evidence: Sequence[Occasion], memories: Mapping[str, WordMemory]
) -> np.ndarray:
    """The learner model's chance known of each word of `memories` before its memory began, with the
    parameters of `fitted`: on the word's evidence from before the event the memory began with, and
    on that event itself, whose answer or lookup was given before the meaning was shown."""
    before = []
    for occasion in evidence:
        if (memory := memories.get(occasion.word)) is not None:
            began = memory.steps[0].event
            # a quiz answer is dated when the word was shown, its event when it was finished; the
            # two can be by different clocks, so the answer itself is known by its id
            if occasion.at <= began.at or occasion.observation == began.id:
                before.append(occasion)
    believing = fitted.with_evidence(before, fitted.count_readings(before))
    words = list(memories)
    return believing.recall(words, [fitted.source.features_of_word(word) for word in words])


def words_known_by_day(
    chances: Mapping[str, float],
    fitted: StrengthLearner,
    evidence: Sequence[Occasion],
    memories: Mapping[str, WordMemory],
    now: datetime,
    time_zone: str,
) -> list[dict]:
    """Rows day, words: the words known at the end of each study day, and now for today.

    Only learning moves the number. A word whose memory counts (`counted_from`) has its recall from
    the day of the pass the memory counts from. On every day before, it has one chance: if that pass
    was the first sight, the recall at the end of its day, since the reader knew the word already;
    else the learner model's from before the meaning was shown (`chances_before_memories`). Any
    other word has its chance now on every day. So what is found out about the reader is no gain of
    words: it changes all days alike.

    `chances`: the chance known now of each word the page's total counts, every word with a memory
    among them (ValueError otherwise). `evidence`: all evidence up to now, `memories`: those of now.
    """
    if left_out := memories.keys() - chances.keys():
        raise ValueError(f"{len(left_out)} words with a memory are not among the words counted")
    times = [event.at for event in evidence]
    times += [memory.steps[0].event.at for memory in memories.values()]
    if not times:
        return []
    today = study_day(now, time_zone)
    days = days_until(min(study_day(min(times), time_zone), today), today)
    noon = time(12, tzinfo=ZoneInfo(time_zone))
    ends = [end_of_study_day(datetime.combine(day, noon), time_zone) for day in days[:-1]]
    ends.append(now)

    def day_of(at: datetime) -> int:  # a phone whose clock is ahead dates an event after now
        return min(bisect_right(ends, at), len(ends) - 1)

    passes = {word: counted_from(memory, time_zone) for word, memory in memories.items()}
    counting = {word: memories[word] for word, passed in passes.items() if passed is not None}
    failed_first = {
        word: memory
        for word, memory in counting.items()
        if passes[word] is not memory.steps[0].event
    }
    known = np.zeros((len(counting), len(days)))
    _put_recalls(known, list(enumerate(counting.values())), ends, day_of)
    first_day = np.array([day_of(passes[word].at) for word in counting], dtype=int)
    before = known[np.arange(len(counting)), first_day]
    was_failed = np.array([word in failed_first for word in counting], dtype=bool)
    before[was_failed] = chances_before_memories(fitted, evidence, failed_first)
    known = np.where(np.arange(len(days)) < first_day[:, None], before[:, None], known)
    same_every_day = sum(chance for word, chance in chances.items() if word not in counting)
    totals = same_every_day + known.sum(axis=0)
    return [
        {"day": _day(day), "words": round(float(total), 1)}
        for day, total in zip(days, totals, strict=True)
    ]
