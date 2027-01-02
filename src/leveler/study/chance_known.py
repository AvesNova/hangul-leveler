"""The chance that the reader knows a word now: one function for every word.

A word whose memory (`word_memory.py`) counts: the recall FSRS forecasts from it, whether the blocks
chose the word or not. Any other word: the learner model's forecast, on all the evidence, that a
front-only test of it gets the top one of the four buttons.

A memory counts from its first graded pass (`counted_from`). It begins at the first sight of the
meaning, also when that was a failure, and then claims more recall than readers turned out to have.
When a card is due and how its recall fades are FSRS's from the first sight on and go by the memory
itself (`recall_now`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta

import numpy as np

from leveler.scheduling.card_memory import SECONDS_PER_DAY, CardMemory
from leveler.scheduling.fsrs7 import Grade, retrievability
from leveler.study.study_day import study_day
from leveler.study.word_memory import WordEvent, WordMemory

CLOCK_DIFFERENCE = timedelta(minutes=2)
PASSES = (Grade.HARD, Grade.GOOD)


def days_since_review(memory: WordMemory | CardMemory, now: datetime) -> float:
    """Days from where the memory's clock stands to `now`. An event may be dated a little later than
    now, by a phone whose clock is ahead of the server's; ValueError for one that is later than
    `CLOCK_DIFFERENCE`, which was read from a log not cut at `now`."""
    elapsed = now - memory.last_review
    if elapsed < -CLOCK_DIFFERENCE:
        raise ValueError(f"a review at {memory.last_review}, later than the moment asked: {now}")
    return max(elapsed.total_seconds(), 0.0) / SECONDS_PER_DAY


def recall_now(memory: WordMemory, now: datetime) -> float:
    """What the memory itself says at `now`, whether it counts or not."""
    return retrievability(memory.state, days_since_review(memory, now))


def counted_from(memory: WordMemory, time_zone: str) -> WordEvent | None:
    """The pass from which a memory says what the reader knows: its first sight if that was passed,
    else the first pass on a later study day, as on the day itself the meaning was just shown. None
    while there is none. A reading without a tap is no pass."""
    first = memory.steps[0].event
    if first.grade in PASSES:
        return first
    shown_on = study_day(first.at, time_zone)
    for step in memory.steps:
        event = step.event
        if event.grade in PASSES and study_day(event.at, time_zone) > shown_on:
            return event
    return None


def with_memories(
    without_memory: np.ndarray,
    words: Sequence[str],
    memories: Mapping[str, WordMemory],
    now: datetime,
    time_zone: str,
) -> np.ndarray:
    """The chance known of each of `words`: the recall of a word whose memory counts
    (`counted_from`), else the learner model's chance of it (`without_memory`)."""
    chances = np.array(without_memory, dtype=float)
    for number, word in enumerate(words):
        memory = memories.get(word)
        if memory is not None and counted_from(memory, time_zone) is not None:
            chances[number] = recall_now(memory, now)
    return chances
