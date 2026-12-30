"""The chance that the reader knows a word now: one function for every word.

A word with a memory (`word_memory.py`): the recall FSRS forecasts from it, whether the blocks chose
the word or not. Any other word: the learner model's forecast that a front-only test of it gets the
top one of the four buttons.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta

import numpy as np

from leveler.scheduling.card_memory import SECONDS_PER_DAY, CardMemory
from leveler.scheduling.fsrs7 import retrievability
from leveler.study.word_memory import WordMemory

CLOCK_DIFFERENCE = timedelta(minutes=2)


def days_since_review(memory: WordMemory | CardMemory, now: datetime) -> float:
    """Days from where the memory's clock stands to `now`. An event may be dated a little later than
    now, by a phone whose clock is ahead of the server's; ValueError for one that is later than
    `CLOCK_DIFFERENCE`, which was read from a log not cut at `now`."""
    elapsed = now - memory.last_review
    if elapsed < -CLOCK_DIFFERENCE:
        raise ValueError(f"a review at {memory.last_review}, later than the moment asked: {now}")
    return max(elapsed.total_seconds(), 0.0) / SECONDS_PER_DAY


def with_memories(
    without_memory: np.ndarray,
    words: Sequence[str],
    memories: Mapping[str, WordMemory],
    now: datetime,
) -> np.ndarray:
    """The chance known of each of `words`: the recall of a word that has a memory, else the learner
    model's chance of it (`without_memory`)."""
    chances = np.array(without_memory, dtype=float)
    for number, word in enumerate(words):
        if (memory := memories.get(word)) is not None:
            chances[number] = retrievability(memory.state, days_since_review(memory, now))
    return chances
