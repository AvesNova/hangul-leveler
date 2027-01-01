"""One FSRS memory per word, worked out from everything the logs hold about the word.

An event (`WordEvent`) is something that happened to a word at a time. Two kinds of observation:

    a sight     the reader tried to recall the word and then saw its answer; `grade` says how it
                went. A card or a quiz answer whose meaning was shown is graded by its buttons
                (`card_grade`), a lookup while reading is Again, one marked "just checking" is Hard.
    a reading   the word was read without a tap; `grade` is None.

Where an event comes from is in the log and plays no part here: the same observation at the same
time gives the same memory. A front-only test shows no answer and is no event.

The memory begins at the first sight, with the first state of its grade and of the chance that the
word would have been read without a lookup, as the learner model forecast it from just before
(`KnowledgeStart.first_state`); readings before it are what that forecast was made from. After it
every sight is a review and every reading the share of one that `after_untapped_reading` gives, in
the order of their times. Nothing is stored but the events and the forecast of each first sight
(`first_sight` lines of the study log), so an event that arrives late, a mark that was changed and a
corrected answer need no handling: the memory is worked out again and is the same as if they had
been there from the start. One exception: a reading or a test from before the first sight that
arrives after its forecast was logged. It is evidence for the learner model and leaves the logged
forecast, and with it the memory, as they are.

The forecast of a first sight is logged when the event is taken in (`StudyBlocks`). Until then the
memory begins at the earliest sight that has one.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache

from leveler.learner.current_strength import StrengthLearner
from leveler.learner.event_replay import Occasion
from leveler.learner.ordered_readout import TAP_INDEX
from leveler.scheduling.card_memory import SECONDS_PER_DAY
from leveler.scheduling.fsrs7 import Grade, MemoryState, next_state, retrievability
from leveler.scheduling.knowledge_start import KnowledgeStart, after_untapped_reading

# where an event comes from, for the log alone
FROM_CARD, FROM_QUIZ, FROM_READING = "card", "quiz", "reading"


@dataclass(frozen=True)
class WordEvent:
    word: str  # the distinct word
    id: str  # of the answer, or of the tap or the occurrence read; the same in every log
    at: datetime
    grade: Grade | None  # None: read without a tap
    source: str


@dataclass(frozen=True)
class Step:
    """One event taken into a memory: the recall forecast just before it (None for the first sight,
    which has no memory before it), and the memory after it."""

    event: WordEvent
    recall: float | None
    state: MemoryState
    last_review: datetime  # where the clock of the memory stands


@dataclass(frozen=True)
class WordMemory:
    steps: tuple[Step, ...]  # by time, the first sight first

    @property
    def state(self) -> MemoryState:
        return self.steps[-1].state

    @property
    def last_review(self) -> datetime:
        return self.steps[-1].last_review

    @property
    def fuzz_draw(self) -> float:
        """The number in [0, 1) that places the due time inside its fuzz range: random over events
        and always the same after the same last event."""
        digest = hashlib.sha256(self.steps[-1].event.id.encode()).digest()
        return int.from_bytes(digest[:8]) / 2**64

    def to_dict(self) -> dict:
        return {
            "stability": self.state.stability,
            "difficulty": self.state.difficulty,
            "stability_fast": self.state.stability_fast,
            "last_review": self.last_review.isoformat(),
        }


def by_word(events: Iterable[WordEvent]) -> dict[str, tuple[WordEvent, ...]]:
    """The events of each word in the order of their times (of their ids at one time)."""
    found: dict[str, list[WordEvent]] = {}
    for event in events:
        found.setdefault(event.word, []).append(event)
    return {
        word: tuple(sorted(events, key=lambda event: (event.at, event.id)))
        for word, events in found.items()
    }


def first_sight(events: Iterable[WordEvent]) -> WordEvent | None:
    """The first of a word's events, by time, that showed the answer."""
    return next((event for event in events if event.grade is not None), None)


@lru_cache(maxsize=20_000)
def _fold(
    events: tuple[WordEvent, ...], read_without_lookup: float, start: KnowledgeStart
) -> WordMemory:
    """The memory after `events`, of which the first is the first sight."""
    first, *later = events
    state, clock = start.first_state(first.grade, read_without_lookup), first.at
    steps = [Step(first, None, state, clock)]
    for event in later:
        elapsed_days = (event.at - clock).total_seconds() / SECONDS_PER_DAY
        recall = retrievability(state, elapsed_days)
        if event.grade is None:
            state, clock = after_untapped_reading(state, clock, event.at)
        else:
            state, clock = next_state(state, elapsed_days, event.grade), event.at
        steps.append(Step(event, recall, state, clock))
    return WordMemory(tuple(steps))


def word_memory(
    events: Sequence[WordEvent], forecasts: Mapping[tuple[str, str], float], start: KnowledgeStart
) -> WordMemory | None:
    """The memory of one word from its events by time (`by_word`); None before its first sight.
    `forecasts`: (word, event id) -> the forecast logged for a first sight."""
    for place, event in enumerate(events):
        if event.grade is not None and (event.word, event.id) in forecasts:
            return _fold(tuple(events[place:]), forecasts[event.word, event.id], start)
    return None


def forecasts_before(
    learner: StrengthLearner, sights: Sequence[WordEvent], evidence: Iterable[Occasion]
) -> list[float]:
    """The chance that each word would have been read without a lookup, as `learner` forecasts it
    from the evidence of just before the sight: the word's own occasions of an earlier time, its
    meetings passed until then among them, without the one the sight itself is. One sight a word.
    Readings of one page are dated when the page was turned, so an earlier untapped one on the page
    of a tap is not among them."""
    if not sights:
        return []
    of_word = {sight.word: sight for sight in sights}
    if len(of_word) != len(sights):
        raise ValueError("two first sights of one word")
    before = [
        occasion
        for occasion in evidence
        if (sight := of_word.get(occasion.word)) is not None
        and occasion.at < sight.at
        and occasion.observation != sight.id
    ]
    believing = learner.with_evidence(before, learner.count_readings(before))
    words = [sight.word for sight in sights]
    outcomes = believing.reading_outcomes(words, believing.passed_meetings(words))
    return (1.0 - outcomes[:, TAP_INDEX]).tolist()
