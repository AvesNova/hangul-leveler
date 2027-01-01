"""What the reader's logs held at a moment, for the study numbers: the pages read, the word cards,
the evidence about words, and the memory of each word from the events of all three logs
(`study/word_memory.py`).

Each log is cut at the moment asked: the lines dated up to it and no later one, a correction
included, so the state is the one the server had then. A quiz or card line is dated by the server.
A reading event is dated by the phone; one that reached the server late counts from when it
happened. Each log is worked out once for each length it is cut to.

The study log grows by a line or two at every answer. `StudyLogs.study` folds it line by line, and
its `StudyHistory.state` is the state of the blocks, for the server (`StudyBlocks.state`) as for the
numbers: the numbers are worked out from a snapshot of it, which stands still.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from leveler.app.reader import Reader, revision
from leveler.learner.event_replay import Occasion, occasions
from leveler.learner.observations import log_of_records, read_records
from leveler.learner.reading_events import read_reading_events
from leveler.learner.reading_evidence import PageView, page_alignment, page_views
from leveler.learner.rolling_origin import book_texts, reading_occasions
from leveler.scheduling.knowledge_start import KnowledgeStart
from leveler.stored import FoldedLog
from leveler.study.answer_times import (
    ExpectedSeconds,
    TeachingCourse,
    expected_seconds,
    timed_answers,
)
from leveler.study.evidence import evidence_answers
from leveler.study.lookup_curve import LookupCurve, meetings_after_first_tap
from leveler.study.quiz_sights import quiz_sights
from leveler.study.reading_times import page_events
from leveler.study.recall_correction import RecallCorrection
from leveler.study.state import StudyState
from leveler.study.word_memory import (
    Step,
    WordEvent,
    WordMemory,
    by_word,
    first_sight,
    word_memory,
)


@dataclass(frozen=True, eq=False)  # told apart by identity: they are kept and reused
class ReadingSoFar:
    views: Sequence[PageView]
    evidence: tuple[Occasion, ...]
    events: tuple[WordEvent, ...]
    lookup_curve: LookupCurve


@dataclass(frozen=True, eq=False)
class CardsSoFar:
    state: StudyState
    evidence: tuple[Occasion, ...]  # the tests and first cards
    events: tuple[WordEvent, ...]


@dataclass(frozen=True, eq=False)
class QuizSoFar:
    evidence: tuple[Occasion, ...]
    events: tuple[WordEvent, ...]


@dataclass(frozen=True, eq=False)
class MemoriesSoFar:
    memories: dict[str, WordMemory]
    not_taken_in: tuple[WordEvent, ...]  # first sights whose forecast is not logged yet
    steps: dict[str, Step]  # what each event did to its word's memory, by its id


@dataclass(frozen=True, eq=False)
class CardCourses:
    """What the answers in the blocks say of the cost and the course of a card."""

    seconds: ExpectedSeconds
    teaching: TeachingCourse
    correction: RecallCorrection


class StudyHistory:
    """The study log as far as it was read: its lines, and the state folded from them."""

    def __init__(self) -> None:
        self.lines: list[dict] = []
        self.times: list[datetime] = []
        self.latest: datetime | None = None
        self.state = StudyState()

    def take(self, line: dict) -> None:
        self.state.apply(line)
        time = datetime.fromisoformat(line["time"])
        self.lines.append(line)
        self.times.append(time)
        self.latest = time if self.latest is None else max(self.latest, time)

    def lines_until(self, now: datetime) -> int:
        """How many lines are dated up to `now`. They are in the order of their times unless the
        server's clock was set back."""
        if self.latest is None or self.latest <= now:
            return len(self.lines)
        return sum(time <= now for time in self.times)

    def state_after(self, count: int) -> StudyState:
        """The state after the first `count` lines, which later lines do not change."""
        if count == len(self.lines):
            return self.state.snapshot()
        return StudyState.from_lines(self.lines[:count])


class StudyLogs:
    """The three logs of a reader: pages read, study blocks and quiz answers."""

    def __init__(self, reader: Reader) -> None:
        self.reader = reader
        self._reading_events = lru_cache(maxsize=1)(self._load_reading_events)
        self.study = FoldedLog(reader.study_log, StudyHistory, StudyHistory.take)
        self._quiz_records = lru_cache(maxsize=1)(self._load_quiz_records)
        self._views = lru_cache(maxsize=4)(self._read_views)
        self._reading = lru_cache(maxsize=4)(self._read_reading)
        self._cards = lru_cache(maxsize=4)(self._read_cards)
        self._quiz = lru_cache(maxsize=4)(self._read_quiz)
        self._memories = lru_cache(maxsize=4)(self._work_out_memories)
        self._courses = lru_cache(maxsize=4)(self._work_out_courses)

    def page_views(self, now: datetime) -> Sequence[PageView]:
        """The views of `reading` alone, which need no page analysed."""
        path = self.reader.reading_log.path
        _, times = self._reading_events(path, revision(path))
        return self._views(path, revision(path), bisect_right(times, now))

    def reading(self, now: datetime) -> ReadingSoFar:
        path = self.reader.reading_log.path
        events, times = self._reading_events(path, revision(path))
        return self._reading(path, revision(path), bisect_right(times, now), self._lexicon())

    def cards(self, now: datetime) -> CardsSoFar:
        with self.study.lock:  # no line comes in while the state is copied
            history = self.study.current()
            return self._cards(history, history.lines_until(now), self._lexicon())

    def quiz(self, now: datetime) -> QuizSoFar:
        path = self.reader.settings.observations
        records, times = self._quiz_records(path, revision(path))
        return self._quiz(path, revision(path), bisect_right(times, now), self._lexicon())

    def memories(self, now: datetime) -> MemoriesSoFar:
        """The memory of every word whose answer the reader has seen, as of `now`."""
        start = KnowledgeStart.load(self.reader.card_start)
        return self._memories(self.reading(now), self.cards(now), self.quiz(now), start)

    def courses(self, now: datetime) -> CardCourses:
        return self._courses(self.cards(now), self.memories(now))

    def _lexicon(self) -> int | None:
        return revision(self.reader.settings.lexicon)

    def _load_reading_events(self, path: Path, _revision: int | None):
        with self.reader.reading_log.lock:
            events = sorted(read_reading_events(path), key=lambda event: event.time)
        return events, [event.time for event in events]

    def _load_quiz_records(self, path: Path, _revision: int | None):
        records = read_records(path) if path.is_file() else []
        records.sort(key=lambda record: datetime.fromisoformat(record.time))
        return records, [datetime.fromisoformat(record.time) for record in records]

    # Each of these takes the log's first `count` entries in order of time.

    def _read_views(self, path: Path, log_revision: int | None, count: int) -> list[PageView]:
        return page_views(self._reading_events(path, log_revision)[0][:count])

    def _read_reading(
        self, path: Path, log_revision: int | None, count: int, _lexicon: int | None
    ) -> ReadingSoFar:
        events = self._reading_events(path, log_revision)[0][:count]
        resolve_page = self.reader.units_of_shown_page
        texts, views = book_texts(events, resolve_page), self._views(path, log_revision, count)
        return ReadingSoFar(
            views,
            tuple(reading_occasions(texts)),
            tuple(
                event
                for view in views
                if view.first_reading
                for event in page_events(view, page_alignment(view.shown, resolve_page))
            ),
            LookupCurve.fit(meetings_after_first_tap(texts)),
        )

    def _read_cards(
        self, history: StudyHistory, count: int, lexicon_revision: int | None
    ) -> CardsSoFar:
        words = self.reader.lexicon(lexicon_revision).words
        state = history.state_after(count)
        return CardsSoFar(
            state,
            tuple(occasions([], evidence_answers(state, words), words)),
            tuple(state.answers_seen()),
        )

    def _read_quiz(
        self, path: Path, log_revision: int | None, count: int, lexicon_revision: int | None
    ) -> QuizSoFar:
        records = self._quiz_records(path, log_revision)[0][:count]
        words = self.reader.lexicon(lexicon_revision).words
        answers = log_of_records(records, path).observations
        return QuizSoFar(tuple(occasions([], answers, words)), tuple(quiz_sights(answers, words)))

    @staticmethod
    def _work_out_memories(
        reading: ReadingSoFar, cards: CardsSoFar, quiz: QuizSoFar, start: KnowledgeStart
    ) -> MemoriesSoFar:
        in_blocks = cards.state.answer_ids()  # the quiz log holds a copy of some of them
        from_quiz = (event for event in quiz.events if event.id not in in_blocks)
        forecasts = cards.state.first_sights
        memories, not_taken_in = {}, []
        for word, events in by_word([*reading.events, *cards.events, *from_quiz]).items():
            first = first_sight(events)
            if first is None:
                continue
            if (word, first.id) not in forecasts:
                not_taken_in.append(first)
            memory = word_memory(events, forecasts, start)
            if memory is not None:
                memories[word] = memory
        steps = {step.event.id: step for memory in memories.values() for step in memory.steps}
        return MemoriesSoFar(memories, tuple(not_taken_in), steps)

    @staticmethod
    def _work_out_courses(cards: CardsSoFar, memories: MemoriesSoFar) -> CardCourses:
        state = cards.state
        answers = timed_answers(state, memories.steps)
        every_card = [*state.cards.values(), *(card for card, _ in state.dropped.values())]
        return CardCourses(
            expected_seconds(answers),
            TeachingCourse.from_answers(answers),
            RecallCorrection.from_cards(every_card, memories.steps),
        )
