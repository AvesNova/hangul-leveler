"""What the reader's logs held at a moment, for the study numbers: the pages read, the word cards,
the evidence about words, and the memory of each word from the events of all three logs
(`study/word_memory.py`).

Each log is cut at the moment asked: the lines dated up to it and no later one, a correction
included, so the state is the one the server had then. A quiz or card line is dated by the server.
A reading event is dated by the phone; one that reached the server late counts from when it
happened. A log is parsed once and worked out once for each length it is cut to.
"""

from __future__ import annotations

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
from leveler.stored import read_jsonl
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


class StudyLogs:
    """The three logs of a reader: pages read, study blocks and quiz answers."""

    def __init__(self, reader: Reader) -> None:
        self.reader = reader
        self._reading_events = lru_cache(maxsize=1)(self._load_reading_events)
        self._study_lines = lru_cache(maxsize=1)(self._load_study_lines)
        self._quiz_records = lru_cache(maxsize=1)(self._load_quiz_records)
        self._reading = lru_cache(maxsize=4)(self._read_reading)
        self._cards = lru_cache(maxsize=4)(self._read_cards)
        self._quiz = lru_cache(maxsize=4)(self._read_quiz)
        self._memories = lru_cache(maxsize=4)(self._work_out_memories)
        self._courses = lru_cache(maxsize=4)(self._work_out_courses)

    def reading(self, now: datetime) -> ReadingSoFar:
        path = self.reader.reading_log.path
        events, times = self._reading_events(path, revision(path))
        return self._reading(path, revision(path), sum(t <= now for t in times), self._lexicon())

    def cards(self, now: datetime) -> CardsSoFar:
        path = self.reader.study_log
        lines, times = self._study_lines(path, revision(path))
        return self._cards(path, revision(path), sum(t <= now for t in times), self._lexicon())

    def quiz(self, now: datetime) -> QuizSoFar:
        path = self.reader.settings.observations
        records, times = self._quiz_records(path, revision(path))
        return self._quiz(path, revision(path), sum(t <= now for t in times), self._lexicon())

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

    def _load_study_lines(self, path: Path, _revision: int | None):
        lines = read_jsonl(path)  # each appended as it happens: already in order of time
        return lines, [datetime.fromisoformat(line["time"]) for line in lines]

    def _load_quiz_records(self, path: Path, _revision: int | None):
        records = read_records(path) if path.is_file() else []
        records.sort(key=lambda record: datetime.fromisoformat(record.time))
        return records, [datetime.fromisoformat(record.time) for record in records]

    # Each of these takes the log's first `count` entries in order of time.

    def _read_reading(
        self, path: Path, log_revision: int | None, count: int, _lexicon: int | None
    ) -> ReadingSoFar:
        events = self._reading_events(path, log_revision)[0][:count]
        resolve_page = self.reader.units_of_shown_page
        texts, views = book_texts(events, resolve_page), page_views(events)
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
        self, path: Path, log_revision: int | None, count: int, lexicon_revision: int | None
    ) -> CardsSoFar:
        lines = self._study_lines(path, log_revision)[0][:count]
        words = self.reader.lexicon(lexicon_revision).words
        state = StudyState.from_lines(lines)
        return CardsSoFar(
            state,
            tuple(occasions([], evidence_answers(lines, words), words)),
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
