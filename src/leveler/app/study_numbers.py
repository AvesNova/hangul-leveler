"""The numbers of a study block for a reader and the book they are reading: for every word the
chance known, the gain, the expected seconds and the value per second of a test, of teaching and
(for a word the blocks chose) of a review. The equations are in `study/value.py`.

`StudyNumbers.at(book, now)` computes them with the parameters of the learner model at hand; it
never waits for a fit. Everything else is as of `now`, also when that is in the past: the evidence
about each word, the memories, the cards, the place in the book, the pace, the seconds and the
lookup curve come from the logs cut at `now` (`study_logs.py`), so an answer counts at the next
call. Two things are always today's: the model's fitted parameters, and the texts (a section that is
written now may still have been to come then).

Each part is kept until something it depends on changes, so a call after an answer works out only
what the answer touches.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from itertools import chain
from pathlib import Path

import numpy as np

from leveler.app.future_text import FutureText, reading_place
from leveler.app.reader import Reader
from leveler.app.study_logs import QuizSoFar, ReadingSoFar, StudyLogs
from leveler.learner.current_strength import CountedReadings, StrengthLearner
from leveler.learner.event_replay import Occasion
from leveler.learner.ordered_readout import TAP_INDEX
from leveler.scheduling.card_memory import CardMemory, scheduled
from leveler.scheduling.knowledge_start import KnowledgeStart
from leveler.study.chance_known import days_since_review, with_memories
from leveler.study.lookup_curve import LookupCurve
from leveler.study.reading_pace import ReadingPace, reading_pace
from leveler.study.review_load import (
    NewCardForecast,
    first_week,
    new_card_seconds,
    remembered_card_seconds,
)
from leveler.study.settings import StudySettings
from leveler.study.value import (
    ActionValue,
    ReviewForecast,
    expected_lookups,
    expected_meetings,
    gain,
    value_of_teaching,
    value_of_test,
)
from leveler.study.word_memory import WordEvent, WordMemory, forecasts_before
from leveler.study.word_numbers import WordNumbers
from leveler.text.lexicon.words import is_spelled


@dataclass(frozen=True, eq=False)  # told apart by identity: it is kept and reused
class _Vocabulary:
    """The words of the numbers and their meetings, for one place in a book."""

    words: tuple[str, ...]
    numbers: dict[str, int]  # word -> its place in `words`
    word_in_book: np.ndarray  # the word's number at each meeting in the unread rest
    distances: np.ndarray  # and the eojeol until it
    outside_rates: np.ndarray  # (words,): uses per eojeol outside the app
    digest: str  # identifies all of the above


class StudyNumbers:
    """Computes `WordNumbers` from the reader's logs, texts and learner model."""

    def __init__(self, reader: Reader) -> None:
        self.reader = reader
        self.future = FutureText(reader)
        self.logs = StudyLogs(reader)
        # of two books, each without and with the chosen words that neither its texts nor the ranked
        # words of the dictionary hold
        self._vocabulary = lru_cache(maxsize=4)(self._make_vocabulary)
        self._meetings = lru_cache(maxsize=1)(self._make_meetings)  # some 60 MB a book
        self._counted_readings = lru_cache(maxsize=2)(self._count_readings)
        self._learner_with = lru_cache(maxsize=4)(self._make_learner_with)
        # of two books and the results page, and of two fits while the model is refitted
        self._fitted_recall = lru_cache(maxsize=4)(self._make_fitted_recall)
        self._recall = lru_cache(maxsize=4)(self._make_recall)
        self._fitted_read = lru_cache(maxsize=2)(self._make_fitted_read)
        self._read_without_lookup = lru_cache(maxsize=2)(self._make_read_without_lookup)

    def at(
        self,
        book: str,
        now: datetime,
        time_zone: str,
        settings: StudySettings | None = None,
        fitted: StrengthLearner | None = None,
    ) -> WordNumbers | None:
        """The numbers at `now` for a reader of `book` whose study days are those of `time_zone`,
        with the parameters of `fitted` (default: the model at hand); None without a learner model.
        Raises KeyError for a book that is not in the library."""
        settings = settings or StudySettings()
        fitted = fitted or self.reader.learner_at_hand()
        if fitted is None:
            return None
        path = self.reader.books()[book]
        reading, chosen = self.logs.reading(now), self.logs.cards(now).state.cards
        memories, card = self.logs.memories(now).memories, self.logs.courses(now)
        pace = reading_pace(reading.views, now)
        samples = self.future.sample_books(path)
        place = reading_place(reading.views, book)
        texts = (
            path,
            place,
            self.future.stamp(path),
            samples,
            tuple(self.future.stamp(sample) for sample in samples),
        )
        vocabulary = self._vocabulary(*texts, frozenset())
        if elsewhere := frozenset(chosen.keys() - vocabulary.numbers.keys()):
            vocabulary = self._vocabulary(*texts, elsewhere)
        words = vocabulary.words
        seconds, course, curve = card.seconds, card.teaching, reading.lookup_curve
        half_life = settings.half_life_days

        outside, lookups = self._meetings(vocabulary, pace, settings.outside_minutes_per_day, curve)
        teaching_gain = gain(lookups, course.rise, half_life)
        learner = self.learner_at(now, fitted)
        read_without_lookup = self._read_without_lookup(fitted, learner, words)
        chances = self.chance_known(words, now, time_zone, fitted)
        new_card = NewCardForecast.of(
            KnowledgeStart.load(self.reader.card_start),
            seconds,
            settings.days_ahead,
            settings.desired_retention,
            card.correction,
        )
        failing, passing = (new_card.after(result, read_without_lookup) for result in (False, True))
        failed, passed = first_week(failing), first_week(passing)
        seconds_if_chosen = new_card_seconds(failing, passing, chances)
        # the words that can be chosen with the memory they have
        remembered = [
            row for row, word in enumerate(words) if word in memories and word not in chosen
        ]
        seconds_if_chosen[remembered] = remembered_card_seconds(
            [memories[words[row]] for row in remembered],
            now,
            seconds,
            settings.days_ahead,
            settings.desired_retention,
            card.correction,
        )
        # their first showing is drawn in the courses, passed or not: one mean for both
        failed[remembered] = passed[remembered] = first_week(seconds_if_chosen[remembered])
        has_memory = np.array([word in memories for word in words])

        schedule = {}
        is_chosen = np.zeros(len(words), dtype=bool)
        review_gain, review_seconds = np.full((2, len(words)), np.nan)
        for word in chosen:
            memory, number = memories[word], vocabulary.numbers[word]
            schedule[word] = _scheduled(memory, settings.desired_retention)
            forecast = ReviewForecast.of(memory.state, days_since_review(memory, now))
            is_chosen[number] = True
            review_gain[number] = gain(lookups[number], forecast.rise, half_life)
            review_seconds[number] = forecast.seconds(seconds.review_passed, seconds.review_failed)
        return WordNumbers(
            at=now,
            book=book,
            place=place,
            words=words,
            rows=vocabulary.numbers,
            chance_known=chances,
            has_memory=has_memory,
            chosen=is_chosen,
            memories=memories,
            schedule=schedule,
            teaching_gain=teaching_gain,
            test=value_of_test(chances, teaching_gain, seconds.test, failed),
            teaching=value_of_teaching(chances, teaching_gain, failed, passed),
            value_once_failed=teaching_gain / failed,
            review=ActionValue(review_gain, review_seconds),
            word_in_book=vocabulary.word_in_book,
            distances=vocabulary.distances,
            general_rate=vocabulary.outside_rates,
            meetings_outside_per_day=outside,
            pace=pace,
            seconds=seconds,
            course=course,
            lookup_curve=curve,
            fitted=fitted,
            learner=learner,
            read_without_lookup=read_without_lookup,
            new_card_seconds=seconds_if_chosen,
            typical_new_card_seconds=new_card.seconds(np.array([0.5]), np.zeros(1))[0],
            correction=card.correction,
            texts=vocabulary.digest,
        )

    def chance_known(
        self,
        words: tuple[str, ...],
        now: datetime,
        time_zone: str,
        fitted: StrengthLearner | None = None,
    ) -> np.ndarray:
        """(words,): the chance known at `now` of any distinct words: the recall of a word whose
        memory counts (`study/chance_known.py`), else the learner model's, with the parameters of
        `fitted` (default: the model at hand). Raises ValueError without a learner model."""
        fitted = fitted or self.reader.learner_at_hand()
        if fitted is None:
            raise ValueError("no chance known before the first evidence")
        without_memory = self._recall(fitted, self.learner_at(now, fitted), words)
        memories = self.logs.memories(now).memories
        return with_memories(without_memory, words, memories, now, time_zone)

    def learner_at(self, now: datetime, fitted: StrengthLearner) -> StrengthLearner:
        """`fitted` believing what the evidence up to `now` says, whatever it was fitted on."""
        return self._learner_with(
            fitted, self.logs.quiz(now), self.logs.cards(now).evidence, self.logs.reading(now)
        )

    def first_sights(self, now: datetime, fitted: StrengthLearner) -> list[tuple[WordEvent, float]]:
        """The first sights up to `now` whose forecast is not logged yet, each with the forecast
        from just before it."""
        sights = self.logs.memories(now).not_taken_in
        logs = (self.logs.quiz(now), self.logs.cards(now), self.logs.reading(now))
        evidence = chain.from_iterable(log.evidence for log in logs)
        return list(zip(sights, forecasts_before(fitted, sights, evidence), strict=True))

    # Each of these is kept for as long as what it is made from stays the same (`__init__`). The
    # arrays are shared by the numbers of several moments: read-only.

    @staticmethod
    def _make_meetings(
        vocabulary: _Vocabulary,
        pace: ReadingPace,
        outside_minutes_per_day: float | None,
        curve: LookupCurve,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The meetings a day of each word outside the app, and `expected_lookups`."""
        outside = vocabulary.outside_rates * pace.outside_eojeol_per_day(outside_minutes_per_day)
        days = vocabulary.distances / pace.eojeol_per_day
        meetings = expected_meetings(vocabulary.word_in_book, days, outside)
        return _read_only(outside, expected_lookups(meetings, curve.cumulative()))

    @staticmethod
    def _make_fitted_recall(fitted: StrengthLearner, words: tuple[str, ...]) -> np.ndarray:
        """The learner model's chance known of each of `words`, on the evidence of the fit."""
        return _read_only(fitted.recall(words, _features(fitted, words)))[0]

    def _make_recall(
        self, fitted: StrengthLearner, learner: StrengthLearner, words: tuple[str, ...]
    ) -> np.ndarray:
        """The same on the evidence of `learner`: worked out again for the words whose evidence is
        not the fit's."""
        known = self._fitted_recall(fitted, words).copy()
        rows, changed = _believed_otherwise(fitted, learner, words)
        if changed:
            known[rows] = learner.recall(changed, _features(learner, changed))
        return _read_only(known)[0]

    @staticmethod
    def _make_fitted_read(fitted: StrengthLearner, words: tuple[str, ...]) -> np.ndarray:
        """The chance that each of `words` is read without a lookup, on the evidence of the fit."""
        return _read_only(_chance_read(fitted, words))[0]

    def _make_read_without_lookup(
        self, fitted: StrengthLearner, learner: StrengthLearner, words: tuple[str, ...]
    ) -> np.ndarray:
        """The same on the evidence of `learner`: worked out again for the words whose evidence or
        meetings passed are not the fit's."""
        read = self._fitted_read(fitted, words).copy()
        rows, changed = _believed_otherwise(fitted, learner, words)
        if changed:
            read[rows] = _chance_read(learner, changed)
        return _read_only(read)[0]

    @staticmethod
    def _count_readings(fitted: StrengthLearner, reading: ReadingSoFar) -> CountedReadings:
        return fitted.count_readings(reading.evidence)

    def _make_learner_with(
        self,
        fitted: StrengthLearner,
        quiz: QuizSoFar,
        in_blocks: tuple[Occasion, ...],
        reading: ReadingSoFar,
    ) -> StrengthLearner:
        return fitted.with_evidence(
            [*quiz.evidence, *in_blocks], self._counted_readings(fitted, reading)
        )

    def _make_vocabulary(
        self,
        path: Path,
        place: tuple[int, int],
        stamp: tuple,
        samples: tuple[Path, ...],
        sample_stamps: tuple,
        more_words: frozenset[str],
    ) -> _Vocabulary:
        ahead = self.future.words_ahead(path, place, stamp)
        _, rates = self.future.general_rates(samples, sample_stamps)
        words = tuple(sorted({*rates, *(w for w in ahead.words if not is_spelled(w)), *more_words}))
        numbers = {word: number for number, word in enumerate(words)}
        rows = [(numbers[w], i) for i, w in enumerate(ahead.words) if w in numbers]
        word_in_book, meeting = np.array(rows, dtype=int).reshape(-1, 2).T
        distances = ahead.distances[meeting]
        outside_rates = np.array([rates.get(word, 0.0) for word in words])
        digest = hashlib.sha256("\n".join(words).encode())
        for values in (word_in_book, distances, outside_rates):
            digest.update(np.ascontiguousarray(values).tobytes())
        return _Vocabulary(
            words, numbers, word_in_book, distances, outside_rates, digest.hexdigest()[:16]
        )


@lru_cache(maxsize=4096)
def _scheduled(memory: WordMemory, desired_retention: float) -> CardMemory:
    return scheduled(memory.state, memory.last_review, desired_retention, memory.fuzz_draw)


def _read_only(*arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    for array in arrays:
        array.setflags(write=False)
    return arrays


def _features(learner: StrengthLearner, words: Sequence[str]) -> list:
    return [learner.source.features_of_word(word) for word in words]


def _chance_read(learner: StrengthLearner, words: Sequence[str]) -> np.ndarray:
    return 1.0 - learner.reading_outcomes(words, learner.passed_meetings(words))[:, TAP_INDEX]


def _believed_otherwise(
    fitted: StrengthLearner, learner: StrengthLearner, words: tuple[str, ...]
) -> tuple[list[int], list[str]]:
    """The words, and their places in `words`, whose evidence or meetings passed differ between
    the two."""
    otherwise = set(fitted.words_believed_otherwise(learner))
    rows = [row for row, word in enumerate(words) if word in otherwise]
    return rows, [words[row] for row in rows]
