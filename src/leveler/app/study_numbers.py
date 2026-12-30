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
from leveler.app.study_logs import CardsSoFar, QuizSoFar, ReadingSoFar, StudyLogs
from leveler.learner.current_strength import StrengthLearner
from leveler.learner.ordered_readout import TAP_INDEX
from leveler.scheduling.card_memory import CardMemory, scheduled
from leveler.scheduling.knowledge_start import KnowledgeStart
from leveler.study.chance_known import days_since_review, with_memories
from leveler.study.reading_pace import reading_pace
from leveler.study.review_load import NewCardForecast, first_week, remembered_card_seconds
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


@dataclass(frozen=True)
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
        self._vocabulary = lru_cache(maxsize=2)(self._make_vocabulary)
        self._learner_with = lru_cache(maxsize=4)(self._make_learner_with)
        # (words, the learner's fingerprint) -> the learner model's chance known of each word
        self._chances = lru_cache(maxsize=2)(self._make_chances)
        self._reading_forecasts = lru_cache(maxsize=2)(self._make_reading_forecasts)

    def at(
        self,
        book: str,
        now: datetime,
        settings: StudySettings | None = None,
        fitted: StrengthLearner | None = None,
    ) -> WordNumbers | None:
        """The numbers at `now` for a reader of `book`, with the parameters of `fitted` (default:
        the model at hand); None without a learner model. Raises KeyError for a book that is not
        in the library."""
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
        vocabulary = self._vocabulary(
            path,
            place,
            self.future.stamp(path),
            samples,
            tuple(self.future.stamp(sample) for sample in samples),
            frozenset(chosen),
        )
        words = vocabulary.words
        seconds, course, curve = card.seconds, card.teaching, reading.lookup_curve
        half_life = settings.half_life_days

        outside = vocabulary.outside_rates * pace.outside_eojeol_per_day(
            settings.outside_minutes_per_day
        )
        days = vocabulary.distances / pace.eojeol_per_day
        lookups = expected_lookups(
            expected_meetings(vocabulary.word_in_book, days, outside), curve.cumulative()
        )
        teaching_gain = gain(lookups, course.rise, half_life)
        learner = self.learner_at(now, fitted)
        chances = with_memories(
            self.chances_without_memories(fitted, learner, words), words, memories, now
        )

        read_without_lookup = self.reading_forecasts(fitted, learner, words)
        new_card = NewCardForecast.of(
            KnowledgeStart.load(self.reader.card_start),
            seconds,
            settings.days_ahead,
            settings.desired_retention,
            card.correction,
        )
        failed, passed = (
            first_week(new_card.after(result, read_without_lookup)) for result in (False, True)
        )
        new_card_seconds = new_card.seconds(read_without_lookup, chances)
        # the words that can be chosen with the memory they have
        remembered = [
            row for row, word in enumerate(words) if word in memories and word not in chosen
        ]
        new_card_seconds[remembered] = remembered_card_seconds(
            [memories[words[row]] for row in remembered],
            now,
            seconds,
            settings.days_ahead,
            settings.desired_retention,
            card.correction,
        )
        # their first showing is drawn in the courses, passed or not: one mean for both
        failed[remembered] = passed[remembered] = first_week(new_card_seconds[remembered])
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
            new_card_seconds=new_card_seconds,
            typical_new_card_seconds=new_card.seconds(np.array([0.5]), np.zeros(1))[0],
            correction=card.correction,
            texts=vocabulary.digest,
        )

    def chance_known(self, words: Sequence[str], now: datetime) -> np.ndarray:
        """(words,): the chance known at `now` of any distinct words: the recall of a word that has
        a memory, else the learner model's. Raises ValueError without a learner model."""
        fitted = self.reader.learner_at_hand()
        if fitted is None:
            raise ValueError("no chance known before the first evidence")
        without_memory = self.learner_at(now, fitted).recall(words, _features(fitted, words))
        return with_memories(without_memory, words, self.logs.memories(now).memories, now)

    def learner_at(self, now: datetime, fitted: StrengthLearner) -> StrengthLearner:
        """`fitted` believing what the evidence up to `now` says, whatever it was fitted on."""
        return self._learner_with(
            fitted,
            self.logs.quiz(now),
            self.logs.cards(now),
            self.logs.reading(now),
        )

    def first_sights(self, now: datetime, fitted: StrengthLearner) -> list[tuple[WordEvent, float]]:
        """The first sights up to `now` whose forecast is not logged yet, each with the forecast
        from just before it."""
        sights = self.logs.memories(now).not_taken_in
        logs = (self.logs.quiz(now), self.logs.cards(now), self.logs.reading(now))
        evidence = chain.from_iterable(log.evidence for log in logs)
        return list(zip(sights, forecasts_before(fitted, sights, evidence), strict=True))

    def chances_without_memories(
        self, fitted: StrengthLearner, learner: StrengthLearner, words: tuple[str, ...]
    ) -> np.ndarray:
        """The learner model's chance known of `words`: that of the fit, worked out again for the
        words whose evidence is not the fit's."""
        chances = self._chances(fitted, words).copy()
        numbers = {word: number for number, word in enumerate(words)}
        changed = [w for w in fitted.words_believed_otherwise(learner) if w in numbers]
        if changed:
            rows = [numbers[word] for word in changed]
            chances[rows] = learner.recall(changed, _features(learner, changed))
        return chances

    def reading_forecasts(
        self, fitted: StrengthLearner, learner: StrengthLearner, words: tuple[str, ...]
    ) -> np.ndarray:
        """The chance that each of `words` is read without a lookup, as
        `chances_without_memories`."""
        forecasts = self._reading_forecasts(fitted, words).copy()
        numbers = {word: number for number, word in enumerate(words)}
        changed = [w for w in fitted.words_believed_otherwise(learner) if w in numbers]
        rows = [numbers[word] for word in changed]
        forecasts[rows] = 1.0 - learner.reading_outcomes(changed)[:, TAP_INDEX]
        return forecasts

    @staticmethod
    def _make_reading_forecasts(fitted: StrengthLearner, words: tuple[str, ...]) -> np.ndarray:
        return 1.0 - fitted.reading_outcomes(words)[:, TAP_INDEX]

    @staticmethod
    def _make_chances(fitted: StrengthLearner, words: tuple[str, ...]) -> np.ndarray:
        return fitted.recall(words, _features(fitted, words))

    @staticmethod
    def _make_learner_with(
        fitted: StrengthLearner, quiz: QuizSoFar, cards: CardsSoFar, reading: ReadingSoFar
    ) -> StrengthLearner:
        return fitted.with_evidence([*quiz.evidence, *cards.evidence, *reading.evidence])

    def _make_vocabulary(
        self,
        path: Path,
        place: tuple[int, int],
        stamp: tuple,
        samples: tuple[Path, ...],
        sample_stamps: tuple,
        chosen: frozenset[str],
    ) -> _Vocabulary:
        ahead = self.future.words_ahead(path, place, stamp)
        _, rates = self.future.general_rates(samples, sample_stamps)
        words = tuple(sorted({*rates, *(w for w in ahead.words if not is_spelled(w)), *chosen}))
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


def _features(learner: StrengthLearner, words: Sequence[str]) -> list:
    return [learner.source.features_of_word(word) for word in words]
