"""The numbers of every word at one moment, as a block decides on them. `app/study_numbers.py`
computes them; the equations are in `value.py`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from leveler.learner.current_strength import StrengthLearner
from leveler.scheduling.card_memory import CardMemory
from leveler.study.answer_times import ExpectedSeconds, TeachingCourse
from leveler.study.lookup_curve import LookupCurve
from leveler.study.reading_pace import ReadingPace
from leveler.study.recall_correction import RecallCorrection
from leveler.study.value import ActionValue
from leveler.study.word_memory import WordMemory


@dataclass(frozen=True)
class WordNumbers:
    """Arrays have one entry per word of `words`: every ranked word of the dictionary, every
    dictionary word ahead in the book, and every word the blocks chose. Gains are in understood
    meetings, discounted; values per second in gain per second."""

    at: datetime
    book: str
    place: tuple[int, int]  # (chapter, eojeol in it) up to which the book was read
    words: tuple[str, ...]  # distinct words
    rows: Mapping[str, int]  # word -> its place in `words`
    chance_known: np.ndarray
    has_memory: np.ndarray  # the reader saw its answer before (`word_memory.py`)
    chosen: np.ndarray  # it has a card in the blocks: only these have due times and reviews
    memories: Mapping[str, WordMemory]  # of every word that has one, also outside `words`
    schedule: Mapping[str, CardMemory]  # word -> when a chosen word is due
    teaching_gain: np.ndarray  # G: of teaching the word if it is not known
    test: ActionValue  # with the teaching of the word when it fails
    teaching: ActionValue  # starting a card now, at the chance known now
    # the gain per second of teaching the word when it has just failed a test
    value_once_failed: np.ndarray
    review: ActionValue  # NaN for a word that is not chosen
    word_in_book: np.ndarray  # the row of the word at each meeting in the unread rest, in order
    distances: np.ndarray  # and the eojeol until it
    general_rate: np.ndarray  # uses per eojeol of general Korean
    meetings_outside_per_day: np.ndarray
    pace: ReadingPace
    seconds: ExpectedSeconds
    course: TeachingCourse
    lookup_curve: LookupCurve
    fitted: StrengthLearner  # the fit whose parameters were used
    learner: StrengthLearner  # the same, believing the evidence up to `at`
    # The chance that each word is read without being looked up if met now, with its meetings so
    # far: what the memory of a word without one would start from (`KnowledgeStart.first_state`).
    read_without_lookup: np.ndarray
    new_card_seconds: np.ndarray  # (words, days + 1): of a word chosen now, today and later
    typical_new_card_seconds: np.ndarray  # (days + 1,): not known, even chances of being read
    correction: RecallCorrection  # of the recall that forecasts of coming reviews go by
    texts: str  # identifies the words ahead and the general rates

    @property
    def meetings_in_book(self) -> np.ndarray:
        return np.bincount(self.word_in_book, minlength=len(self.words))

    @property
    def learner_fingerprint(self) -> str:
        return self.learner.fingerprint

    def number(self, word: str) -> int:
        return self.rows[word]

    def next_meetings(self, word: str, most: int) -> list[int]:
        """The eojeol until each of the word's next `most` meetings in the book."""
        return self.distances[self.word_in_book == self.rows[word]][:most].tolist()
