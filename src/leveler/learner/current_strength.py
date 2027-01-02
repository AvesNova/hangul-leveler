"""Cached shared continuous strength for reader, quiz selection and text scoring.

The learner is the static (constant-learner) model fitted on all quiz and reading evidence (quiz
answers, front-only tests, a card's first showing, reading), each reading outcome at its own repeat
count and lasting count (strength_models.py, repeat_curve.py, lasting_count.py). A reading forecast
is three-way and ordered (ordered_readout.py): P(tap), P(check), P(no tap); the gloss is opened
on a tap or a check, so the expected gloss openings of a text are the sum of 1 - P(no tap) over
its words. Reading forecasts are for one book: a book with reading evidence uses its own
tap-rate offset (strength_models), any other book the offset of the book read most recently.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

import numpy as np

from leveler.learner.event_replay import (
    EMISSIONS,
    QUIZ,
    Occasion,
    ReadingCell,
    evidence_books,
    is_reading_outcome,
    occasions,
    reading_cells,
    word_emission_counts,
)
from leveler.learner.features import LexicalDesign, WordFeatures, WordFeatureSource
from leveler.learner.lasting_count import TextRead, passed_counts
from leveler.learner.observations import Observation, read_observations
from leveler.learner.ordered_readout import NO_TAP_INDEX, READING_OUTCOMES, TAP_INDEX
from leveler.learner.reading_counts import ReadingCounts
from leveler.learner.reading_events import ReadingEvent
from leveler.learner.reading_evidence import PageResolver
from leveler.learner.repeat_curve import PlacedUnit, repeat_counts
from leveler.learner.strength_models import CONTINUOUS_POINTS, Evidence, Readout, StrengthModel
from leveler.text.lexicon.table import Lexicon, Resolved
from leveler.text.scorer import scored_words, unit_reading_probability

# Part of every cached fit's key: bump it when the fitting code or the meaning of a fitted
# parameter changes, so older cached fits are refitted, never read as current ones.
# 6: the reading outcome is three-way and ordered (a check is no longer read as a no-tap).
# 7: four-button quiz answers have emission groups of their own.
# 8: every reading outcome enters at its own repeat count; shift and decay are fitted with it.
# 9: a word is a distinct word of the dictionary (homonyms apart), no longer a spelling.
# 10: the fit is Newton's method, which ends closer to the optimum than the search before it.
# 11: a lasting credit for every earlier meeting passed without an opening.
# 12: a book's own words (names, invented words) are words of the model, with a number for books
#     read before and one for the others.
# 13: every word with a dictionary entry has its own class and level; "no entry" is for words
#     without one.
MODEL_VERSION = 13
# The name a logged forecast of a page view carries (`ReadingEvent.baseline_model`).
FORECAST_MODEL = f"shared_continuous_strength_v{MODEL_VERSION}"
BATCH_WORDS = 2048
_FIT_LOCK = Lock()


class NoObservations(Exception):
    """There is no evidence about any word, so there is nothing to fit."""


@dataclass(frozen=True, eq=False)
class CountedReadings:
    """Reading outcomes counted for one list of books, and the text they were read in. They are most
    of the evidence and change only when a page was read, so whoever forecasts often keeps them."""

    counts: Counter[ReadingCell]
    outcomes: int
    read: TextRead

    @classmethod
    def of(cls, events: Sequence[Occasion], books: tuple[str, ...]) -> CountedReadings:
        """The reading outcomes and the uses in text read among `events`."""
        return cls(
            reading_cells(events, books), sum(map(is_reading_outcome, events)), TextRead.of(events)
        )


class StrengthLearner:
    """Forecast a lexical prior or a word posterior for both channels."""

    def __init__(
        self,
        lexical: LexicalDesign,
        fit: StrengthModel,
        evidence: Evidence,
        words: Sequence[str],
        books: tuple[str, ...],
        reading_count: int,
        quiz_count: int,
        read: TextRead,
        fingerprint: str,
    ) -> None:
        self.lexical = lexical
        self.source = lexical.source
        self.fit = fit
        self.evidence = evidence  # the fit's evidence, one row per word of `words`
        self.rows = {word: row for row, word in enumerate(words)}  # the words with evidence
        self.books = books
        self.reading_count = reading_count
        self.quiz_count = quiz_count
        self.read = read  # the text the reading outcomes are from
        self.fingerprint = fingerprint
        self.word_reading = lru_cache(maxsize=16384)(self._word_reading)

    def _input(
        self,
        words: Sequence[str],
        features: Sequence[WordFeatures | None] | None = None,
    ) -> tuple[np.ndarray, Evidence]:
        """The lexical design and the evidence of `words` (none for a word without any)."""
        return self.lexical.transform(words, features), self._evidence_of(words)

    def _evidence_of(self, words: Sequence[str]) -> Evidence:
        rows = [self.rows.get(word) for word in words]
        seen = np.array([row is not None for row in rows], dtype=bool)
        known = [row for row in rows if row is not None]
        quiz = np.zeros((len(words), self.evidence.quiz.shape[1]))
        quiz[seen] = self.evidence.quiz[known]
        return Evidence(quiz, self.evidence.reading.of_words(rows))

    def book_slot(self, book: str | None) -> int:
        """The evidence slot whose offset forecasts reading in `book`: its own if it has reading
        evidence, else the most recently read book's (0, no offset, before any reading)."""
        if book in self.books:
            return self.books.index(book) + 1
        return len(self.books)

    def passed_meetings(self, words: Sequence[str]) -> list[int]:
        """The lasting count u of words asked about on their own, in no text: their meetings so far
        that were passed without an opening."""
        return [self.read.passed_so_far(word) for word in words]

    def reading_outcomes(
        self,
        words: Sequence[str],
        passed: Sequence[int],
        repeats: Sequence[int] | None = None,
        book: str | None = None,
    ) -> np.ndarray:
        """(words, 3): averaged-context P(tap), P(check), P(no tap) in `book` (see book_slot).
        `passed` is each occurrence's lasting count u (`passed_meetings` for words on their own),
        `repeats` its repeat count k (repeat_curve.py; default 0: no recent use)."""
        if not len(words):
            return np.empty((0, 3))
        passed = np.asarray(passed, dtype=float)
        counts = np.zeros(len(words)) if repeats is None else np.asarray(repeats, dtype=float)
        if not len(words) == len(passed) == len(counts):
            raise ValueError(
                f"{len(words)} words with {len(passed)} lasting and {len(counts)} repeat counts"
            )
        batches = []
        for start in range(0, len(words), BATCH_WORDS):
            batch = words[start : start + BATCH_WORDS]
            lexical, evidence = self._input(batch)
            batches.append(
                self.fit.reading_outcomes(
                    lexical,
                    evidence,
                    passed[start : start + BATCH_WORDS],
                    np.full(len(batch), self.book_slot(book)),
                    counts[start : start + BATCH_WORDS],
                )
            )
        return np.concatenate(batches)

    def reading(
        self,
        words: Sequence[str],
        passed: Sequence[int],
        repeats: Sequence[int] | None = None,
        book: str | None = None,
    ) -> np.ndarray:
        """Averaged-context no-tap probabilities (the gloss stays closed: neither a lookup nor
        a check), the no-tap column of `reading_outcomes`."""
        return self.reading_outcomes(words, passed, repeats, book)[:, NO_TAP_INDEX]

    def unit_outcomes(
        self,
        units: Sequence[Resolved | str],
        repeats: Sequence[int],
        passed: Sequence[int],
        book: str | None,
    ) -> np.ndarray:
        """(units, 3): P(tap), P(check), P(no tap) of each content unit at its repeat count and its
        lasting count `passed`, as the level scorer reads it (`unit_reading_probability`; a bare
        distinct word is read as itself). The scorer's rule is applied to both cumulative
        probabilities: a compound is read without a tap when every part is, and without a lookup
        when no part is looked up. Its parts are read at the counts of the compound.
        One batched model call for every (word, repeat count, lasting count) needed."""
        counts = list(zip(repeats, passed, strict=True))
        needed = sorted(
            {
                (word, *count)
                for unit, count in zip(units, counts, strict=True)
                for word in _scored_words(unit)
            }
        )
        values = self.reading_outcomes(
            [word for word, _, _ in needed],
            [u for _, _, u in needed],
            [k for _, k, _ in needed],
            book,
        )
        no_tap = dict(zip(needed, values[:, NO_TAP_INDEX].tolist(), strict=True))
        not_looked_up = dict(zip(needed, (1 - values[:, TAP_INDEX]).tolist(), strict=True))
        outcomes = np.empty((len(units), 3))
        for row, (unit, count) in enumerate(zip(units, counts, strict=True)):
            closed, clear = (
                probabilities[unit, *count]
                if isinstance(unit, str)
                else unit_reading_probability(
                    unit,
                    lambda word, _unit, _repeats, known=probabilities, at=count: known[word, *at],
                )
                for probabilities in (no_tap, not_looked_up)
            )
            outcomes[row] = (1 - clear, clear - closed, closed)
        return outcomes

    def unit_no_tap(
        self,
        units: Sequence[Resolved | str],
        repeats: Sequence[int],
        passed: Sequence[int],
        book: str | None,
    ) -> list[float]:
        """The no-tap probability of each content unit at its two counts: the no-tap column
        of `unit_outcomes`. One minus it is the chance its gloss is opened (lookup or check)."""
        return self.unit_outcomes(units, repeats, passed, book)[:, NO_TAP_INDEX].tolist()

    def forecast_reading(
        self, before: Sequence[PlacedUnit], units: Sequence[PlacedUnit], book: str | None
    ) -> list[float]:
        """The no-tap probability (gloss not opened: no lookup, no check) of each content unit
        of a text in `book`, given in reading
        order and placed from the text's start: `before` are the content units of the text
        before it that its counts reach (`repeat_curve.units_before`, placed before 0).
        Each unit's repeat count (`repeat_counts`) and lasting count (`passed_counts`) are of those
        and of the text's earlier units. A unit counts as read only when this learner has the
        reading among its evidence, so that no use is counted both as read and as still to come.
        The one scorer of the reader, the rewrite plan, its check and each attempt."""
        every = [*before, *units]
        words = [placed.unit.word for placed in every]
        repeats = repeat_counts(words, [placed.eojeol for placed in every], len(before))
        passed = passed_counts(
            words, [placed.read for placed in every], self.read.passed_so_far, len(before)
        )
        return self.unit_no_tap([placed.unit for placed in units], repeats, passed, book)

    def _word_reading(self, word: str, unit: str, appearance: int) -> float:
        """P(no tap) of `word` in the unit `unit` of a text of no book that was not read yet, which
        has the unit `appearance` times before: the `WordProbability` of the text scorer
        (cached as `word_reading`)."""
        passed = self.read.passed_so_far(unit) + appearance
        return float(self.reading([word], [passed], [appearance])[0])

    def readout(
        self,
        words: Sequence[str],
        features: Sequence[WordFeatures | None],
    ) -> Readout:
        """The chance known of each word (`StrengthModel.quiz_readout`) and its variance."""
        if not len(words):
            return Readout(np.empty(0), np.empty(0))
        batches = []
        for start in range(0, len(words), BATCH_WORDS):
            section = slice(start, start + BATCH_WORDS)
            batches.append(self.fit.quiz_readout(*self._input(words[section], features[section])))
        return Readout(
            np.concatenate([batch.recall for batch in batches]),
            np.concatenate([batch.recall_variance for batch in batches]),
        )

    def recall(self, words: Sequence[str], features: Sequence[WordFeatures]) -> np.ndarray:
        """The chance known of each word: that a test of the word alone gets the top one of the
        four buttons."""
        return self.readout(words, features).recall

    def count_readings(self, events: Sequence[Occasion]) -> CountedReadings:
        """The reading outcomes among `events`, for `with_evidence`. Reading in a book the fit does
        not know counts under the offset such a book is forecast with (`book_slot`)."""
        # the text read keeps the book each use was in
        placed = self._in_books_of_the_fit(events)
        return replace(CountedReadings.of(placed, self.books), read=TextRead.of(events))

    def _in_books_of_the_fit(self, events: Sequence[Occasion]) -> list[Occasion]:
        latest = self.books[-1] if self.books else None
        return [
            event if event.book is None or event.book in self.books else replace(event, book=latest)
            for event in events
        ]

    def with_evidence(
        self, events: Sequence[Occasion], readings: CountedReadings
    ) -> StrengthLearner:
        """What is believed of each word on the quiz answers among `events` and on `readings`
        (`count_readings`) alone, with the fitted parameters left as they are: right after new
        answers, or as of an earlier moment, without a fit. They are all the
        evidence, not an addition, so nothing counts twice; this learner itself when it was fitted
        on the same."""
        answers = [event for event in events if event.channel == QUIZ]
        words, evidence = _evidence(answers, readings.counts, self.books)
        if (
            words == list(self.rows)
            and np.array_equal(evidence.quiz, self.evidence.quiz)
            and evidence.reading.equals(self.evidence.reading)
            and readings.read == self.read
        ):
            return self
        design = _Design(
            len(answers),
            readings.outcomes,
            self.books,
            words,
            self.lexical,
            np.empty(0),
            evidence,
            readings.read,
        )
        digest = hashlib.sha256(self.fingerprint.encode())
        digest.update(design.beliefs())
        return design.learner(self.fit, digest.hexdigest())

    def recall_without_evidence(self, words: Sequence[str]) -> np.ndarray:
        """The chance known of each word before any evidence about the word itself."""
        none = np.zeros((len(words), len(self.books) + 1, len(EMISSIONS)))
        return self.fit.quiz_readout(
            self.lexical.transform(words), Evidence.first_meetings(none)
        ).recall

    def recall_by_part(
        self, events: Sequence[Occasion], parts: Sequence[int]
    ) -> list[tuple[str, int, float]]:
        """The chance known as the evidence came in, with the fitted parameters left as they are.
        `parts` says for each of `events` which part of the time it belongs to, numbered in order.
        A row (word, part, chance) for each word and part with evidence about it, by word and part:
        the chance on all its evidence up to the end of the part."""
        numbers: dict[tuple[str, int], str] = {}  # each word's part counted as a word of its own
        in_parts = [
            replace(event, word=numbers.setdefault((event.word, part), str(len(numbers))))
            for event, part in zip(self._in_books_of_the_fit(events), parts, strict=True)
        ]
        answers = [event for event in in_parts if event.channel == QUIZ]
        names, evidence = _evidence(answers, reading_cells(in_parts, self.books), self.books)
        if not names:
            return []
        key_of = {number: key for key, number in numbers.items()}
        keys = [key_of[name] for name in names]
        order = sorted(range(len(keys)), key=keys.__getitem__)
        words = [keys[row][0] for row in order]
        first = np.array([at == 0 or words[at - 1] != word for at, word in enumerate(words)])
        every_word = [word for word, starts in zip(words, first, strict=True) if starts]
        recall = self.fit.recall_as_evidence_adds_up(
            self.lexical.transform(every_word)[np.cumsum(first) - 1],
            Evidence(evidence.quiz[order], evidence.reading.of_words(order)),
            first,
        )
        return [(*keys[row], chance) for row, chance in zip(order, recall.tolist(), strict=True)]

    def words_believed_otherwise(self, other: StrengthLearner) -> list[str]:
        """The words whose evidence or lasting count differs between two learners of the same
        fit."""
        both = list({**self.rows, **other.rows, **self.read.passed, **other.read.passed})
        ours, theirs = self._evidence_of(both), other._evidence_of(both)
        differ = (ours.quiz != theirs.quiz).any(axis=1)
        differ |= ours.reading.words_that_differ(theirs.reading)
        differ |= np.not_equal(self.passed_meetings(both), other.passed_meetings(both))
        return [word for word, differs in zip(both, differ, strict=True) if differs]

    def words_of_spellings(self, spellings: Sequence[tuple[str, str]]) -> list[str]:
        """The distinct word each (spelling, word class) stands for where only a spelling is
        known (a bare quiz item, a word list): the word of its most basic
        entry (`WordIndex.default`; of any word class when the class is empty)."""
        index = self.source.lexicon.words
        return [index.default(spelling, word_class) for spelling, word_class in spellings]

    def spelling_readout(self, spellings: Sequence[tuple[str, str]]) -> Readout:
        """`readout` of the distinct word each (spelling, word class) stands for."""
        words = self.words_of_spellings(spellings)
        return self.readout(words, [self.source.features_of_word(word) for word in words])


def _scored_words(unit: Resolved | str) -> list[str]:
    return [unit] if isinstance(unit, str) else scored_words(unit)


@dataclass(frozen=True)
class _Design:
    """The evidence a fit is made on: each word's quiz answers and reading outcomes at their
    counts of earlier uses, and the lexical design, words sorted; and the text read."""

    quiz_count: int
    reading_count: int
    books: tuple[str, ...]
    words: list[str]
    lexical: LexicalDesign
    features: np.ndarray
    evidence: Evidence
    read: TextRead

    def beliefs(self) -> bytes:
        """Identifies the evidence and the lasting counts, for a fingerprint."""
        named = json.dumps([self.words, self.read.passed], ensure_ascii=False).encode()
        return named + self.evidence.quiz.tobytes() + self.evidence.reading.tobytes()

    def learner(self, fit: StrengthModel, fingerprint: str) -> StrengthLearner:
        return StrengthLearner(
            self.lexical,
            fit,
            self.evidence,
            self.words,
            self.books,
            self.reading_count,
            self.quiz_count,
            self.read,
            fingerprint,
        )

    def warm_start(self, fit: StrengthModel | None, books: Sequence[str]) -> np.ndarray | None:
        """The parameters of `fit` (fitted with `books`) as the start of this design's fit."""
        if fit is None:
            return None
        return fit.parameters(self.books, books, self.features.shape[1])


def _evidence(
    answers: Sequence[Occasion], reading: Counter[ReadingCell], books: tuple[str, ...]
) -> tuple[list[str], Evidence]:
    """The words with evidence, sorted, and the evidence of each. `answers`: quiz occasions;
    `reading`: the `reading_cells` of the reading outcomes."""
    quiz = word_emission_counts(answers)
    words = sorted(
        {word for word, values in quiz.items() if values.any()} | {word for word, *_ in reading}
    )
    quiz_counts = np.zeros((len(words), len(EMISSIONS)))
    rows = {word: row for row, word in enumerate(words)}
    for word in quiz.keys() & rows.keys():
        quiz_counts[rows[word]] = quiz[word][0]
    cells = [(rows[word], *cell) for word, *cell, _ in reading]
    outcomes = np.zeros((len(reading), len(READING_OUTCOMES)))
    for number, (key, count) in enumerate(reading.items()):
        outcomes[number, key[-1]] = count
    return words, Evidence(
        quiz_counts, ReadingCounts.of(len(words), len(books) + 1, cells, outcomes)
    )


def _design(source: WordFeatureSource, events: Sequence[Occasion]) -> _Design:
    books = evidence_books(events)
    answers = [event for event in events if event.channel == QUIZ]
    readings = CountedReadings.of(events, books)
    words, evidence = _evidence(answers, readings.counts, books)
    if not words:
        raise NoObservations("need at least one completed reading or real-word quiz observation")
    lexical = LexicalDesign(source, words)
    features = lexical.transform(words)
    return _Design(
        len(answers), readings.outcomes, books, words, lexical, features, evidence, readings.read
    )


def fit_strength_learner(
    source: WordFeatureSource,
    events: Sequence[Occasion],
    warm_start: StrengthLearner | None = None,
) -> StrengthLearner:
    """Fit the static model on `events`, uncached (for replaying earlier states), from
    `warm_start`'s parameters if given (a fit on fewer events: same optimum, fewer steps)."""
    design = _design(source, events)
    initial = None if warm_start is None else design.warm_start(warm_start.fit, warm_start.books)
    fit = StrengthModel.fit(design.features, design.evidence, CONTINUOUS_POINTS, initial=initial)
    return design.learner(fit, "")


class CachedStaticFits:
    """Static fits kept on disk across runs, by a digest of everything a fit and its learner depend
    on: the model version, the word facts, the lexicon and the design (words, books, evidence, the
    meetings passed). Each entry keeps the books it was fitted with, so the newest one can
    warm-start a new fit."""

    def __init__(self, source: WordFeatureSource, identity: bytes, path: Path):
        self.source = source
        self.identity = identity
        self.path = path
        self.fits: dict[str, tuple[tuple[str, ...], StrengthModel]] = (
            pickle.loads(path.read_bytes()) if path.is_file() else {}
        )
        self.used: set[str] = set()

    def key(self, design: _Design) -> str:
        digest = hashlib.sha256(self.identity)
        digest.update(json.dumps(design.books, ensure_ascii=False).encode())
        digest.update(design.features.tobytes())
        digest.update(design.beliefs())
        return digest.hexdigest()

    def fit(
        self, events: Sequence[Occasion], warm_start: StrengthLearner | None = None
    ) -> StrengthLearner:
        """The fit on `events`, from the cache or fitted from `warm_start` (default: the
        newest fit in the cache)."""
        design = _design(self.source, events)
        key = self.key(design)
        if key not in self.fits:
            if warm_start is not None:
                start = design.warm_start(warm_start.fit, warm_start.books)
            elif self.fits:
                books, newest = next(reversed(self.fits.values()))
                start = design.warm_start(newest, books)
            else:
                start = None
            fit = StrengthModel.fit(
                design.features, design.evidence, CONTINUOUS_POINTS, initial=start
            )
            self.fits[key] = (design.books, fit)
        self.used.add(key)
        return design.learner(self.fits[key][1], key)

    def save(self) -> None:
        """Keep the fits used by this run only, so the file does not grow without end."""
        kept = {key: fit for key, fit in self.fits.items() if key in self.used}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.path.parent, delete=False) as temporary:
            try:
                pickle.dump(kept, temporary)
                temporary.close()
                Path(temporary.name).replace(self.path)
            finally:
                Path(temporary.name).unlink(missing_ok=True)


def fit_identity(facts: bytes, lexicon: Lexicon, source: WordFeatureSource) -> bytes:
    """What every cached static fit depends on besides its own evidence: the model version,
    the quadrature size, the word facts and the lexicon. A change to any makes every cached
    fit's key new, so it is refitted."""
    identity = hashlib.sha256(f"shared-strength/{MODEL_VERSION}/{CONTINUOUS_POINTS}".encode())
    identity.update(facts)
    lexicon_identity = (lexicon.meta or {}).get("fingerprint")
    if lexicon_identity is None:
        lexicon_identity = sorted((word, source.frequency_rank(word)) for word in lexicon.by_lemma)
    identity.update(json.dumps(lexicon_identity, ensure_ascii=False).encode())
    return identity.digest()


def current_strength(
    lexicon: Lexicon,
    quiz_log: Path,
    facts_path: Path,
    cache_dir: Path,
    events: Sequence[ReadingEvent],
    resolve_page: PageResolver | None,
    block_answers: Sequence[Observation],
    read_before: Callable[[str], bool],
) -> StrengthLearner:
    """Fit or reuse the static model on all quiz answers, the `block_answers` of the study
    blocks (`Reader.block_answers`; they are not in the quiz log) and every reading outcome of the
    reading log `events` at its counts of earlier uses (`rolling_origin.reading_occasions`), whose
    pages `resolve_page` analyses (None only without events). `read_before`: whether the reader had
    read a book before (`BooksReadBefore`)."""
    from leveler.learner.rolling_origin import book_texts, reading_occasions

    quizzes = read_observations(quiz_log) if quiz_log.exists() else []
    facts = facts_path.read_bytes() if facts_path.is_file() else b"{}"
    source = WordFeatureSource(lexicon, json.loads(facts), read_before)
    texts = book_texts(events, resolve_page) if events else {}
    all_occasions = [
        *occasions([], [*quizzes, *block_answers], lexicon.words),
        *reading_occasions(texts),
    ]
    with _FIT_LOCK:
        # a file per model version: the newest fit in it starts the next one, so all of them must
        # have the parameters of this version
        fits = CachedStaticFits(
            source,
            fit_identity(facts, lexicon, source),
            cache_dir / f"static_fits_{MODEL_VERSION}.pickle",
        )
        known = len(fits.fits)
        learner = fits.fit(all_occasions)
        if len(fits.fits) > known:
            print("fitted the static learner model", file=sys.stderr)
        fits.save()
    return learner
