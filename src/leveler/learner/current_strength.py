"""Cached shared continuous strength for reader, quiz selection and text scoring.

The learner is the static (constant-learner) model fitted on all quiz and reading evidence, with
the repeat curve fitted on the reading log's (present, later occurrence) pairs
(`rolling_origin.py`). A reading forecast is three-way and ordered (ordered_readout.py): P(tap),
P(check), P(no tap); the gloss is opened on a tap or a check, so the expected gloss openings
of a text are the sum of 1 - P(no tap) over its words. Reading forecasts are for one book: a
book with reading evidence uses
its own tap-rate offset (strength_models), any other book the offset of the book read most
recently.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

import numpy as np

from leveler.learner.class_model import Readout
from leveler.learner.current import NoObservations
from leveler.learner.event_replay import (
    EMISSIONS,
    QUIZ,
    READING,
    Occasion,
    evidence_books,
    occasions,
    word_emission_counts,
)
from leveler.learner.features import LexicalDesign, WordFeatures, WordFeatureSource
from leveler.learner.observations import read_observations
from leveler.learner.ordered_readout import NO_TAP_INDEX, TAP_INDEX
from leveler.learner.reading_events import ReadingEvent
from leveler.learner.reading_evidence import PageResolver, reading_evidence
from leveler.learner.repeat_curve import PlacedUnit, ReadingTerms, RepeatCurve, repeat_counts
from leveler.learner.strength_models import CONTINUOUS_POINTS, StrengthModel
from leveler.text.lexicon.table import Lexicon, Resolved
from leveler.text.scorer import scored_lemmas, unit_reading_probability

# Part of every cached fit's key: bump it when the fitting code or the meaning of a fitted
# parameter changes, so older cached fits are refitted, never read as current ones.
# 6: the reading outcome is three-way and ordered (a check is no longer read as a no-tap).
# 7: four-button quiz answers have emission groups of their own.
MODEL_VERSION = 7
BATCH_WORDS = 2048
_FIT_LOCK = Lock()


class StrengthLearner:
    """Forecast a lexical prior or a word posterior for both channels."""

    def __init__(
        self,
        lexical: LexicalDesign,
        fit: StrengthModel,
        counts: dict[str, np.ndarray],
        books: tuple[str, ...],
        reading_count: int,
        quiz_count: int,
        fingerprint: str,
        curve: RepeatCurve | None = None,
    ) -> None:
        self.lexical = lexical
        self.source = lexical.source
        self.fit = fit
        self.counts = counts  # word -> (slots, emissions), see word_emission_counts
        self.books = books
        self.reading_count = reading_count
        self.quiz_count = quiz_count
        self.fingerprint = fingerprint
        self.curve = curve or RepeatCurve()
        self.word_reading = lru_cache(maxsize=16384)(self._word_reading)

    def with_curve(self, curve: RepeatCurve, fingerprint: str | None = None) -> StrengthLearner:
        """The same static fit with `curve` as its repeat curve."""
        return StrengthLearner(
            self.lexical,
            self.fit,
            self.counts,
            self.books,
            self.reading_count,
            self.quiz_count,
            self.fingerprint if fingerprint is None else fingerprint,
            curve,
        )

    def _input(
        self,
        words: Sequence[str],
        features: Sequence[WordFeatures | None] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        empty = np.zeros((len(self.books) + 1, len(EMISSIONS)))
        return self.lexical.transform(words, features), np.array(
            [self.counts.get(word, empty) for word in words]
        )

    def book_slot(self, book: str | None) -> int:
        """The evidence slot whose offset forecasts reading in `book`: its own if it has reading
        evidence, else the most recently read book's (0, no offset, before any reading)."""
        if book in self.books:
            return self.books.index(book) + 1
        return len(self.books)

    def reading_outcomes(
        self,
        words: Sequence[str],
        repeats: Sequence[int] | None = None,
        book: str | None = None,
    ) -> np.ndarray:
        """(words, 3): averaged-context P(tap), P(check), P(no tap) in `book` (see book_slot).
        `repeats` is each occurrence's repeat count k (repeat_curve.py; default 0: the static
        readout)."""
        if not len(words):
            return np.empty((0, 3))
        counts = np.zeros(len(words)) if repeats is None else np.asarray(repeats, dtype=float)
        batches = []
        for start in range(0, len(words), BATCH_WORDS):
            batch = words[start : start + BATCH_WORDS]
            lexical, evidence = self._input(batch)
            batches.append(
                self.fit.reading_outcomes(
                    lexical,
                    evidence,
                    np.full(len(batch), self.book_slot(book)),
                    counts[start : start + BATCH_WORDS],
                    self.curve,
                )
            )
        return np.concatenate(batches)

    def reading(
        self,
        words: Sequence[str],
        repeats: Sequence[int] | None = None,
        book: str | None = None,
    ) -> np.ndarray:
        """Averaged-context no-tap probabilities (the gloss stays closed: neither a lookup nor
        a check), the no-tap column of `reading_outcomes`."""
        return self.reading_outcomes(words, repeats, book)[:, NO_TAP_INDEX]

    def reading_terms(self, words: Sequence[str], book: str | None) -> ReadingTerms:
        """The static reading readout of each word in `book`, for fitting the repeat curve."""
        parts = []
        for start in range(0, len(words), BATCH_WORDS):
            batch = words[start : start + BATCH_WORDS]
            lexical, evidence = self._input(batch)
            slot = np.full(len(batch), self.book_slot(book))
            parts.append(self.fit.reading_terms(lexical, evidence, slot))
        return ReadingTerms.stacked(parts)

    def unit_outcomes(
        self, units: Sequence[Resolved | str], repeats: Sequence[int], book: str | None
    ) -> np.ndarray:
        """(units, 3): P(tap), P(check), P(no tap) of each content unit at its repeat count, as
        the level scorer reads it (`unit_reading_probability`; a bare lemma is read as itself).
        The scorer's rule is applied to both cumulative probabilities: a compound is read
        without a tap when every part is, and without a lookup when no part is looked up. One
        batched model call for every (lemma, repeat count) needed."""
        needed = sorted(
            {
                (lemma, count)
                for unit, count in zip(units, repeats, strict=True)
                for lemma in _scored_lemmas(unit)
            }
        )
        values = self.reading_outcomes([lemma for lemma, _ in needed], [k for _, k in needed], book)
        no_tap = dict(zip(needed, values[:, NO_TAP_INDEX].tolist(), strict=True))
        not_looked_up = dict(zip(needed, (1 - values[:, TAP_INDEX]).tolist(), strict=True))
        outcomes = np.empty((len(units), 3))
        for row, (unit, count) in enumerate(zip(units, repeats, strict=True)):
            closed, clear = (
                probabilities[unit, count]
                if isinstance(unit, str)
                else unit_reading_probability(
                    unit,
                    lambda lemma, repeats, known=probabilities: known.get((lemma, repeats)),
                    count,
                )
                for probabilities in (no_tap, not_looked_up)
            )
            outcomes[row] = (1 - clear, clear - closed, closed)
        return outcomes

    def unit_no_tap(
        self, units: Sequence[Resolved | str], repeats: Sequence[int], book: str | None
    ) -> list[float]:
        """The no-tap probability of each content unit at its repeat count: the no-tap column
        of `unit_outcomes`. One minus it is the chance its gloss is opened (lookup or check)."""
        return self.unit_outcomes(units, repeats, book)[:, NO_TAP_INDEX].tolist()

    def forecast_reading(
        self, before: Sequence[PlacedUnit], units: Sequence[PlacedUnit], book: str | None
    ) -> list[float]:
        """The no-tap probability (gloss not opened: no lookup, no check) of each content unit
        of a text in `book`, given in reading
        order and placed from the text's start: `before` are the content units of the text
        before it within one section's length (`repeat_curve.units_before`, placed before 0).
        Each unit's repeat count is `repeat_counts` of those and of the text's earlier units.
        The one scorer of the reader, the rewrite plan, its check and each attempt."""
        every = [*before, *units]
        counts = repeat_counts(
            [placed.unit.lemma for placed in every],
            [placed.eojeol for placed in every],
            len(before),
        )
        return self.unit_no_tap([placed.unit for placed in units], counts, book)

    def _word_reading(self, word: str, repeats: int = 0, book: str | None = None) -> float:
        """P(no tap) of one word (cached as `word_reading`)."""
        return float(self.reading([word], [repeats], book)[0])

    def readout(
        self,
        words: Sequence[str],
        features: Sequence[WordFeatures | None],
    ) -> Readout:
        """Return bare-quiz predictions and uncertainty for the quiz draw."""
        if not len(words):
            return Readout(np.empty(0), np.empty(0), np.empty(0))
        batches = []
        for start in range(0, len(words), BATCH_WORDS):
            section = slice(start, start + BATCH_WORDS)
            batches.append(self.fit.quiz_readout(*self._input(words[section], features[section])))
        return Readout(
            np.concatenate([batch.recall for batch in batches]),
            np.concatenate([batch.recall_variance for batch in batches]),
            np.concatenate([batch.first_tap_know for batch in batches]),
        )

    def recall(self, words: Sequence[str], features: Sequence[WordFeatures]) -> np.ndarray:
        """Bare-quiz pass probability."""
        return self.readout(words, features).recall


def _scored_lemmas(unit: Resolved | str) -> list[str]:
    return [unit] if isinstance(unit, str) else scored_lemmas(unit)


@dataclass(frozen=True)
class _Design:
    """The evidence a fit is made on: per-word slot counts and the lexical design, words sorted."""

    events: Sequence[Occasion]
    books: tuple[str, ...]
    counts: dict[str, np.ndarray]
    lexical: LexicalDesign
    features: np.ndarray
    matrix: np.ndarray  # (words, slots, emissions)

    def learner(self, fit: StrengthModel, fingerprint: str) -> StrengthLearner:
        events = self.events
        reading_count = sum(e.channel == READING and e.result is not None for e in events)
        quiz_count = sum(event.channel == QUIZ for event in events)
        return StrengthLearner(
            self.lexical, fit, self.counts, self.books, reading_count, quiz_count, fingerprint
        )

    def warm_start(self, earlier: StrengthLearner | None) -> np.ndarray | None:
        """`earlier`'s parameters as the starting point of this design's fit."""
        if earlier is None:
            return None
        return earlier.fit.parameters(self.books, earlier.books, self.features.shape[1])


def _design(source: WordFeatureSource, events: Sequence[Occasion]) -> _Design:
    books = evidence_books(events)
    counts = {
        word: values for word, values in word_emission_counts(events, books).items() if values.any()
    }
    if not counts:
        raise NoObservations("need at least one completed reading or real-word quiz observation")
    words = sorted(counts)
    lexical = LexicalDesign(source, words)
    matrix = np.array([counts[word] for word in words])
    return _Design(events, books, counts, lexical, lexical.transform(words), matrix)


def fit_strength_learner(
    source: WordFeatureSource,
    events: Sequence[Occasion],
    warm_start: StrengthLearner | None = None,
) -> StrengthLearner:
    """Fit the static model on `events`, uncached (for replaying earlier states), from
    `warm_start`'s parameters if given (a fit on fewer events: same optimum, fewer steps)."""
    design = _design(source, events)
    fit = StrengthModel.fit(
        design.features, design.matrix, CONTINUOUS_POINTS, initial=design.warm_start(warm_start)
    )
    return design.learner(fit, "")


class CachedStaticFits:
    """Static fits kept on disk across runs, by a digest of everything a fit depends on: the
    model version, the word facts, the lexicon and the design (words, books, counts)."""

    def __init__(self, source: WordFeatureSource, identity: bytes, path: Path):
        self.source = source
        self.identity = identity
        self.path = path
        self.fits: dict[str, StrengthModel] = (
            pickle.loads(path.read_bytes()) if path.is_file() else {}
        )
        self.used: set[str] = set()

    def key(self, design: _Design) -> str:
        digest = hashlib.sha256(self.identity)
        words_and_books = [sorted(design.counts), design.books]
        digest.update(json.dumps(words_and_books, ensure_ascii=False).encode())
        digest.update(design.features.tobytes())
        digest.update(design.matrix.tobytes())
        return digest.hexdigest()

    def fit(
        self, events: Sequence[Occasion], warm_start: StrengthLearner | None = None
    ) -> StrengthLearner:
        design = _design(self.source, events)
        key = self.key(design)
        if key not in self.fits:
            self.fits[key] = StrengthModel.fit(
                design.features,
                design.matrix,
                CONTINUOUS_POINTS,
                initial=design.warm_start(warm_start),
            )
        self.used.add(key)
        return design.learner(self.fits[key], key)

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
) -> StrengthLearner:
    """Fit or reuse the static model on all quiz and reading evidence and the repeat curve on
    every (present, occurrence) pair of the reading log `events` (`rolling_origin.py`), whose
    pages `resolve_page` analyses (None only without events)."""
    from leveler.learner.rolling_origin import repeat_curve_pairs

    quizzes = read_observations(quiz_log) if quiz_log.exists() else []
    facts = facts_path.read_bytes() if facts_path.is_file() else b"{}"
    source = WordFeatureSource(lexicon, json.loads(facts))
    all_occasions = occasions(reading_evidence(events, resolve_page), quizzes)
    with _FIT_LOCK:
        fits = CachedStaticFits(
            source, fit_identity(facts, lexicon, source), cache_dir / "static_fits.pickle"
        )
        known = len(fits.fits)
        pairs = repeat_curve_pairs(events, resolve_page, all_occasions, fits.fit)
        learner = fits.fit(all_occasions, pairs.last_fit)
        if len(fits.fits) > known:
            fitted = len(fits.fits) - known
            print(f"fitted the static learner model {fitted} times", file=sys.stderr)
        fits.save()
    curve = pairs.fit_curve()
    fingerprint = hashlib.sha256(
        f"{learner.fingerprint}/{curve.shift!r}/{curve.decay!r}".encode()
    ).hexdigest()
    return learner.with_curve(curve, fingerprint)
