"""Cached shared continuous strength for reader, quiz selection and text scoring.

Reading forecasts are for one book: a book with reading evidence uses its own tap-rate offset
(strength_models), any other book the offset of the book read most recently.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import sys
from collections import Counter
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
    READING_GROUPS,
    Occasion,
    evidence_books,
    occasions,
    word_emission_counts,
)
from leveler.learner.features import LexicalDesign, WordFeatures, WordFeatureSource
from leveler.learner.observations import read_observations
from leveler.learner.reading_evidence import ReadingEvidence
from leveler.learner.strength_models import CONTINUOUS_POINTS, StrengthModel
from leveler.text.lexicon.table import Lexicon, Resolved
from leveler.text.scorer import unit_reading_probability

MODEL_VERSION = 4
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
    ) -> None:
        self.lexical = lexical
        self.source = lexical.source
        self.fit = fit
        self.counts = counts  # word -> (slots, emissions), see word_emission_counts
        self.books = books
        self.reading_count = reading_count
        self.quiz_count = quiz_count
        self.fingerprint = fingerprint
        self.word_reading = lru_cache(maxsize=16384)(self._word_reading)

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

    def reading(
        self,
        words: Sequence[str],
        appearances: Sequence[int] | None = None,
        book: str | None = None,
    ) -> np.ndarray:
        """Return averaged-context no-tap probabilities in `book` (see book_slot). `appearances`
        counts each occurrence's earlier appearances in the text being scored (default: none, a
        first appearance); their outcomes are unknown, so a repeat uses its own fitted readout."""
        if not len(words):
            return np.empty(0)
        groups = np.minimum(
            np.zeros(len(words), dtype=int) if appearances is None else np.asarray(appearances),
            len(READING_GROUPS) - 1,
        )
        batches = []
        for start in range(0, len(words), BATCH_WORDS):
            batch = words[start : start + BATCH_WORDS]
            lexical, counts = self._input(batch)
            channel = np.zeros(len(batch), dtype=int)
            slot = np.full(len(batch), self.book_slot(book))
            batches.append(
                self.fit.predict(
                    lexical, counts, channel, groups[start : start + BATCH_WORDS], slot
                )
            )
        return np.concatenate(batches)

    def window_reading(self, units: Sequence[Resolved], book: str | None = None) -> list[float]:
        """The no-tap probability of each content unit of one scoring window of `book`, given in
        reading order: each at its appearance (the earlier occurrences of its lemma in the window).
        One batched model call for every (lemma, appearance) needed."""
        earlier: Counter = Counter()
        appearances = []
        for resolved in units:
            appearances.append(earlier[resolved.lemma])
            earlier[resolved.lemma] += 1
        needed = sorted(
            {
                (entry.lemma, appearance)
                for resolved, appearance in zip(units, appearances, strict=True)
                for entry in resolved.scored_entries
            }
        )
        values = self.reading([lemma for lemma, _ in needed], [n for _, n in needed], book)
        probabilities = dict(zip(needed, values.tolist(), strict=True))
        return [
            unit_reading_probability(
                resolved, lambda lemma, appearance: probabilities.get((lemma, appearance)), n
            )
            for resolved, n in zip(units, appearances, strict=True)
        ]

    def _word_reading(self, word: str, appearance: int = 0, book: str | None = None) -> float:
        return float(self.reading([word], [appearance], book)[0])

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


def fit_strength_learner(source: WordFeatureSource, events: Sequence[Occasion]) -> StrengthLearner:
    """Fit the shared continuous model on `events`, uncached (for replaying earlier states)."""
    design = _design(source, events)
    return design.learner(StrengthModel.fit(design.features, design.matrix, CONTINUOUS_POINTS), "")


def current_strength(
    lexicon: Lexicon,
    quiz_log: Path,
    facts_path: Path,
    cache_dir: Path,
    reading: Sequence[ReadingEvidence],
) -> StrengthLearner:
    """Fit or reuse the shared model on all quiz and reading evidence (as fit_strength_learner)."""
    quizzes = read_observations(quiz_log) if quiz_log.exists() else []
    facts = facts_path.read_bytes() if facts_path.is_file() else b"{}"
    source = WordFeatureSource(lexicon, json.loads(facts))
    design = _design(source, occasions(reading, quizzes))
    digest = hashlib.sha256(f"shared-strength/{MODEL_VERSION}/{CONTINUOUS_POINTS}".encode())
    digest.update(facts)
    identity = (lexicon.meta or {}).get("fingerprint")
    if identity is None:
        identity = sorted((word, source.frequency_rank(word)) for word in lexicon.by_lemma)
    digest.update(json.dumps(identity, ensure_ascii=False).encode())
    digest.update(json.dumps([sorted(design.counts), design.books], ensure_ascii=False).encode())
    digest.update(design.features.tobytes())
    digest.update(design.matrix.tobytes())
    key = digest.hexdigest()
    cache = cache_dir / "shared_strength.pickle"
    with _FIT_LOCK:
        saved_key, fit = pickle.loads(cache.read_bytes()) if cache.is_file() else (None, None)
        if saved_key != key:
            print("fitting the shared continuous learner model ...", file=sys.stderr)
            fit = StrengthModel.fit(design.features, design.matrix, CONTINUOUS_POINTS)
            cache_dir.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=cache_dir, delete=False) as temporary:
                try:
                    pickle.dump((key, fit), temporary)
                    temporary.close()
                    Path(temporary.name).replace(cache)
                finally:
                    Path(temporary.name).unlink(missing_ok=True)
    return design.learner(fit, key)
