"""Word -> feature vector for the dictionary-feature model.

Two kinds of word are given features. A spelling (the bare quiz shows a spelling; the
three-class model and the vocabulary size are per spelling): `WordFeatureSource.features`. A
distinct word, named by its identity (`text/lexicon/words.py`; the strength model, which reading
evidence and cards feed): `features_of_word`. A distinct word's frequency rank is its spelling's
(the frequency lists count spellings, so the distinct words of one spelling share the rank). Its
dictionary facts are its own where the tables say them per word (word class and learner level,
both of its most basic entry); origin and topic are known per spelling only, of the spelling's
first word, so another word of the spelling has them "unknown".

Features: ln(frequency rank), plus (optionally) one-hot dictionary facts from KRDict: origin kind,
part of speech, learner level and broad topic (first part of the semantic category). A word with
no dictionary entry gets the explicit category "no entry" in all four facts (a derived word
with a noun stem entry borrows the stem's facts instead).

The one-hot columns are the categories seen in the rows the encoder was fitted on; a category
first seen later (in held-out rows) gets all zeros for that fact, i.e. it is treated as unseen.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from leveler.learner.own_words import book_of, is_own
from leveler.text.lexicon.table import Lexicon

NO_ENTRY = "no entry"
UNKNOWN = "unknown"  # the entry exists but lacks this fact
KRDICT_NOUN = "명사"
# One part-of-speech category for all derived words: 하다 words are verbs or adjectives, 되다
# are passives and 시키다 causatives, and there are too few of each to learn separate weights.
DERIVED_FROM_NOUN = "derived from noun"
DERIVED_SUFFIXES = ("하다", "되다", "시키다")
FACT_NAMES = ("origin", "POS", "level", "topic")


@dataclass(frozen=True)
class WordFeatures:
    """What the model sees of one word: its frequency rank and its four dictionary facts."""

    frequency_rank: int
    facts: tuple[str, str, str, str]  # origin kind, part of speech, level, broad topic

    @property
    def log_rank(self) -> float:
        return math.log(self.frequency_rank)


def word_features(frequency_rank: int, word: str, facts: Mapping[str, dict]) -> WordFeatures:
    """Features of `word` from its frequency rank and the KRDict lemma facts.

    A word with no entry gets "no entry" in all four facts, except a derived verb or adjective
    (see `DERIVED_SUFFIXES`) whose noun stem has an entry: it borrows the stem's origin, level
    and topic, and gets the part of speech DERIVED_FROM_NOUN.
    """
    entry = facts.get(word)
    if entry is None:
        stem_entry = noun_stem_entry(word, facts)
        if stem_entry is None:
            return WordFeatures(frequency_rank, (NO_ENTRY,) * len(FACT_NAMES))
        entry = {**stem_entry, "pos": DERIVED_FROM_NOUN}
    broad_topic = (entry.get("sem") or UNKNOWN).split(" > ")[0]
    return WordFeatures(
        frequency_rank,
        (
            entry.get("origin_kind") or UNKNOWN,
            entry.get("pos") or UNKNOWN,
            entry.get("level") or UNKNOWN,
            broad_topic,
        ),
    )


def noun_stem_entry(word: str, facts: Mapping[str, dict]) -> dict | None:
    """The KRDict entry of the noun in front of a 하다/되다/시키다 ending, if there is one."""
    for suffix in DERIVED_SUFFIXES:
        if word.endswith(suffix) and len(word) > len(suffix):
            entry = facts.get(word[: -len(suffix)])
            if entry is not None and entry.get("pos") == KRDICT_NOUN:
                return entry
    return None


class FeatureEncoder:
    """WordFeatures -> matrix. `fit` learns the one-hot columns from training rows only."""

    def __init__(self, with_facts: bool) -> None:
        self.with_facts = with_facts
        self.columns: list[tuple[int, str]] = []  # (fact index, category)

    def fit(self, rows: Sequence[WordFeatures]) -> FeatureEncoder:
        self.columns = []
        if self.with_facts:
            for fact_index in range(len(FACT_NAMES)):
                self.columns += sorted({(fact_index, row.facts[fact_index]) for row in rows})
        return self

    @property
    def names(self) -> list[str]:
        return ["ln rank"] + [f"{FACT_NAMES[k]}={category}" for k, category in self.columns]

    def transform(self, rows: Sequence[WordFeatures]) -> np.ndarray:
        matrix = np.zeros((len(rows), 1 + len(self.columns)))
        matrix[:, 0] = [row.log_rank for row in rows]
        category_arrays = [
            np.array([row.facts[k] for row in rows], dtype=object) for k in range(len(FACT_NAMES))
        ]
        for j, (fact_index, category) in enumerate(self.columns, start=1):
            matrix[:, j] = category_arrays[fact_index] == category
        return matrix


class WordFeatureSource:
    """Looks distinct words up in the frequency lexicon, the dictionary and its facts to give
    their features."""

    def __init__(
        self,
        lexicon: Lexicon,
        facts: Mapping[str, dict],
        read_before: Callable[[str], bool] | None = None,
    ) -> None:
        """`read_before`: whether the reader had read a book before (`BooksReadBefore`, which raises
        for a book without an answer); None for a model that is never asked about a book's own
        words (the quiz answers alone)."""
        self.lexicon = lexicon
        self.facts = facts
        self._read_before = read_before

    def own_word_category(self, word: str) -> int:
        """The category of a book's own word, as an index of `OWN_WORD_CATEGORIES`."""
        if self._read_before is None:
            raise ValueError(f"{word}: this model was given no answers about books read before")
        return 0 if self._read_before(book_of(word)) else 1

    def frequency_rank(self, word: str) -> int | None:
        """Smallest rank over the lexicon entries of this spelling (the rank the test bank
        used)."""
        ranks = [e.rank for e in self.lexicon.by_lemma.get(word, ()) if e.rank is not None]
        return min(ranks) if ranks else None

    def features(self, word: str) -> WordFeatures | None:
        """The spelling's features, or None if the lexicon gives it no frequency rank."""
        rank = self.frequency_rank(word)
        return None if rank is None else word_features(rank, word, self.facts)

    def rank_of_word(self, word: str) -> int | None:
        """The rank of the distinct word's spelling: shared by every word of the spelling."""
        return self.frequency_rank(self.lexicon.words.headword(word))

    def features_of_word(self, word: str) -> WordFeatures | None:
        """The distinct word's features, or None if the lexicon gives its spelling no rank."""
        rank = self.rank_of_word(word)
        return None if rank is None else self.features_of_word_at_rank(word, rank)

    def features_of_word_at_rank(self, word: str, rank: int) -> WordFeatures:
        """The features of the distinct word `word` if its frequency rank were `rank`."""
        index = self.lexicon.words
        headword = index.headword(word)
        found = index.word(word)
        of_spelling = word_features(rank, headword, self.facts)
        first_of_spelling = found is not None and found is index.words(headword)[0]
        if found is None or (first_of_spelling and headword not in self.facts):
            return of_spelling
        origin = topic = UNKNOWN
        if first_of_spelling:
            origin, _, _, topic = of_spelling.facts
        entry = found.most_basic_entry
        return WordFeatures(rank, (origin, entry.word_class, entry.level, topic))


CONTINUOUS_COLUMNS = (0,)  # ln(rank); every other column is a 0/1 one-hot indicator


class ContinuousScaler:
    """Standardises the continuous column (ln rank) and leaves one-hot columns as 0/1.

    Standardising a one-hot column would scale a rare category up by 1 / sqrt(q (1 - q)) and so
    shrink it far less under an L2 penalty than a common one; on 0/1 the penalty means the same
    for every category. One helper serves every model so they cannot diverge.
    """

    def fit(self, matrix: np.ndarray) -> ContinuousScaler:
        self.mean_ = np.zeros(matrix.shape[1])
        self.scale_ = np.ones(matrix.shape[1])
        for column in CONTINUOUS_COLUMNS:
            self.mean_[column] = matrix[:, column].mean()
            self.scale_[column] = matrix[:, column].std() or 1.0
        return self

    def transform(self, matrix: np.ndarray) -> np.ndarray:
        return (matrix - self.mean_) / self.scale_


# The own words (own_words.py) of books the reader had read before, and of the other books.
OWN_WORD_CATEGORIES = ("own word, book read before", "own word, book not read before")


class LexicalDesign:
    """Use the existing dictionary encoder, a missing-rank indicator and an indicator of each
    category of a book's own words. Its words are distinct words (identities).

    An own word has its category alone: 0 in every dictionary column, the missing-rank indicator
    included, and no part in the scaling of the rank."""

    def __init__(self, source: WordFeatureSource, words: Sequence[str]) -> None:
        self.source = source
        words = [word for word in words if not is_own(word)]
        known = [row for word in words if (row := source.features_of_word(word)) is not None]
        self.default_rank = int(np.median([row.frequency_rank for row in known])) if known else 1
        features, _ = self._features(words)
        self.encoder = FeatureEncoder(with_facts=True).fit(features)
        self.scaler = ContinuousScaler().fit(self.encoder.transform(features))

    def _features(
        self,
        words: Sequence[str],
        supplied: Sequence[WordFeatures | None] | None = None,
    ) -> tuple[list[WordFeatures], list[bool]]:
        if supplied is None:
            supplied = [self.source.features_of_word(word) for word in words]
        features, missing = [], []
        for word, row in zip(words, supplied, strict=True):
            missing.append(row is None)
            features.append(row or self.source.features_of_word_at_rank(word, self.default_rank))
        return features, missing

    def transform(
        self,
        words: Sequence[str],
        supplied: Sequence[WordFeatures | None] | None = None,
    ) -> np.ndarray:
        """Encode known features and indicate which words have no frequency rank, and the category
        of each own word. `supplied`: the features of each word, where the caller has them."""
        own = np.array([is_own(word) for word in words], dtype=bool)
        ordinary = [word for word in words if not is_own(word)]
        if supplied is not None:
            supplied = [row for row, skip in zip(supplied, own, strict=True) if not skip]
        features, missing = self._features(ordinary, supplied)
        encoded = np.column_stack(
            (self.scaler.transform(self.encoder.transform(features)), missing)
        )
        matrix = np.zeros((len(words), encoded.shape[1] + len(OWN_WORD_CATEGORIES)))
        matrix[~own, : encoded.shape[1]] = encoded
        for row in np.flatnonzero(own):
            matrix[row, encoded.shape[1] + self.source.own_word_category(words[row])] = 1
        return matrix
