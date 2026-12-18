"""Observations as measurement occasions: the input of the three-class model.

One occasion is one vocabulary answer line: a real or made-up word was shown, the first tap is
the effective answer, and the same occasion may carry a self-grade. An answer was given on
three buttons or on four (observations.py); an occasion keeps its scale, and its taps are
indices on that scale only, never translated to the other.
The readings of an occasion share its momentary state; occasions of one word are separate draws.
Word features come from the one shared encoder (features.py); this module only arranges answers.

The static model assumes a word's class never changes and that occasions are independent given the
class. Once the meaning has been shown, later answers to the word are no longer draws from the same
class, so `fittable_observations` drops them (SPEC §3); the log keeps them.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from leveler.learner.features import WordFeatures, WordFeatureSource
from leveler.learner.observations import (
    FOUR_BUTTON_ANSWERS,
    FOUR_BUTTON_SCALE,
    KIND_VOCABULARY_ANSWER,
    PURPOSE_VALIDATION,
    SECOND_TAPS,
    SELF_GRADES,
    THREE_BUTTON_SCALE,
    Observation,
    meaning_was_shown,
    unaided_self_grade,
)

# The scale of an occasion, as an index.
ANSWER_SCALES = (THREE_BUTTON_SCALE, FOUR_BUTTON_SCALE)
THREE_BUTTONS, FOUR_BUTTONS = range(len(ANSWER_SCALES))
# Three buttons: first taps ordered from least to most claimed knowledge.
FIRST_TAPS = ("new", "familiar", "know")
NEW_TAP, FAMILIAR_TAP, KNOW_TAP = range(3)
# The same three answers from most to least claimed knowledge, for charts and summaries.
ANSWER_CLASSES = FIRST_TAPS[::-1]
# Each pair is a different reveal question, negative outcome then positive.
MISS_GRADE, MATCH_GRADE, UNRECOGNIZED_GRADE, RECOGNIZED_GRADE = range(len(SELF_GRADES))
# Four buttons: first taps in the same order (unknown, familiar, guess, known), and the second
# tap, negative then positive.
FOUR_BUTTON_TAPS = FOUR_BUTTON_ANSWERS
KNOWN_TAP = FOUR_BUTTON_TAPS.index("known")
SECOND_TAP_UNKNOWN, SECOND_TAP_KNOWN = range(len(SECOND_TAPS))
# Per scale: the first taps and the self-grades, in the order their indices count.
FIRST_TAPS_OF_SCALE = (FIRST_TAPS, FOUR_BUTTON_TAPS)
SELF_GRADES_OF_SCALE = (SELF_GRADES, SECOND_TAPS)
NO_GRADE = -1
NOT_A_WORD = -1  # word index of made-up words


@dataclass(frozen=True)
class OccasionData:
    """Arrays with one entry per occasion.

    word_index      index into `word_features` for real words, NOT_A_WORD for made-up words
    unit_index      what stays together in a cross-validation fold: the real word, or one made-up
                    word (so made-up words are split across folds like real ones)
    scale           THREE_BUTTONS or FOUR_BUTTONS: the buttons the occasion was answered on
    first_tap       index into the first taps of the occasion's scale (FIRST_TAPS or
                    FOUR_BUTTON_TAPS)
    self_grade      three buttons: index into SELF_GRADES; four buttons: index into
                    SECOND_TAPS; NO_GRADE without an unaided self-test response
    is_later_answer the occasion is not the word's first (made-up words: each is its own unit)
    is_validation   the answer has purpose "validation" (fitted like the rest; reported apart)
    observations    the source observation of each occasion
    excluded_count  answers left out of the fit by `fittable_observations`
    """

    lemmas: tuple[str, ...]
    word_features: tuple[WordFeatures, ...]
    word_index: np.ndarray
    unit_index: np.ndarray
    scale: np.ndarray
    first_tap: np.ndarray
    self_grade: np.ndarray
    is_later_answer: np.ndarray
    is_validation: np.ndarray
    observations: tuple[Observation, ...]
    excluded_count: int = 0

    @property
    def occasion_count(self) -> int:
        return len(self.first_tap)

    @property
    def three_button(self) -> np.ndarray:
        """Mask of the occasions answered on three buttons."""
        return self.scale == THREE_BUTTONS

    @property
    def four_button(self) -> np.ndarray:
        """Mask of the occasions answered on four buttons."""
        return self.scale == FOUR_BUTTONS

    @property
    def real_rows(self) -> np.ndarray:
        return np.flatnonzero(self.word_index != NOT_A_WORD)

    @property
    def made_up_rows(self) -> np.ndarray:
        return np.flatnonzero(self.word_index == NOT_A_WORD)

    @property
    def unit_count(self) -> int:
        return int(self.unit_index.max()) + 1 if self.occasion_count else 0

    def rows_of_units(self, units: np.ndarray) -> np.ndarray:
        return np.flatnonzero(np.isin(self.unit_index, units))

    def take_rows(self, rows: np.ndarray) -> OccasionData:
        """The given occasions; words (and units) still used are renumbered."""
        word_index = self.word_index[rows]
        used = np.unique(word_index[word_index != NOT_A_WORD])
        renumber = np.full(len(self.lemmas), NOT_A_WORD)
        renumber[used] = np.arange(len(used))
        return OccasionData(
            lemmas=tuple(self.lemmas[i] for i in used),
            word_features=tuple(self.word_features[i] for i in used),
            word_index=np.where(word_index == NOT_A_WORD, NOT_A_WORD, renumber[word_index]),
            unit_index=np.unique(self.unit_index[rows], return_inverse=True)[1],
            scale=self.scale[rows],
            first_tap=self.first_tap[rows],
            self_grade=self.self_grade[rows],
            is_later_answer=self.is_later_answer[rows],
            is_validation=self.is_validation[rows],
            observations=tuple(self.observations[i] for i in rows),
            excluded_count=self.excluded_count,
        )

    def first_answers_only(self) -> OccasionData:
        return self.take_rows(np.flatnonzero(~self.is_later_answer))

    def resample_words(self, generator: np.random.Generator) -> OccasionData:
        """A bootstrap sample of words: real words drawn with replacement with all their
        occasions (a word drawn twice counts as two words), made-up occasions drawn on their own."""
        words = generator.choice(len(self.lemmas), len(self.lemmas), replace=True)
        made_up = generator.choice(self.made_up_rows, len(self.made_up_rows), replace=True)
        rows_of_word = [np.flatnonzero(self.word_index == w) for w in range(len(self.lemmas))]
        rows = [rows_of_word[w] for w in words]
        word_index = np.concatenate(
            [np.full(len(r), i) for i, r in enumerate(rows)] + [np.full(len(made_up), NOT_A_WORD)]
        )
        all_rows = np.concatenate([*rows, made_up])
        sample = self.take_rows(all_rows)
        features = tuple(self.word_features[w] for w in words)
        return OccasionData(
            tuple(self.lemmas[w] for w in words),
            features,
            word_index.astype(int),
            sample.unit_index,
            sample.scale,
            sample.first_tap,
            sample.self_grade,
            sample.is_later_answer,
            sample.is_validation,
            sample.observations,
            self.excluded_count,
        )


def fittable_observations(
    observations: Sequence[Observation],
) -> tuple[list[Observation], int]:
    """The answers the static model can use, and how many were left out.

    Per real word, in time order (ties: log order): its answers up to and including the first one
    that showed the meaning. That answer's first tap came before the reveal and its self-grade right
    after, so it stays whole; every later answer to the word is excluded, as
    the learner may have learned the word from the reveal. Made-up words and answers that never
    showed a meaning are all kept. Goes away with a time model (knowledge tracing).
    """
    by_word: dict[str, list[Observation]] = defaultdict(list)
    for observation in observations:
        if observation.kind == KIND_VOCABULARY_ANSWER and observation.is_real_word:
            by_word[observation.word].append(observation)
    excluded: set[str] = set()
    for answers in by_word.values():
        revealed = False
        for answer in sorted(answers, key=lambda o: datetime.fromisoformat(o.time)):
            if revealed:
                excluded.add(answer.id)
            revealed = revealed or meaning_was_shown(answer)
    kept = [o for o in observations if o.id not in excluded]
    return kept, len(observations) - len(kept)


def build_occasion_data(
    observations: Sequence[Observation], source: WordFeatureSource
) -> OccasionData:
    """The fittable vocabulary answers (real and made-up words) as occasions, with effective
    answers; `excluded_count` says how many `fittable_observations` left out."""
    observations, excluded_count = fittable_observations(observations)
    seen_words: set[tuple[bool, str]] = set()
    lemma_index: dict[str, int] = {}
    unit_of: dict[tuple[bool, str], int] = {}
    features: list[WordFeatures] = []
    kept: list[Observation] = []
    columns: dict[str, list] = {
        k: [] for k in ("word", "unit", "scale", "tap", "grade", "later", "validation")
    }
    for observation in observations:
        if observation.kind != KIND_VOCABULARY_ANSWER:
            continue
        key = (observation.is_real_word, observation.word)
        unit = unit_of.setdefault(key, len(unit_of))
        if observation.is_real_word:
            if observation.word not in lemma_index:
                word_feature = source.features(observation.word)
                if word_feature is None:
                    raise ValueError(f"{observation.word!r} has no frequency rank in the lexicon")
                lemma_index[observation.word] = len(features)
                features.append(word_feature)
            columns["word"].append(lemma_index[observation.word])
        else:
            columns["word"].append(NOT_A_WORD)
        grade = unaided_self_grade(observation)
        scale = ANSWER_SCALES.index(observation.answer_scale)
        columns["unit"].append(unit)
        columns["scale"].append(scale)
        columns["tap"].append(FIRST_TAPS_OF_SCALE[scale].index(observation.answer))
        columns["grade"].append(
            NO_GRADE if grade is None else SELF_GRADES_OF_SCALE[scale].index(grade)
        )
        columns["later"].append(key in seen_words)
        seen_words.add(key)
        columns["validation"].append(observation.purpose == PURPOSE_VALIDATION)
        kept.append(observation)
    return OccasionData(
        lemmas=tuple(lemma_index),
        word_features=tuple(features),
        word_index=np.array(columns["word"], dtype=int),
        unit_index=np.array(columns["unit"], dtype=int),
        scale=np.array(columns["scale"], dtype=int),
        first_tap=np.array(columns["tap"], dtype=int),
        self_grade=np.array(columns["grade"], dtype=int),
        is_later_answer=np.array(columns["later"], dtype=bool),
        is_validation=np.array(columns["validation"], dtype=bool),
        observations=tuple(kept),
        excluded_count=excluded_count,
    )
