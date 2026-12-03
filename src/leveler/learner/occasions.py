"""Observations as measurement occasions: the input of the three-class model.

One occasion is one vocabulary answer line: a real or made-up word was shown, the first tap is
the effective answer, and the same occasion may carry a self-grade or a multiple-choice check.
The readings of an occasion share its momentary state; occasions of one word are separate draws.
Word features come from the one shared encoder (features.py); this module only arranges answers.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from leveler.learner.features import WordFeatures, WordFeatureSource
from leveler.learner.observations import KIND_VOCABULARY_ANSWER, PURPOSE_VALIDATION, Observation
from leveler.learner.quiz_repeats import REPEAT_DESIGN

# First taps ordered from least to most claimed knowledge; "looks_made_up" counts as don't know.
FIRST_TAPS = ("dont_know", "unsure", "know")
FIRST_TAP_OF = {"dont_know": 0, "looks_made_up": 0, "unsure": 1, "know": 2}
DONT_KNOW_TAP, UNSURE_TAP, KNOW_TAP = range(3)
# The same three answers from most to least claimed knowledge, for charts and summaries.
ANSWER_CLASSES = FIRST_TAPS[::-1]
ANSWER_CLASS_OF = {answer: FIRST_TAPS[tap] for answer, tap in FIRST_TAP_OF.items()}
# Self-grades ordered the same way: no idea < half < knew.
GRADE_LEVELS = ("no_idea", "half", "knew")
NO_IDEA_GRADE, HALF_GRADE, KNEW_GRADE = range(3)
NO_GRADE = -1
NO_CHECK = -1
NOT_A_WORD = -1  # word index of made-up words


@dataclass(frozen=True)
class OccasionData:
    """Arrays with one entry per occasion.

    word_index      index into `word_features` for real words, NOT_A_WORD for made-up words
    unit_index      what stays together in a cross-validation fold: the real word, or one made-up
                    word (so made-up words are split across folds like real ones)
    first_tap       index into FIRST_TAPS
    self_grade      index into GRADE_LEVELS, NO_GRADE if none was asked
    check_version   multiple-choice check version, NO_CHECK if none was asked
    check_right     True if the right option was chosen ("I don't know" counts as not right)
    is_repeat       the occasion came from the repeat design
    is_validation   the answer has purpose "validation" (fitted like the rest; reported apart)
    observations    the source observation of each occasion
    """

    lemmas: tuple[str, ...]
    word_features: tuple[WordFeatures, ...]
    check_option_counts: dict[int, int]
    word_index: np.ndarray
    unit_index: np.ndarray
    first_tap: np.ndarray
    self_grade: np.ndarray
    check_version: np.ndarray
    check_right: np.ndarray
    is_repeat: np.ndarray
    is_validation: np.ndarray
    observations: tuple[Observation, ...]

    @property
    def occasion_count(self) -> int:
        return len(self.first_tap)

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
            check_option_counts=self.check_option_counts,
            word_index=np.where(word_index == NOT_A_WORD, NOT_A_WORD, renumber[word_index]),
            unit_index=np.unique(self.unit_index[rows], return_inverse=True)[1],
            first_tap=self.first_tap[rows],
            self_grade=self.self_grade[rows],
            check_version=self.check_version[rows],
            check_right=self.check_right[rows],
            is_repeat=self.is_repeat[rows],
            is_validation=self.is_validation[rows],
            observations=tuple(self.observations[i] for i in rows),
        )

    def without_repeats(self) -> OccasionData:
        return self.take_rows(np.flatnonzero(~self.is_repeat))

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
            sample.check_option_counts,
            word_index.astype(int),
            sample.unit_index,
            sample.first_tap,
            sample.self_grade,
            sample.check_version,
            sample.check_right,
            sample.is_repeat,
            sample.is_validation,
            sample.observations,
        )


def check_slots(versions: tuple[int, ...], check_version: np.ndarray) -> np.ndarray:
    """Slot of each occasion's check version among the fitted `versions`; NO_CHECK stays -1.

    A version the model was not fitted to (e.g. the forced-choice version 4 when only 1 to 3 were
    asked) uses the largest fitted version below it.
    """
    slots = np.full(len(check_version), NO_CHECK)
    for row, version in enumerate(check_version):
        if version != NO_CHECK:
            below = [k for k, v in enumerate(versions) if v <= version]
            slots[row] = below[-1] if below else 0
    return slots


def build_occasion_data(
    observations: Sequence[Observation], source: WordFeatureSource
) -> OccasionData:
    """Vocabulary answers (real and made-up words) as occasions, with effective answers."""
    lemma_index: dict[str, int] = {}
    unit_of: dict[tuple[bool, str], int] = {}
    features: list[WordFeatures] = []
    kept: list[Observation] = []
    option_counts: dict[int, int] = {}
    columns: dict[str, list] = {
        k: [] for k in ("word", "unit", "tap", "grade", "version", "right", "repeat", "validation")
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
        check = observation.follow_up.multiple_choice
        grade = observation.follow_up.self_grade
        if check is not None:
            option_counts[check.version] = len(check.options)
        columns["unit"].append(unit)
        columns["tap"].append(FIRST_TAP_OF[observation.answer])
        columns["grade"].append(NO_GRADE if grade is None else GRADE_LEVELS.index(grade))
        columns["version"].append(NO_CHECK if check is None else check.version)
        columns["right"].append(False if check is None else check.correct)
        columns["repeat"].append(
            observation.selection is not None and observation.selection.design == REPEAT_DESIGN
        )
        columns["validation"].append(observation.purpose == PURPOSE_VALIDATION)
        kept.append(observation)
    return OccasionData(
        lemmas=tuple(lemma_index),
        word_features=tuple(features),
        check_option_counts=option_counts,
        word_index=np.array(columns["word"], dtype=int),
        unit_index=np.array(columns["unit"], dtype=int),
        first_tap=np.array(columns["tap"], dtype=int),
        self_grade=np.array(columns["grade"], dtype=int),
        check_version=np.array(columns["version"], dtype=int),
        check_right=np.array(columns["right"], dtype=bool),
        is_repeat=np.array(columns["repeat"], dtype=bool),
        is_validation=np.array(columns["validation"], dtype=bool),
        observations=tuple(kept),
    )
