"""The dictionary-feature model: does knowing a word's dictionary facts beat frequency alone?

Target for each real word answered: 1 if "know" (and not then failing its meaning check),
0 if "dont_know" or "looks_made_up"; "unsure" is left out or counted as known. Two models:
the frequency-only curve and frequency plus KRDict facts (see features.py).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegressionCV

from leveler.learner.crossval import (
    DEFAULT_STRENGTHS,
    CrossValidationResult,
    cross_validate,
    logistic_model,
)
from leveler.learner.features import (
    ContinuousScaler,
    FeatureEncoder,
    WordFeatures,
    WordFeatureSource,
)
from leveler.learner.observations import Observation

FREQUENCY_ONLY = "frequency only"
WITH_DICTIONARY = "frequency + dictionary"


@dataclass(frozen=True)
class Dataset:
    features: list[WordFeatures]
    labels: np.ndarray


def known_label(observation: Observation, unsure_as_known: bool | None) -> int | None:
    """1 known, 0 not known, None to leave the observation out."""
    answer = observation.answer
    if answer == "unsure":
        return None if unsure_as_known is None else int(unsure_as_known)
    if answer == "know":
        check = observation.follow_up.multiple_choice
        return 0 if check is not None and not check.correct else 1
    return 0


def build_dataset(
    observations: list[Observation],
    source: WordFeatureSource,
    unsure_as_known: bool | None,
) -> Dataset:
    """Real-word vocabulary answers with a frequency rank, as features and 0/1 labels."""
    features, labels = [], []
    for observation in observations:
        if not observation.is_real_word or observation.kind != "vocabulary_answer":
            continue
        label = known_label(observation, unsure_as_known)
        if label is None:
            continue
        word_feature = source.features(observation.word)
        if word_feature is None:
            raise ValueError(f"{observation.word!r} has no frequency rank in the lexicon")
        features.append(word_feature)
        labels.append(label)
    return Dataset(features, np.array(labels))


def load_facts(path: Path) -> dict[str, dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def compare_models(dataset: Dataset, repetitions: int, seed: int) -> CrossValidationResult:
    """Cross-validate the frequency-only model against the dictionary-feature model."""

    def matrices(with_facts: bool):
        def make(train: np.ndarray, test: np.ndarray):
            encoder = FeatureEncoder(with_facts).fit([dataset.features[i] for i in train])
            return (
                encoder.transform([dataset.features[i] for i in train]),
                encoder.transform([dataset.features[i] for i in test]),
            )

        return make

    models = {
        FREQUENCY_ONLY: logistic_model(dataset.labels, matrices(False)),
        WITH_DICTIONARY: logistic_model(dataset.labels, matrices(True)),
    }
    return cross_validate(dataset.labels, models, repetitions, seed=seed)


def largest_coefficients(dataset: Dataset) -> tuple[list[tuple[str, float]], float]:
    """The dictionary-feature model fitted on all rows (log-odds per unit), by size."""
    encoder = FeatureEncoder(True).fit(dataset.features)
    matrix = encoder.transform(dataset.features)
    scaler = ContinuousScaler().fit(matrix)
    regression = LogisticRegressionCV(
        Cs=DEFAULT_STRENGTHS, cv=5, scoring="neg_log_loss", max_iter=2000
    )
    regression.fit(scaler.transform(matrix), dataset.labels)
    natural = regression.coef_[0] / scaler.scale_
    ranked = sorted(zip(encoder.names, natural, strict=True), key=lambda t: -abs(t[1]))
    return ranked, float(regression.C_[0])


def format_report(
    observations: list[Observation],
    source: WordFeatureSource,
    repetitions: int = 20,
    seed: int = 0,
    top_coefficients: int = 14,
) -> str:
    """The cross-validation report: both ways of treating "unsure", then the largest effects."""
    lines = []
    for label, unsure_as_known in (
        ("Not sure left out", None),
        ("Not sure counted as known", True),
    ):
        dataset = build_dataset(observations, source, unsure_as_known)
        result = compare_models(dataset, repetitions, seed)
        a = result.mean_scores(FREQUENCY_ONLY)
        b = result.mean_scores(WITH_DICTIONARY)
        comparison = result.compare(FREQUENCY_ONLY, WITH_DICTIONARY)
        lines += [
            f"\n== {label}: {len(dataset.labels)} answers, {int(dataset.labels.sum())} known ==",
            f"  frequency only:          log loss {a['log_loss']:.4f}  Brier {a['brier']:.4f}"
            f"  AUC {a['auc']:.3f}",
            f"  frequency + dictionary:  log loss {b['log_loss']:.4f}  Brier {b['brier']:.4f}"
            f"  AUC {b['auc']:.3f}",
            f"  dictionary minus frequency-only log loss: {comparison.mean_difference:+.4f}"
            f"  (standard error about {comparison.standard_error:.4f}; dictionary better in"
            f" {comparison.share_of_folds_second_better:.0%} of folds)",
        ]
    dataset = build_dataset(observations, source, None)
    ranked, strength = largest_coefficients(dataset)
    lines.append(
        f"\nDictionary-feature model on all data (regularisation C = {strength:.3g}); "
        "largest effects, log-odds:"
    )
    lines += [f"  {name:38} {value:+.2f}" for name, value in ranked[:top_coefficients]]
    return "\n".join(lines)
