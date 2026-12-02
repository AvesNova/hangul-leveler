"""Repeated stratified k-fold cross-validation for comparing probability models.

A model is a function (training indices, test indices) -> predicted P(y = 1) for the test rows.
It must derive everything it learns (one-hot columns, scaling, regularisation strength) from the
training indices alone. All models see the same folds, so their scores can be compared pairwise
fold by fold. See `logistic_model` for the usual L2 logistic regression with the strength chosen
by an inner cross-validation (nested), so the held-out fold never influences any choice.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

from leveler.learner.features import ContinuousScaler

# scikit-learn announces API changes in 1.10 that do not alter results here
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

Model = Callable[[np.ndarray, np.ndarray], np.ndarray]
DEFAULT_STRENGTHS = np.logspace(-3, 2, 12)  # inverse L2 strength C: small = strong shrinkage
METRICS = ("log_loss", "brier", "auc")
PROBABILITY_FLOOR = 1e-6


@dataclass(frozen=True)
class PairedComparison:
    """`second` minus `first`, fold by fold (a negative log loss difference means second wins)."""

    mean_difference: float
    standard_error: float
    share_of_folds_second_better: float


@dataclass(frozen=True)
class CrossValidationResult:
    """scores[model name] has one row per held-out fold and one column per metric.

    Every metric is a loss (lower is better), except AUC.
    """

    scores: dict[str, np.ndarray]
    folds_per_repetition: int
    metrics: tuple[str, ...] = METRICS

    def mean_scores(self, name: str) -> dict[str, float]:
        return dict(zip(self.metrics, self.scores[name].mean(axis=0), strict=True))

    def compare(self, first: str, second: str, metric: str = "log_loss") -> PairedComparison:
        """Paired difference on one metric (default: log loss, lower is better).

        The standard error divides by sqrt(repetitions), not sqrt(folds): folds of one repetition
        share data, so only the repetitions count as roughly independent replicates.
        """
        column = self.metrics.index(metric)
        difference = self.scores[second][:, column] - self.scores[first][:, column]
        repetitions = len(difference) / self.folds_per_repetition
        return PairedComparison(
            mean_difference=float(difference.mean()),
            standard_error=float(difference.std(ddof=1) / math.sqrt(repetitions)),
            share_of_folds_second_better=float((difference < 0).mean()),
        )


def cross_validate(
    labels: np.ndarray,
    models: Mapping[str, Model],
    repetitions: int = 20,
    folds: int = 5,
    seed: int = 0,
) -> CrossValidationResult:
    """Score every model on the same stratified folds, repeated with different shuffles.

    Repetition r uses StratifiedKFold(folds, shuffle=True, random_state=seed + r).
    """
    scores: dict[str, list[tuple[float, float, float]]] = {name: [] for name in models}
    for repetition in range(repetitions):
        splitter = StratifiedKFold(folds, shuffle=True, random_state=seed + repetition)
        for train, test in splitter.split(np.zeros(len(labels)), labels):
            for name, model in models.items():
                probability = np.clip(model(train, test), PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR)
                truth = labels[test]
                scores[name].append(
                    (
                        log_loss(truth, probability, labels=[0, 1]),
                        brier_score_loss(truth, probability),
                        roc_auc_score(truth, probability),
                    )
                )
    return CrossValidationResult({n: np.array(s) for n, s in scores.items()}, folds)


def cross_validate_losses(
    item_count: int,
    models: Mapping[str, Callable[[np.ndarray, np.ndarray], float]],
    repetitions: int = 5,
    folds: int = 5,
    seed: int = 0,
    metric: str = "loss",
) -> CrossValidationResult:
    """Like `cross_validate` for models that score a held-out fold themselves.

    Items (e.g. words) are split with KFold(folds, shuffle=True, random_state=seed + r); each
    model maps (training items, test items) to one loss for the fold (lower is better).
    """
    scores: dict[str, list[tuple[float]]] = {name: [] for name in models}
    for repetition in range(repetitions):
        splitter = KFold(folds, shuffle=True, random_state=seed + repetition)
        for train, test in splitter.split(np.zeros(item_count)):
            for name, model in models.items():
                scores[name].append((model(train, test),))
    return CrossValidationResult({n: np.array(s) for n, s in scores.items()}, folds, (metric,))


def logistic_model(
    labels: np.ndarray,
    make_matrices: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    strengths: np.ndarray = DEFAULT_STRENGTHS,
) -> Model:
    """L2 logistic regression (ln rank standardised, see ContinuousScaler); strength by inner CV.

    `make_matrices(train, test)` returns the feature matrices; it must fit any encoder on the
    training rows only.
    """

    def predict(train: np.ndarray, test: np.ndarray) -> np.ndarray:
        train_matrix, test_matrix = make_matrices(train, test)
        scaler = ContinuousScaler().fit(train_matrix)
        regression = LogisticRegressionCV(Cs=strengths, cv=5, scoring="neg_log_loss", max_iter=2000)
        regression.fit(scaler.transform(train_matrix), labels[train])
        return regression.predict_proba(scaler.transform(test_matrix))[:, 1]

    return predict
