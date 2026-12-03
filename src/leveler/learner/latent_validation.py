"""Choosing the L2 strength and judging the latent model on words it has not seen.

Everything here splits by WORD: all observations of a held-out word are held out together, and its
features alone give the prior that is scored. The score of a held-out word is
log( p P(its answers and checks | K=1) + (1 - p) P(... | K=0) ), p = prior from its features.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from sklearn.model_selection import KFold

from leveler.learner.crossval import CrossValidationResult, cross_validate_losses
from leveler.learner.latent import (
    KNOW,
    LatentData,
    LatentFit,
    fit_latent,
    held_out_log_likelihood,
)

DEFAULT_LATENT_STRENGTHS = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)


class Variant(NamedTuple):
    """Which latent model to fit."""

    with_facts: bool
    difficulty_dependent: bool


FREQUENCY_ONLY = "frequency-only prior"
WITH_DICTIONARY = "dictionary prior (constant answer rates)"
WITH_DIFFICULTY = "dictionary prior + difficulty-dependent answer rates"
VARIANTS = {
    FREQUENCY_ONLY: Variant(False, False),
    WITH_DICTIONARY: Variant(True, False),
    WITH_DIFFICULTY: Variant(True, True),
}


def _split(data: LatentData, train_words: np.ndarray, test_words: np.ndarray):
    """Training data (train words' rows plus all made-up rows) and test data (test words' rows)."""
    train_rows = np.concatenate([data.rows_of_words(train_words), data.made_up_rows])
    return data.take_rows(train_rows), data.take_rows(data.rows_of_words(test_words))


def choose_strength(
    data: LatentData,
    variant: Variant,
    strengths: tuple[float, ...] = DEFAULT_LATENT_STRENGTHS,
    folds: int = 5,
    seed: int = 0,
) -> tuple[float, dict[float, float]]:
    """The strength with the best held-out likelihood (cross-validation over words).

    Returns it with the held-out log-likelihood per observation row for every strength.
    """
    totals = {c: [0.0, 0] for c in strengths}
    for train_words, test_words in KFold(folds, shuffle=True, random_state=seed).split(
        np.zeros(len(data.lemmas))
    ):
        train, test = _split(data, train_words, test_words)
        for strength in strengths:
            log_likelihood, rows = held_out_log_likelihood(
                fit_latent(train, strength, *variant), test
            )
            totals[strength][0] += log_likelihood
            totals[strength][1] += rows
    per_row = {c: total / rows for c, (total, rows) in totals.items()}
    return max(per_row, key=per_row.get), per_row


def compare_priors(
    data: LatentData,
    repetitions: int = 5,
    folds: int = 5,
    seed: int = 0,
    strengths: tuple[float, ...] = DEFAULT_LATENT_STRENGTHS,
) -> CrossValidationResult:
    """Held-out loss (negative log-likelihood per observation row) of each latent variant in
    VARIANTS on the same folds. The strength is re-chosen inside every training fold."""

    def model(variant: Variant):
        def loss(train_words: np.ndarray, test_words: np.ndarray) -> float:
            train, test = _split(data, train_words, test_words)
            strength, _ = choose_strength(train, variant, strengths, folds=4, seed=seed)
            log_likelihood, rows = held_out_log_likelihood(
                fit_latent(train, strength, *variant), test
            )
            return -log_likelihood / rows

        return loss

    models = {name: model(variant) for name, variant in VARIANTS.items()}
    return cross_validate_losses(
        len(data.lemmas), models, repetitions, folds, seed, metric="answer_loss"
    )


@dataclass(frozen=True)
class CalibrationBand:
    n: int
    mean_predicted: float
    observed: float


def predicted_know_probability(fit: LatentFit, data: LatentData) -> np.ndarray:
    """For every real-word row of `data`, P(answer = know) predicted from the word's features
    alone (the prior, not the word's posterior), through the fit's answer rates."""
    difficulty = fit.prior_logit(data.word_features)[data.word_index[data.real_rows]]
    prior = 1 / (1 + np.exp(-difficulty))
    return (
        prior * fit.answer_given_known(difficulty)[:, KNOW]
        + (1 - prior) * fit.answer_given_unknown[KNOW]
    )


def held_out_know_predictions(
    data: LatentData,
    variant: Variant,
    folds: int = 5,
    seed: int = 0,
    strengths: tuple[float, ...] = DEFAULT_LATENT_STRENGTHS,
) -> tuple[np.ndarray, np.ndarray]:
    """For every real-word row, P(answer = know) predicted from the word's features alone by a
    model that never saw the word, and whether "know" was the answer."""
    predicted, observed = [], []
    for train_words, test_words in KFold(folds, shuffle=True, random_state=seed).split(
        np.zeros(len(data.lemmas))
    ):
        train, test = _split(data, train_words, test_words)
        strength, _ = choose_strength(train, variant, strengths, folds=4, seed=seed)
        fit: LatentFit = fit_latent(train, strength, *variant)
        predicted.append(predicted_know_probability(fit, test))
        observed.append(test.answer[test.real_rows] == KNOW)
    return np.concatenate(predicted), np.concatenate(observed)


def calibration_bands(
    predicted: np.ndarray, observed: np.ndarray, bands: int = 10
) -> list[CalibrationBand]:
    """Equal-count bands of the predictions, with the observed share in each."""
    order = np.argsort(predicted)
    return [
        CalibrationBand(len(i), float(predicted[i].mean()), float(observed[i].mean()))
        for i in np.array_split(order, bands)
    ]


def expected_calibration_error(bands: list[CalibrationBand]) -> float:
    """Weighted mean absolute gap between predicted and observed share."""
    total = sum(b.n for b in bands)
    return sum(b.n * abs(b.mean_predicted - b.observed) for b in bands) / total
