"""Choosing the L2 strength of the class model by cross-validation over words.

Folds split by unit (a real word with all its occasions, or one made-up word); the score of a
strength is the held-out joint marginal log-likelihood per occasion (features alone give each
held-out word's prior).
"""

from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import KFold

from leveler.learner.class_model import fit_class_model, held_out_log_likelihood
from leveler.learner.occasions import OccasionData

DEFAULT_STRENGTHS = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)


def unit_folds(data: OccasionData, folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """(training rows, test rows) of each fold; a unit never straddles the two."""
    return [
        (data.rows_of_units(train_units), data.rows_of_units(test_units))
        for train_units, test_units in KFold(folds, shuffle=True, random_state=seed).split(
            np.zeros(data.unit_count)
        )
    ]


def _score_one(train: OccasionData, test: OccasionData, strength: float):
    log_likelihood, count = held_out_log_likelihood(fit_class_model(train, strength), test)
    return strength, log_likelihood, count


def choose_strength(
    data: OccasionData,
    strengths: tuple[float, ...] = DEFAULT_STRENGTHS,
    folds: int = 5,
    seed: int = 0,
    jobs: int = 1,
) -> tuple[float, dict[float, float]]:
    """The strength with the best held-out log-likelihood per occasion, and all the scores."""
    splits = [
        (data.take_rows(train), data.take_rows(test))
        for train, test in unit_folds(data, folds, seed)
    ]
    results = Parallel(n_jobs=jobs)(
        delayed(_score_one)(train, test, strength)
        for train, test in splits
        for strength in strengths
    )
    totals = {strength: [0.0, 0] for strength in strengths}
    for strength, log_likelihood, count in results:
        totals[strength][0] += log_likelihood
        totals[strength][1] += count
    per_occasion = {c: total / count for c, (total, count) in totals.items()}
    return max(per_occasion, key=per_occasion.get), per_occasion
