"""The model's checks: how well it predicts answers it was not fitted to.

1. Held-out words: 5-fold cross-validation over units (a real word with all its answers, or one
   made-up word). Each held-out word is predicted from its features alone; the score is the mean
   log-likelihood per answer, per channel (first tap, self-grade).
2. Later answers: fit on each word's first answer only, then predict the first tap of its later
   answers (those before the meaning was shown, see occasions.fittable_observations) from the
   word's first answer; compared with what was tapped as a transition table.
3. Calibration: the out-of-fold predictions of the held-out words against what happened.

Every answer is scored on the scale it was given on (three buttons or four, observations.py),
so each scale has its own channels. The transition table of check 2 is of three-button answers
only: a pair of answers on different scales has no cell in it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import chi2

from leveler.learner.channel_predictions import (
    ChannelProbabilities,
    first_tap_log_likelihood,
    self_grade_log_likelihood,
    self_grade_readings,
)
from leveler.learner.class_model import fit_class_model
from leveler.learner.occasions import (
    FIRST_TAPS,
    KNOW_TAP,
    KNOWN_TAP,
    MATCH_GRADE,
    NO_GRADE,
    NOT_A_WORD,
    RECOGNIZED_GRADE,
    OccasionData,
)
from leveler.learner.strength_selection import choose_strength, unit_folds

BASE_CHANNELS = (
    "first tap (all)",
    "first tap (real words)",
    "match",
    "recognition",
    "four-button first tap (all)",
    "four-button first tap (real words)",
    "second tap",
)
CHANNELS = BASE_CHANNELS + tuple(f"{c}, validation answers" for c in BASE_CHANNELS)
BIN_EDGES = (0.0, 0.1, 0.3, 0.7, 0.9, 1.0)


@dataclass(frozen=True)
class FoldScores:
    """Mean log-likelihood per answer of each channel in each fold (NaN if the fold has none);
    counts[channel] is the number of answers per fold."""

    means: dict[str, np.ndarray]
    counts: dict[str, np.ndarray]

    def pooled_mean(self, channel: str) -> float:
        """Mean over all held-out answers (folds weighted by their size)."""
        means, counts = self.means[channel], self.counts[channel]
        if counts.sum() == 0:
            return float("nan")
        return float(np.nansum(np.nan_to_num(means) * counts) / counts.sum())


def channel_means(
    predicted: ChannelProbabilities, test: OccasionData
) -> dict[str, tuple[float, int]]:
    """Mean log-likelihood per answer and answer count, per channel, over all answers of `test`
    and over its validation answers."""
    tap = first_tap_log_likelihood(predicted, test)
    grade = self_grade_log_likelihood(predicted, test)
    three, four, real = test.three_button, test.four_button, test.word_index != NOT_A_WORD
    columns = {
        "first tap (all)": np.where(three, tap, np.nan),
        "first tap (real words)": np.where(three & real, tap, np.nan),
        "match": np.where(
            three & np.isin(test.self_grade, (MATCH_GRADE - 1, MATCH_GRADE)), grade, np.nan
        ),
        "recognition": np.where(
            three & np.isin(test.self_grade, (RECOGNIZED_GRADE - 1, RECOGNIZED_GRADE)),
            grade,
            np.nan,
        ),
        "four-button first tap (all)": np.where(four, tap, np.nan),
        "four-button first tap (real words)": np.where(four & real, tap, np.nan),
        "second tap": np.where(four & (test.self_grade != NO_GRADE), grade, np.nan),
    }
    result = {}
    for name, values in columns.items():
        for label, subset in (
            (name, values),
            (f"{name}, validation answers", np.where(test.is_validation, values, np.nan)),
        ):
            kept = ~np.isnan(subset)
            result[label] = (float(subset[kept].mean()) if kept.any() else np.nan, int(kept.sum()))
    return result


def _one_fold(train: OccasionData, test: OccasionData, strength: float | None):
    strength = choose_strength(train)[0] if strength is None else strength
    predicted = fit_class_model(train, strength).predict_occasions(test, use_posterior=False)
    return channel_means(predicted, test), predicted


def held_out_predictions(
    data: OccasionData,
    strength: float | None = None,
    folds: int = 5,
    seed: int = 0,
    jobs: int = 1,
) -> tuple[FoldScores, ChannelProbabilities]:
    """Fold scores and the out-of-fold prediction of every occasion (in the order of `data`).

    `strength` None re-chooses it inside every training fold (nothing from the held-out words
    leaks into any choice); a number is used as given (faster, for the app).
    """
    rows = unit_folds(data, folds, seed)
    results = Parallel(n_jobs=jobs)(
        delayed(_one_fold)(data.take_rows(train), data.take_rows(test), strength)
        for train, test in rows
    )
    scores = FoldScores(
        {c: np.array([r[0][c][0] for r in results]) for c in CHANNELS},
        {c: np.array([r[0][c][1] for r in results]) for c in CHANNELS},
    )
    count = data.occasion_count
    out_of_fold = ChannelProbabilities(
        np.zeros((count, 3)), np.zeros((count, 4)), np.zeros((count, 4)), np.zeros((count, 2))
    )
    for (_, test_rows), (_, predicted) in zip(rows, results, strict=True):
        out_of_fold.first_tap[test_rows] = predicted.first_tap
        out_of_fold.self_grade[test_rows] = predicted.self_grade
        out_of_fold.four_button_tap[test_rows] = predicted.four_button_tap
        out_of_fold.second_tap[test_rows] = predicted.second_tap
    return scores, out_of_fold


@dataclass(frozen=True)
class TransitionTable:
    """Rows: the word's first answer; columns: the later answer's first tap (FIRST_TAPS
    order new, familiar, know). `expected` sums the predicted probabilities."""

    observed: np.ndarray  # (3, 3) counts
    expected: np.ndarray  # (3, 3)

    def chi_square(self) -> tuple[float, int, float]:
        """Pearson statistic over the cells, degrees of freedom (rows used x 2) and p-value."""
        rows = self.observed.sum(axis=1) > 0
        observed, expected = self.observed[rows], self.expected[rows]
        statistic = float(((observed - expected) ** 2 / np.maximum(expected, 1e-9)).sum())
        degrees = int(rows.sum()) * (self.observed.shape[1] - 1)
        return statistic, degrees, float(chi2.sf(statistic, degrees))


def first_answer_taps(data: OccasionData, later_rows: np.ndarray) -> np.ndarray:
    """For each later answer, the first tap of the same word's first answer."""
    first_rows = np.flatnonzero(~data.is_later_answer)
    first_tap_of_word = {data.word_index[row]: data.first_tap[row] for row in first_rows}
    return np.array([first_tap_of_word[data.word_index[row]] for row in later_rows], dtype=int)


def three_button_later_rows(data: OccasionData) -> np.ndarray:
    """The later answers of real words that were given on three buttons and whose word's first
    answer was too: the pairs the transition table has cells for."""
    first_rows = np.flatnonzero(~data.is_later_answer & data.three_button)
    words_first_on_three = data.word_index[first_rows]
    return np.flatnonzero(
        data.is_later_answer
        & data.three_button
        & (data.word_index != NOT_A_WORD)
        & np.isin(data.word_index, words_first_on_three)
    )


def later_answer_transitions(data: OccasionData, strength: float) -> TransitionTable:
    """Fit on first answers only; predict each later answer's first tap (posterior predictive
    given the word's first answer) and tabulate it against that first answer. Three-button
    pairs only (see `three_button_later_rows`)."""
    later_rows = three_button_later_rows(data)
    fit = fit_class_model(data.first_answers_only(), strength)
    predicted = fit.predict_occasions(data.take_rows(later_rows), use_posterior=True).first_tap
    earlier = first_answer_taps(data, later_rows)
    observed = np.zeros((len(FIRST_TAPS),) * 2)
    expected = np.zeros_like(observed)
    for first in range(len(FIRST_TAPS)):
        chosen = earlier == first
        observed[first] = np.bincount(data.first_tap[later_rows][chosen], minlength=3)
        expected[first] = predicted[chosen].sum(axis=0)
    return TransitionTable(observed, expected)


@dataclass(frozen=True)
class CalibrationBin:
    low: float
    high: float
    count: int
    mean_predicted: float
    observed_rate: float
    interval: tuple[float, float]


@dataclass(frozen=True)
class Calibration:
    bins: list[CalibrationBin]
    chi_square: float
    degrees: int
    p_value: float


def wilson_interval(successes: int, count: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% interval of a proportion."""
    if count == 0:
        return (np.nan, np.nan)
    p = successes / count
    centre = (p + z**2 / (2 * count)) / (1 + z**2 / count)
    half = z * np.sqrt(p * (1 - p) / count + z**2 / (4 * count**2)) / (1 + z**2 / count)
    return (float(centre - half), float(centre + half))


def calibrate(
    predicted: np.ndarray, observed: np.ndarray, edges: tuple[float, ...] = BIN_EDGES
) -> Calibration:
    """Bins of the predicted probability, observed rate with Wilson intervals, and a chi-square
    of observed against expected counts over the non-empty bins (df = bins used)."""
    bins, statistic = [], 0.0
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        inside = (predicted >= low) & ((predicted < high) | (high == edges[-1]))
        count = int(inside.sum())
        if count == 0:
            bins.append(CalibrationBin(low, high, 0, np.nan, np.nan, (np.nan, np.nan)))
            continue
        mean = float(predicted[inside].mean())
        successes = int(observed[inside].sum())
        statistic += (successes - count * mean) ** 2 / max(count * mean * (1 - mean), 1e-9)
        bins.append(
            CalibrationBin(
                low, high, count, mean, successes / count, wilson_interval(successes, count)
            )
        )
    degrees = sum(b.count > 0 for b in bins)
    return Calibration(bins, float(statistic), degrees, float(chi2.sf(statistic, degrees)))


def channel_calibrations(
    predicted: ChannelProbabilities, data: OccasionData, subset: np.ndarray
) -> dict[str, Calibration]:
    """Calibration of the questions after the reveal and of the strongest first tap, per scale
    (three buttons: "know"; four buttons: "known")."""
    real = (data.word_index != NOT_A_WORD) & subset
    return {
        **{
            name: calibrate(*reading)
            for name, reading in self_grade_readings(predicted, data, real).items()
        },
        **{
            name: calibrate(*reading)
            for name, reading in top_tap_readings(predicted, data, real).items()
        },
    }


def top_tap_readings(
    predicted: ChannelProbabilities, data: OccasionData, subset: np.ndarray
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Predicted and observed share of the strongest first tap on the selected rows, per scale."""
    three, four = subset & data.three_button, subset & data.four_button
    return {
        'first tap "know"': (
            predicted.first_tap[three, KNOW_TAP],
            data.first_tap[three] == KNOW_TAP,
        ),
        'four-button first tap "known"': (
            predicted.four_button_tap[four, KNOWN_TAP],
            data.first_tap[four] == KNOWN_TAP,
        ),
    }
