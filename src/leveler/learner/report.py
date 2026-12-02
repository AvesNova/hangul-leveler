"""Text reports for the latent-class learner model."""

from __future__ import annotations

import time

import numpy as np

from leveler.learner.latent import ANSWER_CLASSES, LatentData
from leveler.learner.latent_validation import (
    FREQUENCY_ONLY,
    VARIANTS,
    WITH_DICTIONARY,
    WITH_DIFFICULTY,
    calibration_bands,
    compare_priors,
    expected_calibration_error,
    held_out_know_predictions,
)
from leveler.learner.model import KnownWordsEstimate, LearnerModel


def format_fit(model: LearnerModel, estimate: KnownWordsEstimate) -> str:
    fit = model.fit
    lines = [
        f"Known KRDict nouns/verbs/adjectives/adverbs among the top 100,000: "
        f"{estimate.estimate:,.0f}  (90% range {estimate.low:,.0f} to {estimate.high:,.0f}, "
        f"bootstrap of {estimate.bootstrap_repetitions} refits)",
        f"EM: {fit.iterations} iterations, converged={fit.converged}, "
        f"log-likelihood {fit.log_likelihood:.2f}, L2 strength C = {fit.strength:g}",
        f"Bootstrap time {estimate.seconds:.1f}s",
        f"Data: {len(model.data.lemmas)} real words, {len(model.data.real_rows)} real-word rows, "
        f"{len(model.data.made_up_rows)} made-up rows",
        "",
        "Bootstrap refits at a fixed strength (chosen on all data): the range is slightly narrow.",
        "",
    ]
    lines += _answer_rate_lines(model)
    lines.append(f"Meaning checks: slip {fit.slip:.3f}")
    for version, guess, options in zip(
        fit.check_versions, fit.guess, model.data.check_option_counts, strict=True
    ):
        lines.append(f"  check version {version} ({options} options): guess {guess:.3f}")
    lines.append(
        f"\nLargest prior coefficients (log-odds per unit; intercept {fit.intercept:+.2f}):"
    )
    lines += [f"  {name:38} {value:+.2f}" for name, value in fit.named_coefficients()[:14]]
    return "\n".join(lines)


def _answer_rate_lines(model: LearnerModel) -> list[str]:
    fit = model.fit
    difficulty = fit.prior_logit(model.data.word_features)
    points = np.percentile(difficulty, [10, 50, 90])
    header = "P(answer | known) at the 10th / 50th / 90th percentile word (hard / typical / easy)"
    lines = [header + ", then P(answer | not known):"]
    for i, name in enumerate(ANSWER_CLASSES):
        known = " / ".join(f"{fit.answer_given_known(z)[i]:.3f}" for z in points)
        lines.append(f"  {name:10} {known}   |  {fit.answer_given_unknown[i]:.3f}")
    return lines


def format_validation(data: LatentData, repetitions: int, seed: int) -> str:
    started = time.perf_counter()
    result = compare_priors(data, repetitions=repetitions, seed=seed)
    lines = [
        "Held-out loss (negative log-likelihood per observation row), words split in 5 folds, "
        f"{repetitions} repetitions:"
    ]
    lines += [f"  {name}: {result.mean_scores(name)['answer_loss']:.4f}" for name in VARIANTS]
    for first, second in ((FREQUENCY_ONLY, WITH_DICTIONARY), (WITH_DICTIONARY, WITH_DIFFICULTY)):
        c = result.compare(first, second, "answer_loss")
        lines.append(
            f"  [{second}] minus [{first}]: {c.mean_difference:+.4f} (standard error about "
            f"{c.standard_error:.4f}; better in {c.share_of_folds_second_better:.0%} of folds)"
        )
    lines.append(f"  ({time.perf_counter() - started:.0f}s)")
    for name in (WITH_DICTIONARY, WITH_DIFFICULTY):
        predicted, observed = held_out_know_predictions(data, VARIANTS[name], seed=seed)
        bands = calibration_bands(predicted, observed)
        lines += ["", f"Calibration on held-out words, {name}; P(answer = know) from the prior:"]
        lines.append("  band  rows  predicted  observed")
        for i, band in enumerate(bands, start=1):
            lines.append(f"  {i:4} {band.n:5}  {band.mean_predicted:9.3f}  {band.observed:8.3f}")
        lines.append(f"  expected calibration error {expected_calibration_error(bands):.3f}")
    return "\n".join(lines)
