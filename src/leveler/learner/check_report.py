"""Runs the model's checks (model_checks.py) and writes them as a markdown report.

The report contains personal numbers: write it outside the repository.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from leveler.learner.class_model import CLASS_NAMES, ClassFit
from leveler.learner.features import WordFeatureSource
from leveler.learner.model import (
    KnownWordsEstimate,
    LearnerModel,
    estimate_known_words,
    top_population,
)
from leveler.learner.model_checks import (
    CHANNELS,
    Calibration,
    FoldScores,
    TransitionTable,
    channel_calibrations,
    held_out_predictions,
    later_answer_transitions,
)
from leveler.learner.observations import Observation
from leveler.learner.occasions import (
    FIRST_TAPS,
    FOUR_BUTTON_TAPS,
    SECOND_TAP_KNOWN,
    OccasionData,
)

DISPLAY_ORDER = (2, 1, 0)  # know, familiar, new


@dataclass
class CheckResults:
    model: LearnerModel
    held_out: FoldScores
    later_answers: TransitionTable
    calibrations: dict[str, dict[str, Calibration]]  # subset label -> channel -> calibration
    headline: KnownWordsEstimate
    seconds: float


def run_checks(
    observations: list[Observation],
    source: WordFeatureSource,
    bootstrap: int = 30,
    jobs: int = 1,
    seed: int = 0,
    log=print,
) -> CheckResults:
    """Fit to all answers, then evaluate out of fold. The strength is chosen by cross-validation
    for the full fit and again inside every training fold of the held-out check."""
    started = time.perf_counter()
    model = LearnerModel.fit_observations(observations, source, seed=seed, jobs=jobs)
    data = model.data
    log(f"fitted, strength {model.fit.strength:g}")
    held_out, out_of_fold = held_out_predictions(data, seed=seed, jobs=jobs)
    log("held-out words done")
    later_answers = later_answer_transitions(data, model.fit.strength)
    log("later answers done")
    subsets = {
        "all answers": np.ones(data.occasion_count, dtype=bool),
        "validation answers": data.is_validation,
    }
    calibrations = {
        label: channel_calibrations(out_of_fold, data, mask) for label, mask in subsets.items()
    }
    headline = estimate_known_words(model, top_population(source), bootstrap, seed, jobs)
    return CheckResults(
        model, held_out, later_answers, calibrations, headline, time.perf_counter() - started
    )


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def format_report(results: CheckResults) -> str:
    parts = [
        "# Learner model checks\n",
        *_data_section(results),
        *_held_out_section(results),
        *_later_answer_section(results.later_answers),
        *_calibration_section(results),
        *_parameter_section(results.model.fit),
    ]
    return "\n".join(parts)


def _data_section(r: CheckResults) -> list[str]:
    data: OccasionData = r.model.data
    h = r.headline
    return [
        "## Data and fit\n",
        f"{data.occasion_count} answers fitted ({int(data.is_validation.sum())} validation), "
        f"{len(data.lemmas)} real words, {len(data.made_up_rows)} made-up answers, "
        f"{int(data.is_later_answer.sum())} later answers, "
        f"{int((data.self_grade >= 0).sum())} self-grades. "
        f"{data.excluded_count} answers were excluded from the fit because the meaning of their "
        f"word had been shown earlier (SPEC §3).\n",
        f"L2 strength chosen by cross-validation: {r.model.fit.strength:g}. "
        f"Total time {r.seconds:.0f}s.\n",
        f"Headline, expected number of recalled KRDict content words among the top 100,000 "
        f"(sum of theta): {h.estimate:,.0f}, 5th to 95th percentile {h.low:,.0f} to "
        f"{h.high:,.0f} ({h.bootstrap_repetitions} bootstrap refits).\n",
    ]


def _held_out_section(r: CheckResults) -> list[str]:
    rows = [
        [
            f"{channel} (n={int(r.held_out.counts[channel].sum())})",
            f"{r.held_out.pooled_mean(channel):.4f}",
        ]
        for channel in CHANNELS
    ]
    return [
        "## 1. Held-out words (5-fold over words, strength re-chosen in each training fold)\n",
        "Mean log-likelihood per answer (higher is better), pooled over folds; each held-out "
        "word is predicted from its features alone. The lower rows use only the validation "
        "answers among the held-out answers.\n",
        *table(["channel", "log-likelihood per answer"], rows),
        "",
    ]


def _later_answer_section(transitions: TransitionTable) -> list[str]:
    names = [FIRST_TAPS[k] for k in DISPLAY_ORDER]
    rows = []
    for first in DISPLAY_ORDER:
        cells = [
            f"{transitions.observed[first, k]:.0f} / {transitions.expected[first, k]:.1f}"
            for k in DISPLAY_ORDER
        ]
        rows.append([FIRST_TAPS[first], f"{transitions.observed[first].sum():.0f}"] + cells)
    statistic, degrees, p_value = transitions.chi_square()
    return [
        "## 2. Later answers: fitted on first answers only, later answer's first tap predicted\n",
        "A later answer is a word's second or further answer before its meaning was shown; it is "
        "predicted from the word's first answer only.\n",
        *table(["earlier answer", "n"] + [f"{n}: observed / expected" for n in names], rows),
        f"\nchi-square {statistic:.1f}, df {degrees}, p = {p_value:.3g}\n",
    ]


def _calibration_table(calibration: Calibration) -> list[str]:
    rows = []
    for b in calibration.bins:
        label = f"[{b.low:g}, {b.high:g}{']' if b.high == 1 else ')'}"
        if b.count == 0:
            rows.append([label, "0", "", "", ""])
        else:
            interval = f"{b.interval[0]:.3f} to {b.interval[1]:.3f}"
            rows.append(
                [label, str(b.count), f"{b.mean_predicted:.3f}", f"{b.observed_rate:.3f}", interval]
            )
    lines = table(["bin", "n", "mean predicted", "observed", "Wilson 95%"], rows)
    return lines + [
        f"\nchi-square {calibration.chi_square:.1f}, df {calibration.degrees}, "
        f"p = {calibration.p_value:.3g}\n"
    ]


def _calibration_section(r: CheckResults) -> list[str]:
    lines = [
        "## 3. Calibration (out of fold, real words)\n",
        "Each answer is predicted by models that never saw its word.\n",
    ]
    for subset, channels in r.calibrations.items():
        for name, calibration in channels.items():
            if any(b.count for b in calibration.bins):  # a scale with no answers has no table
                lines += [f"**{name}, {subset}**\n", *_calibration_table(calibration)]
    return lines


def _parameter_section(fit: ClassFit) -> list[str]:
    header = ["class", "new", "familiar", "know", "miss", "match", "unrecognized", "recognized"]
    rows = [
        [name] + [f"{v:.3f}" for v in (*fit.tap_given_class[k], *fit.grade_given_class[k])]
        for k, name in enumerate(CLASS_NAMES)
    ]
    four_button_header = ["class", *FOUR_BUTTON_TAPS] + [
        f"known after {first_tap}" for first_tap in FOUR_BUTTON_TAPS
    ]
    four_button_rows = [
        [name]
        + [f"{v:.3f}" for v in fit.four_button_tap_given_class[k]]
        + [f"{v:.3f}" for v in fit.second_tap_given_class[k, :, SECOND_TAP_KNOWN]]
        for k, name in enumerate(CLASS_NAMES)
    ]
    return [
        "## 4. Fitted parameters\n",
        f"- class thresholds c_1, c_2: {fit.thresholds[0]:.2f}, {fit.thresholds[1]:.2f}",
        f"- converged: {fit.converged} in {fit.iterations} EM iterations, "
        f"log-likelihood {fit.log_likelihood:.1f}",
        "",
        "Three buttons: the first tap, then each reveal question.\n",
        *table(header, rows),
        "",
        "Four buttons: the first tap, then the chance of a second tap Known after each first "
        "tap (the pseudo-counts alone where no such answer was given).\n",
        *table(four_button_header, four_button_rows),
    ]
