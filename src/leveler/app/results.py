"""The numbers and charts of the results page, computed from the one shared learner model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from leveler.app import charts
from leveler.app.chart_theme import answer_label, short_number
from leveler.app.settings import AppSettings
from leveler.learner.current import current_model
from leveler.learner.latent import ANSWER_CLASS_OF, ANSWER_CLASSES, KNOW
from leveler.learner.latent_validation import calibration_bands, predicted_know_probability
from leveler.learner.model import (
    KnownWordsEstimate,
    LearnerModel,
    Population,
    estimate_known_words,
    level_size,
    top_population,
)
from leveler.learner.observations import (
    PURPOSE_GENERAL,
    PURPOSE_VALIDATION,
    Observation,
    read_observations,
)
from leveler.learner.quiz_design import RANK_BANDS, band_of

CURVE_BINS = 40  # equal-width bins of ln rank
CALIBRATION_BANDS = 10
JITTER = 0.015  # vertical, only to separate dots that would overlap


@dataclass(frozen=True)
class Results:
    estimate: KnownWordsEstimate
    level: int
    answers_general: int
    answers_validation: int
    made_up_answers: int
    chart_specs: dict[str, dict]


def compute_results(settings: AppSettings) -> Results:
    """Fit (or load) the learner model and compute everything the results page shows.

    Slow: the bootstrap refits the model `settings.bootstrap_repetitions` times.
    """
    from leveler.cli import load_lexicon

    lexicon = load_lexicon(settings.lexicon)
    model = current_model(lexicon, settings.observations, settings.facts, settings.cache_dir)
    population = top_population(model.source)
    estimate = estimate_known_words(model, population, settings.bootstrap_repetitions)
    observations = read_observations(settings.observations)
    real_answers = _real_word_answers(observations, model)
    return Results(
        estimate=estimate,
        level=level_size(model, population),
        answers_general=sum(o.purpose == PURPOSE_GENERAL for o in observations),
        answers_validation=sum(o.purpose == PURPOSE_VALIDATION for o in observations),
        made_up_answers=sum(not o.is_real_word for o in observations),
        chart_specs={
            "prior": charts.prior_curve_chart(
                prior_curve_rows(model, population), answered_rows(real_answers, model)
            ),
            "bands": charts.band_counts_chart(band_rows(real_answers)),
            "calibration": charts.calibration_chart(calibration_rows(model)),
        },
    )


def _real_word_answers(
    observations: list[Observation], model: LearnerModel
) -> list[tuple[str, int, str]]:
    """(word, frequency rank, answer class) of each real word that has a rank, once per word:
    its latest effective answer."""
    latest: dict[str, tuple[str, int, str]] = {}
    for observation in observations:
        rank = model.source.frequency_rank(observation.word) if observation.is_real_word else None
        if rank is not None:
            answer = ANSWER_CLASS_OF[observation.answer]
            latest[observation.word] = (observation.word, rank, answer)
    return list(latest.values())


def prior_curve_rows(model: LearnerModel, population: Population) -> list[dict]:
    """The model's prior P(known), averaged in equal-width bins of ln rank over the population."""
    ranks = np.array([features.frequency_rank for features in population.features])
    probability = model.fit.prior(population.features)
    edges = np.exp(np.linspace(0, np.log(ranks.max() + 1), CURVE_BINS + 1))
    rows = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        in_bin = (ranks >= low) & (ranks < high)
        if in_bin.any():
            rows.append(
                {
                    "rank": round(float(np.sqrt(low * high)), 1),
                    "probability": round(float(probability[in_bin].mean()), 4),
                }
            )
    return rows


def answered_rows(real_answers: list[tuple[str, int, str]], model: LearnerModel) -> list[dict]:
    """One dot per answered word at its P(known), with a small seeded vertical jitter."""
    generator = np.random.default_rng(0)
    rows = []
    for word, rank, answer in real_answers:
        probability = model.probability_known(word)
        height = probability + float(generator.uniform(-JITTER, JITTER))
        label = answer_label(answer)
        rows.append(
            {
                "word": word,
                "rank": rank,
                "answer": label,
                "probability": round(probability, 3),
                "height": round(min(1.0, max(0.0, height)), 3),
                "details": f"{word} · rank {rank:,} · {label} · p {probability:.2f}",
            }
        )
    return rows


def band_label(band: int) -> str:
    """Short axis label of a rank band, e.g. "1k-5k"."""
    low, high = RANK_BANDS[band]
    return f"{short_number(low - 1) if low > 1 else 1}\u2013{short_number(high)}"


def band_rows(real_answers: list[tuple[str, int, str]]) -> list[dict]:
    counts = np.zeros((len(RANK_BANDS), len(ANSWER_CLASSES)), dtype=int)
    for _, rank, answer in real_answers:
        band = band_of(rank)
        if band >= 0:
            counts[band, ANSWER_CLASSES.index(answer)] += 1
    return [
        {
            "band": band_label(band),
            "answer": answer_label(answer),
            "answer_order": order,
            "count": int(counts[band, order]),
        }
        for band in range(len(RANK_BANDS))
        for order, answer in enumerate(ANSWER_CLASSES)
    ]


def calibration_rows(model: LearnerModel) -> list[dict]:
    """Predicted against observed share of "know" answers in equal-count bands.

    In-sample: the model was fitted to these answers, so this checks the fit, not generalisation
    (`leveler learner compare` does the held-out version). Empty if there are no real answers.
    """
    data = model.data
    if len(data.real_rows) < CALIBRATION_BANDS:
        return []
    predicted = predicted_know_probability(model.fit, data)
    observed = data.answer[data.real_rows] == KNOW
    return [
        {
            "n": band.n,
            "predicted": round(band.mean_predicted, 4),
            "observed": round(band.observed, 4),
            "details": (
                f"{band.n} answers · predicted {band.mean_predicted:.2f}"
                f" · observed {band.observed:.2f}"
            ),
        }
        for band in calibration_bands(predicted, observed, CALIBRATION_BANDS)
    ]
