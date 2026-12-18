"""The numbers and charts of the results page, computed from the one shared learner model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from leveler.app import charts
from leveler.app.chart_theme import ANSWER_STYLES, SCALE_LABELS, answer_label, short_number
from leveler.app.settings import AppSettings
from leveler.learner.channel_predictions import self_grade_readings
from leveler.learner.class_model import CLASS_NAMES
from leveler.learner.current import current_model
from leveler.learner.model import (
    KnownWordsEstimate,
    LearnerModel,
    Population,
    estimate_known_words,
    level_size,
    top_population,
)
from leveler.learner.model_checks import held_out_predictions, top_tap_readings
from leveler.learner.observations import (
    PURPOSE_GENERAL,
    PURPOSE_VALIDATION,
    Observation,
    read_observations,
)
from leveler.learner.occasions import NOT_A_WORD
from leveler.learner.quiz_design import RANK_BANDS, band_of

CURVE_BINS = 40  # equal-width bins of ln rank
CALIBRATION_BANDS = 10  # equal-count bands of predicted probability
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
            "recall": charts.recall_curve_chart(
                prior_curve_rows(model, population), answered_rows(real_answers, model)
            ),
            "bands": charts.band_counts_chart(band_rows(real_answers)),
            "calibration": charts.calibration_chart(calibration_rows(model)),
        },
    )


@dataclass(frozen=True)
class WordAnswer:
    """A real word's latest effective answer, on the scale it was given on."""

    word: str
    frequency_rank: int
    scale: str
    answer: str


def _real_word_answers(observations: list[Observation], model: LearnerModel) -> list[WordAnswer]:
    """The latest effective answer of each real word that has a rank, once per word."""
    latest: dict[str, WordAnswer] = {}
    for observation in observations:
        rank = model.source.frequency_rank(observation.word) if observation.is_real_word else None
        if rank is not None:
            latest[observation.word] = WordAnswer(
                observation.word, rank, observation.answer_scale, observation.answer
            )
    return list(latest.values())


def prior_curve_rows(model: LearnerModel, population: Population) -> list[dict]:
    """theta and the three class probabilities, averaged in equal-width bins of ln rank over the
    population (answered words use their posterior, the rest their features)."""
    ranks = np.array([features.frequency_rank for features in population.features])
    classes = model.class_probabilities(population.lemmas, population.features)
    recall = model.recall(population.lemmas, population.features)
    edges = np.exp(np.linspace(0, np.log(ranks.max() + 1), CURVE_BINS + 1))
    rows = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        in_bin = (ranks >= low) & (ranks < high)
        if in_bin.any():
            row = {"rank": round(float(np.sqrt(low * high)), 1)}
            row["recall"] = round(float(recall[in_bin].mean()), 4)
            for name, share in zip(CLASS_NAMES, classes[in_bin].mean(axis=0), strict=True):
                row[name] = round(float(share), 4)
            rows.append(row)
    return rows


def answered_rows(real_answers: list[WordAnswer], model: LearnerModel) -> list[dict]:
    """One dot per answered word at its theta, with a small seeded vertical jitter, labelled
    with its latest answer on that answer's own scale."""
    generator = np.random.default_rng(0)
    rows = []
    for latest in real_answers:
        word, rank = latest.word, latest.frequency_rank
        probability = model.word_recall(word)
        height = probability + float(generator.uniform(-JITTER, JITTER))
        label = answer_label(latest.scale, latest.answer)
        rows.append(
            {
                "word": word,
                "rank": rank,
                "scale": SCALE_LABELS[latest.scale],
                "answer": label,
                "probability": round(probability, 3),
                "height": round(min(1.0, max(0.0, height)), 3),
                "details": f"{word} · rank {rank:,} · {label} · θ {probability:.2f}",
            }
        )
    return rows


def band_label(band: int) -> str:
    """Short axis label of a rank band, e.g. "1k-5k"."""
    low, high = RANK_BANDS[band]
    return f"{short_number(low - 1) if low > 1 else 1}\u2013{short_number(high)}"


def band_rows(real_answers: list[WordAnswer]) -> list[dict]:
    """Per rank band, how many words have each answer as their latest: one count per answer
    of each scale that has answers (an answer on three buttons is never counted with one on
    four)."""
    counts = {key: np.zeros(len(RANK_BANDS), dtype=int) for key in ANSWER_STYLES}
    for latest in real_answers:
        band = band_of(latest.frequency_rank)
        if band >= 0:
            counts[latest.scale, latest.answer][band] += 1
    scales_present = {latest.scale for latest in real_answers}
    return [
        {
            "band": band_label(band),
            "scale": SCALE_LABELS[scale],
            "answer": answer_label(scale, answer),
            "answer_order": order,
            "count": int(counts[scale, answer][band]),
        }
        for band in range(len(RANK_BANDS))
        for order, (scale, answer) in enumerate(ANSWER_STYLES)
        if scale in scales_present
    ]


def calibration_rows(model: LearnerModel) -> list[dict]:
    """Predicted against observed outcomes in equal-count bands of the predicted share.

    Out of fold: each answer is predicted by a model fitted without its word (5 folds, the
    strength of the full fit), so this checks generalisation. Empty if there are too few answers.
    """
    data = model.data
    _, predicted = held_out_predictions(data, strength=model.fit.strength)
    real = data.word_index != NOT_A_WORD
    readings = {
        **top_tap_readings(predicted, data, real),
        **self_grade_readings(predicted, data, real),
    }
    rows = []
    for reading, (expected, observed) in readings.items():
        if len(expected) < CALIBRATION_BANDS:
            continue
        for band in np.array_split(np.argsort(expected), CALIBRATION_BANDS):
            mean_predicted, rate = float(expected[band].mean()), float(observed[band].mean())
            rows.append(
                {
                    "reading": reading,
                    "n": len(band),
                    "predicted": round(mean_predicted, 4),
                    "observed": round(rate, 4),
                    "details": (
                        f"{reading} · {len(band)} answers · predicted {mean_predicted:.2f}"
                        f" · observed {rate:.2f}"
                    ),
                }
            )
    return rows
