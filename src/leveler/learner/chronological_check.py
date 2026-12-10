"""Fit spatial candidates once before a cutoff and score later, sequential forecasts."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from leveler.learner.comparison_models import ClassModel, DirectPredictors
from leveler.learner.event_replay import (
    CHANNELS,
    HISTORY_MODES,
    Occasion,
    ReplayRow,
    emission_counts,
    history_features,
    reading_group_index,
    replay,
    word_emission_counts,
)
from leveler.learner.features import LexicalDesign, WordFeatureSource
from leveler.learner.observations import Observation
from leveler.learner.reading_evidence import ReadingEvidence
from leveler.learner.strength_models import CONTINUOUS_POINTS, StrengthModel


@dataclass(frozen=True)
class ScoredRows:
    model: str
    history_mode: str
    rows: list[ReplayRow]
    probabilities: np.ndarray
    correlation: float | None = None


def compare(
    events: Sequence[Occasion],
    cutoff: datetime,
    source: WordFeatureSource,
) -> list[ScoredRows]:
    """Train before the cutoff; include newly available evidence in each later forecast."""
    training = [event for event in events if event.at < cutoff and event.available_at < cutoff]
    words = sorted({event.word for event in training})
    if not words:
        raise ValueError("the cutoff leaves no completed training evidence")
    lexical = LexicalDesign(source, words)
    # One evidence slot: this comparison pools every book's reading (no book offsets).
    counts_by_word = word_emission_counts(training)
    training_lexical = lexical.transform(words)
    slot_counts = np.array([counts_by_word[word] for word in words])
    training_counts = slot_counts[:, 0]
    latent_models = {
        "two-class": ClassModel.fit(training_lexical, training_counts, classes=2),
        "three-class": ClassModel.fit(training_lexical, training_counts, classes=3),
        "three-point strength": StrengthModel.fit(training_lexical, slot_counts, points=3),
        "continuous strength": StrengthModel.fit(
            training_lexical, slot_counts, points=CONTINUOUS_POINTS
        ),
        "coupled strengths": StrengthModel.fit(
            training_lexical, slot_counts, points=9, coupled=True
        ),
    }
    scores = []
    for mode in HISTORY_MODES:
        training_rows = replay(training, mode)
        test_rows = [row for row in replay(events, mode) if row.occasion.at >= cutoff]
        if not test_rows:
            raise ValueError("the cutoff leaves no scored test events")
        scored_channels = {row.occasion.channel for row in training_rows}
        if set(CHANNELS) - scored_channels:
            raise ValueError("the cutoff needs scored training events in both channels")
        channels = _channels(test_rows)
        test_lexical = lexical.transform([row.occasion.word for row in test_rows])
        direct = DirectPredictors.fit(
            lexical.transform([row.occasion.word for row in training_rows]),
            history_features(training_rows),
            _channels(training_rows),
            np.array([row.occasion.result for row in training_rows], dtype=float),
        )
        test_counts = emission_counts(test_rows)
        scores.append(
            ScoredRows(
                "direct",
                mode,
                test_rows,
                direct.predict(test_lexical, history_features(test_rows), channels),
            )
        )
        for name, model in latent_models.items():
            scores.append(
                ScoredRows(
                    name,
                    mode,
                    test_rows,
                    model.predict(
                        test_lexical,
                        test_counts[:, None] if isinstance(model, StrengthModel) else test_counts,
                        channels,
                        np.array([reading_group_index(row.occasion) for row in test_rows]),
                    ),
                    model.correlation if isinstance(model, StrengthModel) else None,
                )
            )
    return scores


def _channels(rows: Sequence[ReplayRow]) -> np.ndarray:
    return np.array([CHANNELS.index(row.occasion.channel) for row in rows])


def _slices(row: ReplayRow) -> tuple[str, ...]:
    count = row.observations
    count_band = "0" if count == 0 else "1" if count == 1 else "2–4" if count < 5 else "5+"
    slices = ("all", f"history/{row.history}", f"count/{count_band}", f"delay/{row.delay}")
    if row.occasion.validation_branch:
        return (*slices, f"validation/{row.occasion.validation_branch}")
    return slices


def format_report(
    scores: Sequence[ScoredRows],
    cutoff: datetime,
    reading: Sequence[ReadingEvidence],
    quizzes: Sequence[Observation],
) -> str:
    """Report log loss, outcome rates and calibration bins on the same held-out occasions."""
    lines = [
        "# Chronological reading and quiz comparison",
        "",
        f"Training cutoff {cutoff.isoformat()}.",
        f"Input contains {len(reading)} reading outcomes/exposures "
        f"and {len(quizzes)} quiz answers.",
        "",
        "Scores describe the logged sample. Quiz know responses without a matching reveal question "
        "are excluded from pass scoring. Counts include unscored evidence. "
        "This pass uses the original quiz responses and does not apply later corrections.",
        "",
        "| Model | History used | Target | Test slice | N | Log loss | Mean forecast | Observed |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    calibration = [
        "",
        "## Calibration by forecast band",
        "",
        "| Model | History used | Target | Band | N | Mean forecast | Observed |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for score in scores:
        slices = defaultdict(list)
        bins = defaultdict(list)
        for row, probability in zip(score.rows, score.probabilities, strict=True):
            channel = row.occasion.channel
            pair = (row.occasion.result, probability)
            for label in _slices(row):
                slices[channel, label].append(pair)
            bins[channel, min(4, int(probability * 5))].append(pair)
        for (channel, label), pairs in sorted(slices.items()):
            observed, forecasts = np.array(pairs).T
            probabilities = np.clip(forecasts, 1e-12, 1 - 1e-12)
            loss = -np.mean(
                observed * np.log(probabilities) + (1 - observed) * np.log1p(-probabilities)
            )
            lines.append(
                f"| {score.model} | {score.history_mode} | {channel} | {label} | {len(pairs)} | "
                f"{loss:.3f} | {forecasts.mean():.3f} | {observed.mean():.3f} |"
            )
        for (channel, index), pairs in sorted(bins.items()):
            observed, forecasts = np.array(pairs).T
            calibration.append(
                f"| {score.model} | {score.history_mode} | {channel} | {index / 5:.1f}–"
                f"{(index + 1) / 5:.1f} | {len(pairs)} | "
                f"{forecasts.mean():.3f} | {observed.mean():.3f} |"
            )
    correlations = [
        f"Fitted reading–quiz residual correlation ({score.model}): {score.correlation:.3f}."
        for score in scores
        if score.history_mode == "joint" and score.correlation is not None
    ]
    return "\n".join((*lines, *calibration, "", *correlations, ""))
