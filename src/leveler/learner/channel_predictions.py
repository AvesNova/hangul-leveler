"""Predicted probabilities of an occasion's readings, each on the occasion's own answer scale."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from leveler.learner.occasions import (
    MATCH_GRADE,
    NO_GRADE,
    RECOGNIZED_GRADE,
    SECOND_TAP_KNOWN,
    OccasionData,
)

PROBABILITY_FLOOR = 1e-9


@dataclass(frozen=True)
class ChannelProbabilities:
    """Per occasion: P(each first tap) and P(each self-grade), on the occasion's own scale. The
    rows of an array that belong to occasions of the other scale are NaN."""

    first_tap: np.ndarray  # (O, 3) three buttons, ordered new, familiar, know
    self_grade: np.ndarray  # (O, 4) three buttons, normalized within each binary question
    four_button_tap: np.ndarray  # (O, 4) four buttons, ordered unknown, familiar, guess, known
    second_tap: np.ndarray  # (O, 2) four buttons: unknown, known, given the first tap pressed


def first_tap_log_likelihood(predicted: ChannelProbabilities, data: OccasionData) -> np.ndarray:
    """log P(observed first tap) per occasion, on its own scale."""
    three, four = data.three_button, data.four_button
    chosen = np.empty(data.occasion_count)
    chosen[three] = predicted.first_tap[three, data.first_tap[three]]
    chosen[four] = predicted.four_button_tap[four, data.first_tap[four]]
    return np.log(np.maximum(chosen, PROBABILITY_FLOOR))


def self_grade_log_likelihood(predicted: ChannelProbabilities, data: OccasionData) -> np.ndarray:
    """log P(observed self-grade) per occasion on its own scale, NaN where none was asked."""
    asked = data.self_grade != NO_GRADE
    graded, second = data.three_button & asked, data.four_button & asked
    chosen = np.full(data.occasion_count, np.nan)
    chosen[graded] = predicted.self_grade[graded, data.self_grade[graded]]
    chosen[second] = predicted.second_tap[second, data.self_grade[second]]
    return np.where(asked, np.log(np.maximum(chosen, PROBABILITY_FLOOR)), np.nan)


def self_grade_readings(
    predicted: ChannelProbabilities, data: OccasionData, subset: np.ndarray
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Predicted and observed positives per reveal question on the selected rows: the two
    three-button questions, and the four-button second tap."""
    readings = {}
    for label, grade in (
        ('reveal "Match"', MATCH_GRADE),
        ('reveal "Recognized"', RECOGNIZED_GRADE),
    ):
        asked = (
            subset
            & data.three_button
            & ((data.self_grade == grade - 1) | (data.self_grade == grade))
        )
        readings[label] = (predicted.self_grade[asked, grade], data.self_grade[asked] == grade)
    asked = subset & data.four_button & (data.self_grade != NO_GRADE)
    readings['second tap "Known"'] = (
        predicted.second_tap[asked, SECOND_TAP_KNOWN],
        data.self_grade[asked] == SECOND_TAP_KNOWN,
    )
    return readings
