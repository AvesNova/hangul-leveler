"""Predicted probabilities of an occasion's readings."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from leveler.learner.occasions import (
    MATCH_GRADE,
    NO_CHECK,
    NO_GRADE,
    RECOGNIZED_GRADE,
    OccasionData,
)

PROBABILITY_FLOOR = 1e-9


@dataclass(frozen=True)
class ChannelProbabilities:
    """Per occasion: P(each first tap), P(each self-grade) and P(multiple choice right)."""

    first_tap: np.ndarray  # (O, 3), ordered dont_know, unsure, know
    self_grade: np.ndarray  # (O, 4), normalized within each binary question
    check_right: np.ndarray  # (O,)


def first_tap_log_likelihood(predicted: ChannelProbabilities, data: OccasionData) -> np.ndarray:
    """log P(observed first tap) per occasion."""
    chosen = predicted.first_tap[np.arange(data.occasion_count), data.first_tap]
    return np.log(np.maximum(chosen, PROBABILITY_FLOOR))


def self_grade_log_likelihood(predicted: ChannelProbabilities, data: OccasionData) -> np.ndarray:
    """log P(observed self-grade) per occasion, NaN where none was asked."""
    asked = data.self_grade != NO_GRADE
    chosen = predicted.self_grade[np.arange(data.occasion_count), np.maximum(data.self_grade, 0)]
    return np.where(asked, np.log(np.maximum(chosen, PROBABILITY_FLOOR)), np.nan)


def self_grade_readings(
    predicted: ChannelProbabilities, data: OccasionData, subset: np.ndarray
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Predicted and observed positives per reveal question on the selected rows."""
    readings = {}
    for label, grade in (
        ('reveal "Match"', MATCH_GRADE),
        ('reveal "Recognized"', RECOGNIZED_GRADE),
    ):
        asked = subset & ((data.self_grade == grade - 1) | (data.self_grade == grade))
        readings[label] = (predicted.self_grade[asked, grade], data.self_grade[asked] == grade)
    return readings


def check_log_likelihood(predicted: ChannelProbabilities, data: OccasionData) -> np.ndarray:
    """log P(observed check outcome) per occasion, NaN where no check was asked."""
    p_right = np.clip(predicted.check_right, PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR)
    outcome = np.where(data.check_right, np.log(p_right), np.log(1 - p_right))
    return np.where(data.check_version != NO_CHECK, outcome, np.nan)
