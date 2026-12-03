"""Predicted probabilities of an occasion's readings."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from leveler.learner.occasions import NO_CHECK, NO_GRADE, OccasionData

PROBABILITY_FLOOR = 1e-9


@dataclass(frozen=True)
class ChannelProbabilities:
    """Per occasion: P(each first tap), P(each self-grade) and P(multiple choice right)."""

    first_tap: np.ndarray  # (O, 3), ordered dont_know, unsure, know
    self_grade: np.ndarray  # (O, 3), ordered no_idea, half, knew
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


def check_log_likelihood(predicted: ChannelProbabilities, data: OccasionData) -> np.ndarray:
    """log P(observed check outcome) per occasion, NaN where no check was asked."""
    p_right = np.clip(predicted.check_right, PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR)
    outcome = np.where(data.check_right, np.log(p_right), np.log(1 - p_right))
    return np.where(data.check_version != NO_CHECK, outcome, np.nan)
