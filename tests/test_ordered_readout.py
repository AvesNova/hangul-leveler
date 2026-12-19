"""The ordered reading readout: three outcomes off one scale with two thresholds."""

import numpy as np
import pytest
from scipy.optimize import approx_fprime

from leveler.learner.ordered_readout import (
    CHECK_INDEX,
    NO_TAP_INDEX,
    READING_OUTCOMES,
    TAP_INDEX,
    observed_log_probabilities,
    observed_logit_gradients,
    ordered_log_probabilities,
    ordered_logit_gradients,
    ordered_probabilities,
)

LOGITS = np.linspace(-40, 40, 161)


def test_the_outcomes_are_ordered_from_tap_to_no_tap():
    assert READING_OUTCOMES == ("tap", "check", "no_tap")
    assert (TAP_INDEX, CHECK_INDEX, NO_TAP_INDEX) == (0, 1, 2)


@pytest.mark.parametrize("width", [1e-6, 0.3, 1.0, 5.0])
def test_the_probabilities_are_positive_and_sum_to_one_even_far_out(width):
    probabilities = ordered_probabilities(LOGITS, width)
    assert probabilities.shape == (len(LOGITS), 3)
    assert np.isfinite(ordered_log_probabilities(LOGITS, width)).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, rtol=1e-12)


def test_a_stronger_word_is_tapped_less_and_left_untapped_more():
    probabilities = ordered_probabilities(np.linspace(-6, 6, 49), 1.0)
    assert (np.diff(probabilities[:, TAP_INDEX]) < 0).all()
    assert (np.diff(probabilities[:, NO_TAP_INDEX]) > 0).all()
    # the check is the middle outcome: likeliest between the thresholds (v = -w / 2)
    assert np.argmax(probabilities[:, CHECK_INDEX]) == 22


def test_the_two_cumulative_probabilities_are_the_two_thresholds_sigmoids():
    """P(no tap) = sigmoid(eta - c_high) and P(check or no tap) = sigmoid(eta - c_low)."""
    eta, low, high = 0.4, -0.5, 1.1
    tap, check, no_tap = ordered_probabilities(np.array(eta - high), high - low)
    assert no_tap == pytest.approx(1 / (1 + np.exp(-(eta - high))))
    assert check + no_tap == pytest.approx(1 / (1 + np.exp(-(eta - low))))
    assert tap == pytest.approx(1 - 1 / (1 + np.exp(-(eta - low))))


def test_a_wider_gap_between_the_thresholds_moves_taps_to_checks_only():
    narrow, wide = (ordered_probabilities(np.array(0.2), width) for width in (0.5, 1.5))
    assert wide[NO_TAP_INDEX] == pytest.approx(narrow[NO_TAP_INDEX])
    assert wide[CHECK_INDEX] > narrow[CHECK_INDEX]
    assert wide[TAP_INDEX] < narrow[TAP_INDEX]


@pytest.mark.parametrize("outcome", range(3))
def test_the_gradients_match_finite_differences(outcome):
    point = np.array([0.3, 0.8])  # no-tap logit, check width
    by_logit, by_width = ordered_logit_gradients(point[:1], point[1:])
    numeric = approx_fprime(
        point, lambda x: ordered_log_probabilities(x[:1], x[1:])[0, outcome], 1e-7
    )
    assert by_logit[0, outcome] == pytest.approx(numeric[0], abs=1e-5)
    assert by_width[0, outcome] == pytest.approx(numeric[1], abs=1e-5)


def test_an_opening_of_unknown_kind_is_a_tap_or_a_check():
    logits = np.linspace(-30, 30, 61)
    observed = np.exp(observed_log_probabilities(logits, 0.8))
    np.testing.assert_allclose(observed[:, 3], observed[:, TAP_INDEX] + observed[:, CHECK_INDEX])
    by_logit, by_width = observed_logit_gradients(np.array([0.3]), np.array([0.8]))
    numeric = approx_fprime(
        np.array([0.3, 0.8]), lambda x: observed_log_probabilities(x[:1], x[1:])[0, 3], 1e-7
    )
    assert by_logit[0, 3] == pytest.approx(numeric[0], abs=1e-5)
    assert by_width[0, 3] == pytest.approx(numeric[1], abs=1e-5)
