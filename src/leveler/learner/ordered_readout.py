"""The ordered reading readout: one scale, two thresholds, three outcomes.

A content word met while reading ends as a tap (looked up), a check (tapped, gloss seen, then
marked "just checking": not totally sure) or no tap. With eta the word's place on the reading
scale (strength, book offset and repeat shift) and thresholds c_low < c_high:

    P(tap)    = 1 - sigmoid(eta - c_low)
    P(check)  = sigmoid(eta - c_low) - sigmoid(eta - c_high)
    P(no tap) = sigmoid(eta - c_high)

(a cumulative-logit, or proportional-odds, readout: both thresholds see the same eta). The
functions here take the no-tap logit v = eta - c_high and the check width w = c_high - c_low
> 0, so the logit of "not looked up" (check or no tap) is v + w. The gloss is opened on a tap
or a check: P(gloss opened) = 1 - P(no tap). That is also the likelihood of an opening whose
kind was not recorded (`OPENED`, reading_evidence.py), the fourth observed outcome.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit

from leveler.learner.reading_evidence import CHECK, NO_TAP, OPENED, TAP

READING_OUTCOMES = (TAP, CHECK, NO_TAP)  # ordered, weakest knowledge first
TAP_INDEX, CHECK_INDEX, NO_TAP_INDEX = range(3)
# what a reading occurrence can show: the three outcomes, or an opening of unknown kind
OBSERVED_READING_OUTCOMES = (*READING_OUTCOMES, OPENED)


def ordered_log_probabilities(no_tap_logit: np.ndarray, check_width: np.ndarray) -> np.ndarray:
    """log P of each outcome in `READING_OUTCOMES` order on a new last axis. `check_width`
    broadcasts against `no_tap_logit` and must be positive."""
    no_tap_logit, check_width = np.broadcast_arrays(no_tap_logit, check_width)
    not_looked_up_logit = no_tap_logit + check_width
    log_tap = -np.logaddexp(0.0, not_looked_up_logit)
    log_no_tap = -np.logaddexp(0.0, -no_tap_logit)
    # sigmoid(v + w) - sigmoid(v) = sigmoid(v + w) * sigmoid(-v) * (1 - exp(-w)): no cancellation
    log_check = (
        -np.logaddexp(0.0, -not_looked_up_logit)
        - np.logaddexp(0.0, no_tap_logit)
        + np.log(-np.expm1(-check_width))
    )
    return np.stack((log_tap, log_check, log_no_tap), axis=-1)


def ordered_probabilities(no_tap_logit: np.ndarray, check_width: np.ndarray) -> np.ndarray:
    """P of each outcome in `READING_OUTCOMES` order on a new last axis (they sum to 1)."""
    return np.exp(ordered_log_probabilities(no_tap_logit, check_width))


def ordered_logit_gradients(
    no_tap_logit: np.ndarray, check_width: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """d log P(outcome) / d no-tap logit and / d check width, each with the outcomes on a new
    last axis in `READING_OUTCOMES` order."""
    no_tap_logit, check_width = np.broadcast_arrays(no_tap_logit, check_width)
    not_looked_up = expit(no_tap_logit + check_width)
    no_tap = expit(no_tap_logit)
    by_logit = np.stack((-not_looked_up, 1 - not_looked_up - no_tap, 1 - no_tap), axis=-1)
    by_width = np.stack(
        (-not_looked_up, 1 - not_looked_up + 1 / np.expm1(check_width), np.zeros_like(no_tap)),
        axis=-1,
    )
    return by_logit, by_width


def observed_log_probabilities(no_tap_logit: np.ndarray, check_width: np.ndarray) -> np.ndarray:
    """log P of each outcome in `OBSERVED_READING_OUTCOMES` order on a new last axis: the
    three outcomes, then an opening of unknown kind, log P(tap or check) = log sigmoid(-v)."""
    log_opened = -np.logaddexp(0.0, np.broadcast_arrays(no_tap_logit, check_width)[0])
    return np.concatenate(
        (ordered_log_probabilities(no_tap_logit, check_width), log_opened[..., None]), axis=-1
    )


def observed_logit_gradients(
    no_tap_logit: np.ndarray, check_width: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """`ordered_logit_gradients` with an opening of unknown kind last: d log sigmoid(-v) / d v =
    -sigmoid(v), and it does not depend on the check width."""
    by_logit, by_width = ordered_logit_gradients(no_tap_logit, check_width)
    no_tap = expit(np.broadcast_arrays(no_tap_logit, check_width)[0])
    return (
        np.concatenate((by_logit, -no_tap[..., None]), axis=-1),
        np.concatenate((by_width, np.zeros_like(no_tap)[..., None]), axis=-1),
    )
