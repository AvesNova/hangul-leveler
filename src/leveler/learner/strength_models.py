"""Gaussian word strengths and categorical readouts, integrated by quadrature.

Evidence is counted per slot: slot 0 holds evidence with no book (quiz answers), and slot b >= 1
the reading outcomes in book b. A book has its own tap-rate offset delta_b, added to every no-tap
logit of its reading outcomes:

    logit P(no tap | strength s, book b) = intercept + delta_b + slope * s

so word strengths are learned from every book while each book keeps its own readiness to tap
(its text, genre, the reader's practice when reading it). The offsets share the ridge penalty
of every other parameter: a N(0, 1 / REGULARIZATION) prior.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize
from scipy.special import logsumexp

from leveler.learner.class_model import Readout
from leveler.learner.comparison_models import GROUP_SLICES, REGULARIZATION, _log_probabilities
from leveler.learner.event_replay import (
    EMISSION_INDEX,
    EMISSIONS,
    READING_FIRST,
    READING_GROUPS,
)

# Each conditional group has a reference slope of zero. For the first response, the
# low-strength options may decrease and Know may increase, allowing Familiar a middle peak.
# The readouts of later reading appearances are not free: see LOG_APPEARANCE.
SLOPE_BOUNDS = {
    (READING_FIRST, "no_tap"): (0, None),
    ("first", "know"): (0, None),
    ("first", "new"): (None, 0),
    ("after_know", "match"): (0, None),
    ("after_familiar", "recognized"): (None, None),
    ("after_new", "recognized"): (None, None),
}
SLOPE_INDEX = [EMISSION_INDEX[key] for key in SLOPE_BOUNDS]
REPEAT_GROUPS = READING_GROUPS[1:]
REPEAT_TAP = np.array([EMISSION_INDEX[group, "tap"] for group in REPEAT_GROUPS])
REPEAT_NO_TAP = np.array([EMISSION_INDEX[group, "no_tap"] for group in REPEAT_GROUPS])
FIRST_TAP = EMISSION_INDEX[READING_FIRST, "tap"]
FIRST_NO_TAP = EMISSION_INDEX[READING_FIRST, "no_tap"]
# Emissions with their own intercept parameter: all but the later reading appearances.
BASE_EMISSIONS = np.array(
    [index for index, (group, _) in enumerate(EMISSIONS) if group not in REPEAT_GROUPS]
)


# The no-tap readout of appearance k >= 2 is tied to the first appearance's by two fitted numbers:
#   intercept_k = intercept_1 + shift * log k,   slope_k = slope_1 * k ** decay
# so every later appearance changes the readout less than the one before, with no last appearance
# set by hand, and the slope keeps its sign. The penalty pulls shift and decay to 0: with little
# data a repeat reads like a first appearance.
LOG_APPEARANCE = np.log(np.arange(2, len(READING_GROUPS) + 1))
EMISSION_CHANNEL = np.array([int(group not in READING_GROUPS) for group, _ in EMISSIONS])
CONTINUOUS_POINTS = 17
READ_SUCCESS = np.array([EMISSION_INDEX[group, "no_tap"] for group in READING_GROUPS])
QUIZ_FIRST = EMISSION_INDEX["first", "know"]
QUIZ_MATCH = EMISSION_INDEX["after_know", "match"]
NO_TAP = np.array(
    [
        index
        for index, (group, value) in enumerate(EMISSIONS)
        if group in READING_GROUPS and value == "no_tap"
    ]
)


@dataclass(frozen=True)
class StrengthModel:
    """Shared scalar strength or a bivariate reading and recall strength, with book offsets."""

    coefficients: np.ndarray
    intercepts: np.ndarray
    slopes: np.ndarray
    offsets: np.ndarray  # tap-rate offset of each book slot, slot 1 first
    correlation_parameter: float | None
    nodes: np.ndarray
    log_weights: np.ndarray

    @property
    def correlation(self) -> float | None:
        return (
            None
            if self.correlation_parameter is None
            else float(np.tanh(self.correlation_parameter))
        )

    @classmethod
    def fit(
        cls, lexical: np.ndarray, counts: np.ndarray, points: int, *, coupled: bool = False
    ) -> StrengthModel:
        """Fit the marginal likelihood of each word's earlier observations. `counts` is
        (words, slots, emissions): slot 0 has no offset, every later slot is one book."""
        counts = np.asarray(counts, dtype=float)
        books = counts.shape[1] - 1
        nodes, weights = hermgauss(points)
        nodes = np.sqrt(2) * nodes
        weights = weights / np.sqrt(np.pi)
        if coupled:
            nodes = np.stack(np.meshgrid(nodes, nodes, indexing="ij"), axis=-1).reshape(-1, 2)
            weights = np.outer(weights, weights).ravel()
        log_weights = np.log(weights)
        columns = lexical.shape[1]
        mean_columns = columns * (2 if coupled else 1)
        intercept_end = mean_columns + len(BASE_EMISSIONS)
        slope_end = intercept_end + len(SLOPE_INDEX)
        offset_end = slope_end + 2 + books
        initial_slopes = [(-0.5 if bound == (None, 0) else 0.5) for bound in SLOPE_BOUNDS.values()]
        initial = np.r_[
            np.zeros(intercept_end),
            initial_slopes,
            [0.0, 0.0],  # shift and decay of the repeat readouts
            np.zeros(books),  # book offsets
            [0.5] if coupled else [],
        ]
        bounds = (
            [(None, None)] * intercept_end
            + list(SLOPE_BOUNDS.values())
            + [(None, None)] * (2 + books)
            + ([(-2.65, 2.65)] if coupled else [])
        )

        def model_at(parameters: np.ndarray) -> StrengthModel:
            shift, decay = parameters[slope_end : slope_end + 2]
            intercepts = np.zeros(len(EMISSIONS))
            intercepts[BASE_EMISSIONS] = parameters[mean_columns:intercept_end]
            intercepts[REPEAT_TAP] = intercepts[FIRST_TAP]
            intercepts[REPEAT_NO_TAP] = intercepts[FIRST_NO_TAP] + shift * LOG_APPEARANCE
            slopes = np.zeros(len(EMISSIONS))
            slopes[SLOPE_INDEX] = parameters[intercept_end:slope_end]
            slopes[REPEAT_NO_TAP] = slopes[FIRST_NO_TAP] * np.exp(decay * LOG_APPEARANCE)
            return cls(
                parameters[:mean_columns].reshape(columns, -1),
                intercepts,
                slopes,
                parameters[slope_end + 2 : offset_end].copy(),
                float(parameters[-1]) if coupled else None,
                nodes,
                log_weights,
            )

        def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
            model = model_at(parameters)
            strengths = model._strengths(lexical)
            log_emissions, posterior, totals = model._posterior(strengths, counts)

            # (words, nodes, slots, emissions): d log-likelihood / d logit, posterior-weighted
            score_gradient = np.broadcast_to(counts[:, None], log_emissions.shape).copy()
            for indices in GROUP_SLICES:
                group_counts = counts[:, :, indices].sum(axis=2)
                score_gradient[..., indices] -= group_counts[:, None, :, None] * np.exp(
                    log_emissions[..., indices]
                )
            score_gradient *= posterior[:, :, None, None]
            by_emission = score_gradient.sum(axis=2)  # every slot shares intercepts and slopes

            channel_gradients = []
            for channel in range(2 if coupled else 1):
                mask = EMISSION_CHANNEL == channel if coupled else slice(None)
                channel_gradients.append(by_emission[..., mask] @ model.slopes[mask])
            mean_gradients = np.stack(
                [gradient.sum(axis=1) for gradient in channel_gradients], axis=1
            )
            lexical_gradient = lexical.T @ mean_gradients
            intercept_gradient = by_emission.sum(axis=(0, 1))
            slope_gradient = np.einsum(
                "wne,wne->e", by_emission, strengths[..., model._emission_dimensions()]
            )
            offset_gradient = score_gradient[:, :, 1:, NO_TAP].sum(axis=(0, 1, 3))
            # Chain rule through model_at: a first-appearance parameter also moves every repeat.
            base_intercept_gradient = intercept_gradient.copy()
            base_intercept_gradient[FIRST_TAP] += intercept_gradient[REPEAT_TAP].sum()
            base_intercept_gradient[FIRST_NO_TAP] += intercept_gradient[REPEAT_NO_TAP].sum()
            decay = parameters[slope_end + 1]
            scale = np.exp(decay * LOG_APPEARANCE)  # slope_k / slope_1
            repeat_slope_gradient = slope_gradient[REPEAT_NO_TAP]
            base_slope_gradient = slope_gradient.copy()
            base_slope_gradient[FIRST_NO_TAP] += repeat_slope_gradient @ scale
            gradient = np.r_[
                lexical_gradient.ravel(),
                base_intercept_gradient[BASE_EMISSIONS],
                base_slope_gradient[SLOPE_INDEX],
                intercept_gradient[REPEAT_NO_TAP] @ LOG_APPEARANCE,
                repeat_slope_gradient @ (model.slopes[FIRST_NO_TAP] * scale * LOG_APPEARANCE),
                offset_gradient,
            ]
            if coupled:
                correlation = np.tanh(parameters[-1])
                residual = np.sqrt(1 - correlation**2)
                derivative = residual**2 * nodes[:, 0] - correlation * residual * nodes[:, 1]
                gradient = np.r_[gradient, (channel_gradients[1] @ derivative).sum()]
            return (
                -totals.sum() + 0.5 * REGULARIZATION * (parameters @ parameters),
                -gradient + REGULARIZATION * parameters,
            )

        fit = minimize(objective, initial, jac=True, bounds=bounds, method="L-BFGS-B")
        if not fit.success:
            raise RuntimeError(f"strength model fit failed: {fit.message}")
        return model_at(fit.x)

    def _strengths(self, lexical: np.ndarray) -> np.ndarray:
        means = lexical @ self.coefficients
        if self.correlation_parameter is None:
            return means[:, None, :] + self.nodes[None, :, None]
        correlation = np.tanh(self.correlation_parameter)
        reading, residual = self.nodes.T
        quiz = correlation * reading + np.sqrt(1 - correlation**2) * residual
        return means[:, None, :] + np.column_stack((reading, quiz))

    def _emission_dimensions(self) -> np.ndarray:
        if self.correlation_parameter is None:
            return np.zeros(len(EMISSIONS), dtype=int)
        return EMISSION_CHANNEL

    def _slot_intercepts(self) -> np.ndarray:
        """(slots, emissions): the intercepts with each slot's book offset on its no-tap logits."""
        intercepts = np.tile(self.intercepts, (len(self.offsets) + 1, 1))
        intercepts[1:, NO_TAP] += self.offsets[:, None]
        return intercepts

    def _posterior(
        self, strengths: np.ndarray, counts: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Log emission probabilities (words, nodes, slots, emissions), the posterior over
        nodes and each word's log marginal likelihood."""
        slopes = self.slopes * strengths[..., self._emission_dimensions()]
        log_emissions = _log_probabilities(slopes[:, :, None, :] + self._slot_intercepts())
        log_scores = self.log_weights + np.einsum("wse,wnse->wn", counts, log_emissions)
        totals = logsumexp(log_scores, axis=1)
        return log_emissions, np.exp(log_scores - totals[:, None]), totals

    def predict(
        self,
        lexical: np.ndarray,
        counts: np.ndarray,
        channel: np.ndarray,
        group: np.ndarray,
        slot: np.ndarray | None = None,
    ) -> np.ndarray:
        """Average the channel's probability over the word's strength posterior. For reading
        rows, `group` is the index in READING_GROUPS of the readout to use and `slot` the book
        slot whose offset applies (default 0: no offset)."""
        emissions, posterior, _ = self._posterior(self._strengths(lexical), counts)
        rows = np.arange(len(channel))
        slot = np.zeros(len(channel), dtype=int) if slot is None else np.asarray(slot)
        read = emissions[rows, :, slot, READ_SUCCESS[group]]
        quiz = emissions[:, :, 0, QUIZ_FIRST] + emissions[:, :, 0, QUIZ_MATCH]
        log_success = np.where(channel[:, None] == 0, read, quiz)
        return np.einsum("wn,wn->w", posterior, np.exp(log_success))

    def quiz_readout(self, lexical: np.ndarray, counts: np.ndarray) -> Readout:
        """Recall probability, its posterior variance, and the probability of a Know response."""
        emissions, posterior, _ = self._posterior(self._strengths(lexical), counts)
        know = np.exp(emissions[:, :, 0, QUIZ_FIRST])
        recall = know * np.exp(emissions[:, :, 0, QUIZ_MATCH])
        mean = np.einsum("wn,wn->w", posterior, recall)
        variance = np.einsum("wn,wn->w", posterior, (recall - mean[:, None]) ** 2)
        return Readout(mean, variance, np.einsum("wn,wn->w", posterior, know))
