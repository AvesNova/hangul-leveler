"""Gaussian word strengths and categorical readouts, integrated by quadrature.

Evidence is counted per slot: slot 0 holds evidence with no book (quiz answers), and slot b >= 1
the reading outcomes in book b. A book has its own tap-rate offset delta_b, added to every no-tap
logit of its reading outcomes:

    logit P(no tap | strength s, book b) = intercept + delta_b + slope * s

so word strengths are learned from every book while each book keeps its own readiness to tap
(its text, genre, the reader's practice when reading it). The offsets share the ridge penalty
of every other parameter: a N(0, 1 / REGULARIZATION) prior.

This is the static (constant-learner) model: every reading outcome is one draw of the same
readout. What repeats ahead of a forecast's present do is the repeat curve (repeat_curve.py),
fitted apart and applied at prediction.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize
from scipy.special import logsumexp

from leveler.learner.class_model import Readout
from leveler.learner.comparison_models import GROUP_SLICES, REGULARIZATION, _log_probabilities
from leveler.learner.event_replay import EMISSION_INDEX, EMISSIONS, READING_GROUP
from leveler.learner.repeat_curve import ReadingTerms, RepeatCurve, no_tap_probability

# Each conditional group has a reference slope of zero. For the first response, the
# low-strength options may decrease and Know may increase, allowing Familiar a middle peak.
SLOPE_BOUNDS = {
    (READING_GROUP, "no_tap"): (0, None),
    ("first", "know"): (0, None),
    ("first", "new"): (None, 0),
    ("after_know", "match"): (0, None),
    ("after_familiar", "recognized"): (None, None),
    ("after_new", "recognized"): (None, None),
}
SLOPE_INDEX = [EMISSION_INDEX[key] for key in SLOPE_BOUNDS]
EMISSION_CHANNEL = np.array([int(group != READING_GROUP) for group, _ in EMISSIONS])
CONTINUOUS_POINTS = 17
READ_TAP = EMISSION_INDEX[READING_GROUP, "tap"]
READ_NO_TAP = EMISSION_INDEX[READING_GROUP, "no_tap"]
QUIZ_FIRST = EMISSION_INDEX["first", "know"]
QUIZ_MATCH = EMISSION_INDEX["after_know", "match"]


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

    def parameters(
        self, books: Sequence[str], fitted_books: Sequence[str], columns: int
    ) -> np.ndarray | None:
        """This fit as the starting point of a fit on newer evidence (a warm start): the same
        layout as `fit` uses, each book's offset moved to its slot in `books` (a new book starts
        at 0). None when the lexical design changed shape or the model is coupled."""
        if self.correlation_parameter is not None or self.coefficients.shape != (columns, 1):
            return None
        offsets = dict(zip(fitted_books, self.offsets, strict=True))
        return np.r_[
            self.coefficients.ravel(),
            self.intercepts,
            self.slopes[SLOPE_INDEX],
            [offsets.get(book, 0.0) for book in books],
        ]

    @classmethod
    def fit(
        cls,
        lexical: np.ndarray,
        counts: np.ndarray,
        points: int,
        *,
        coupled: bool = False,
        initial: np.ndarray | None = None,
    ) -> StrengthModel:
        """Fit the marginal likelihood of each word's earlier observations. `counts` is
        (words, slots, emissions): slot 0 has no offset, every later slot is one book.
        `initial` (see `parameters`) warm-starts the search; the optimum does not depend on it."""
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
        intercept_end = mean_columns + len(EMISSIONS)
        slope_end = intercept_end + len(SLOPE_INDEX)
        offset_end = slope_end + books
        initial_slopes = [(-0.5 if bound == (None, 0) else 0.5) for bound in SLOPE_BOUNDS.values()]
        if initial is None or initial.shape != (offset_end,) or coupled:
            initial = np.r_[
                np.zeros(intercept_end),
                initial_slopes,
                np.zeros(books),  # book offsets
                [0.5] if coupled else [],
            ]
        bounds = (
            [(None, None)] * intercept_end
            + list(SLOPE_BOUNDS.values())
            + [(None, None)] * books
            + ([(-2.65, 2.65)] if coupled else [])
        )
        # a warm start must lie inside the slope bounds
        initial = np.clip(
            initial,
            [-np.inf if low is None else low for low, _ in bounds],
            [np.inf if high is None else high for _, high in bounds],
        )

        def model_at(parameters: np.ndarray) -> StrengthModel:
            slopes = np.zeros(len(EMISSIONS))
            slopes[SLOPE_INDEX] = parameters[intercept_end:slope_end]
            return cls(
                parameters[:mean_columns].reshape(columns, -1),
                parameters[mean_columns:intercept_end].copy(),
                slopes,
                parameters[slope_end:offset_end].copy(),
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
            offset_gradient = score_gradient[:, :, 1:, READ_NO_TAP].sum(axis=(0, 1))
            gradient = np.r_[
                lexical_gradient.ravel(),
                intercept_gradient,
                slope_gradient[SLOPE_INDEX],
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
        """(slots, emissions): the intercepts with each slot's book offset on its no-tap logit."""
        intercepts = np.tile(self.intercepts, (len(self.offsets) + 1, 1))
        intercepts[1:, READ_NO_TAP] += self.offsets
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

    def reading_terms(
        self, lexical: np.ndarray, counts: np.ndarray, slot: np.ndarray | None = None
    ) -> ReadingTerms:
        """The no-tap readout of each row in its book slot (default 0: no offset), for the
        repeat curve: P(no tap) = sigmoid(base + slope * s) averaged over the posterior of s."""
        _, posterior, _ = self._posterior(self._strengths(lexical), counts)
        slot = np.zeros(len(lexical), dtype=int) if slot is None else np.asarray(slot)
        offsets = np.r_[0.0, self.offsets][slot]
        rows = len(lexical)
        return ReadingTerms(
            posterior,
            self._strengths(lexical)[..., 0],
            self.intercepts[READ_NO_TAP] - self.intercepts[READ_TAP] + offsets,
            np.full(rows, self.slopes[READ_NO_TAP]),
        )

    def predict(
        self,
        lexical: np.ndarray,
        counts: np.ndarray,
        channel: np.ndarray,
        slot: np.ndarray | None = None,
        repeats: np.ndarray | None = None,
        curve: RepeatCurve | None = None,
    ) -> np.ndarray:
        """Average the channel's success probability over the word's strength posterior. For
        reading rows (channel 0): no tap in book slot `slot` (default 0: no offset) at repeat
        count `repeats` (default 0: the static readout) along `curve`; quiz rows: recall."""
        emissions, posterior, _ = self._posterior(self._strengths(lexical), counts)
        rows = len(channel)
        quiz = np.einsum(
            "wn,wn->w",
            posterior,
            np.exp(emissions[:, :, 0, QUIZ_FIRST] + emissions[:, :, 0, QUIZ_MATCH]),
        )
        read = no_tap_probability(
            self.reading_terms(lexical, counts, slot),
            np.zeros(rows) if repeats is None else repeats,
            curve or RepeatCurve(),
        )
        return np.where(np.asarray(channel) == 0, read, quiz)

    def quiz_readout(self, lexical: np.ndarray, counts: np.ndarray) -> Readout:
        """Recall probability, its posterior variance, and the probability of a Know response."""
        emissions, posterior, _ = self._posterior(self._strengths(lexical), counts)
        know = np.exp(emissions[:, :, 0, QUIZ_FIRST])
        recall = know * np.exp(emissions[:, :, 0, QUIZ_MATCH])
        mean = np.einsum("wn,wn->w", posterior, recall)
        variance = np.einsum("wn,wn->w", posterior, (recall - mean[:, None]) ** 2)
        return Readout(mean, variance, np.einsum("wn,wn->w", posterior, know))
