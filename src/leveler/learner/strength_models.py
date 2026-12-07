"""Gaussian word strengths and categorical readouts, integrated by quadrature."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize
from scipy.special import logsumexp

from leveler.learner.class_model import Readout
from leveler.learner.comparison_models import GROUP_SLICES, REGULARIZATION, _log_probabilities
from leveler.learner.event_replay import EMISSION_INDEX, EMISSIONS

# Each conditional group has a reference slope of zero. For the first response, the
# low-strength options may decrease and Know may increase, allowing Familiar a middle peak.
SLOPE_BOUNDS = {
    ("reading", "no_tap"): (0, None),
    ("first", "know"): (0, None),
    ("first", "dont_know"): (None, 0),
    ("first", "looks_made_up"): (None, 0),
    ("match", "match"): (0, None),
    ("familiar", "recognized"): (None, None),
    ("new", "recognized"): (None, None),
    ("choice", "correct"): (None, None),
}
SLOPE_INDEX = [EMISSION_INDEX[key] for key in SLOPE_BOUNDS]
EMISSION_CHANNEL = np.array([int(group != "reading") for group, _ in EMISSIONS])
CONTINUOUS_POINTS = 17
READ_SUCCESS = EMISSION_INDEX["reading", "no_tap"]
QUIZ_FIRST = EMISSION_INDEX["first", "know"]
QUIZ_MATCH = EMISSION_INDEX["match", "match"]


@dataclass(frozen=True)
class StrengthModel:
    """Shared scalar strength or a bivariate reading and recall strength."""

    coefficients: np.ndarray
    intercepts: np.ndarray
    slopes: np.ndarray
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
        """Fit the marginal likelihood of each word's earlier observations."""
        counts = np.asarray(counts, dtype=float)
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
        initial_slopes = [(-0.5 if bound == (None, 0) else 0.5) for bound in SLOPE_BOUNDS.values()]
        initial = np.r_[np.zeros(intercept_end), initial_slopes, [0.5] if coupled else []]
        bounds = (
            [(None, None)] * intercept_end
            + list(SLOPE_BOUNDS.values())
            + ([(-2.65, 2.65)] if coupled else [])
        )

        def model_at(parameters: np.ndarray) -> StrengthModel:
            slopes = np.zeros(len(EMISSIONS))
            slopes[SLOPE_INDEX] = parameters[intercept_end : intercept_end + len(SLOPE_INDEX)]
            return cls(
                parameters[:mean_columns].reshape(columns, -1),
                parameters[mean_columns:intercept_end],
                slopes,
                float(parameters[-1]) if coupled else None,
                nodes,
                log_weights,
            )

        def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
            model = model_at(parameters)
            strengths = model._strengths(lexical)
            log_emissions, posterior, totals = model._posterior(strengths, counts)

            score_gradient = np.broadcast_to(counts[:, None, :], log_emissions.shape).copy()
            for indices in GROUP_SLICES:
                group_counts = counts[:, indices].sum(axis=1)
                score_gradient[..., indices] -= group_counts[:, None, None] * np.exp(
                    log_emissions[..., indices]
                )
            score_gradient *= posterior[:, :, None]

            channel_gradients = []
            for channel in range(2 if coupled else 1):
                mask = EMISSION_CHANNEL == channel if coupled else slice(None)
                channel_gradients.append(score_gradient[..., mask] @ model.slopes[mask])
            mean_gradients = np.stack(
                [gradient.sum(axis=1) for gradient in channel_gradients], axis=1
            )
            lexical_gradient = lexical.T @ mean_gradients
            intercept_gradient = score_gradient.sum(axis=(0, 1))
            slope_gradient = np.einsum(
                "wne,wne->e", score_gradient, strengths[..., model._emission_dimensions()]
            )
            gradient = np.r_[
                lexical_gradient.ravel(), intercept_gradient, slope_gradient[SLOPE_INDEX]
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

    def _posterior(
        self, strengths: np.ndarray, counts: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        logits = self.intercepts + self.slopes * strengths[..., self._emission_dimensions()]
        log_emissions = _log_probabilities(logits)
        log_scores = self.log_weights + np.einsum("we,wne->wn", counts, log_emissions)
        totals = logsumexp(log_scores, axis=1)
        return log_emissions, np.exp(log_scores - totals[:, None]), totals

    def predict(self, lexical: np.ndarray, counts: np.ndarray, channel: np.ndarray) -> np.ndarray:
        """Average the channel's probability over the word's strength posterior."""
        emissions, posterior, _ = self._posterior(self._strengths(lexical), counts)
        read = emissions[..., READ_SUCCESS]
        quiz = emissions[..., QUIZ_FIRST] + emissions[..., QUIZ_MATCH]
        log_success = np.where(channel[:, None] == 0, read, quiz)
        return np.einsum("wn,wn->w", posterior, np.exp(log_success))

    def quiz_readout(self, lexical: np.ndarray, counts: np.ndarray) -> Readout:
        """Recall probability, its posterior variance, and the probability of a Know response."""
        emissions, posterior, _ = self._posterior(self._strengths(lexical), counts)
        know = np.exp(emissions[..., QUIZ_FIRST])
        recall = know * np.exp(emissions[..., QUIZ_MATCH])
        mean = np.einsum("wn,wn->w", posterior, recall)
        variance = np.einsum("wn,wn->w", posterior, (recall - mean[:, None]) ** 2)
        return Readout(mean, variance, np.einsum("wn,wn->w", posterior, know))
