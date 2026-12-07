"""First two spatial candidates for the chronological evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from leveler.learner.event_replay import EMISSION_INDEX, EMISSIONS, GROUPS

REGULARIZATION = 2.0
GROUP_SLICES = tuple(
    np.array([EMISSION_INDEX[group, value] for value in values]) for group, values in GROUPS.items()
)


@dataclass(frozen=True)
class DirectPredictors:
    """Two regularized logistic heads with partial pooling on lexical coefficients."""

    coefficients: np.ndarray
    lexical_columns: int

    @classmethod
    def fit(
        cls, lexical: np.ndarray, history: np.ndarray, channel: np.ndarray, results: np.ndarray
    ) -> DirectPredictors:
        lexical_columns, history_columns = lexical.shape[1], history.shape[1]
        design = np.column_stack(
            (
                lexical,
                (channel == 0)[:, None]
                * np.column_stack((np.ones(len(channel)), lexical, history)),
                (channel == 1)[:, None]
                * np.column_stack((np.ones(len(channel)), lexical, history)),
            )
        )
        penalty = np.full(design.shape[1], REGULARIZATION)
        head_columns = 1 + lexical_columns + history_columns
        for start in (lexical_columns, lexical_columns + head_columns):
            penalty[start] = 0.1
            penalty[start + 1 : start + 1 + lexical_columns] *= 2

        def objective(coefficients: np.ndarray) -> tuple[float, np.ndarray]:
            logits = design @ coefficients
            loss = np.logaddexp(0, logits).sum() - results @ logits
            gradient = design.T @ (expit(logits) - results)
            return loss + 0.5 * (penalty * coefficients) @ coefficients, (
                gradient + penalty * coefficients
            )

        fit = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
        if not fit.success:
            raise RuntimeError(f"direct predictor fit failed: {fit.message}")
        return cls(fit.x, lexical_columns)

    def predict(self, lexical: np.ndarray, history: np.ndarray, channel: np.ndarray) -> np.ndarray:
        shared = self.coefficients[: self.lexical_columns]
        heads = self.coefficients[self.lexical_columns :].reshape(2, -1)
        inputs = np.column_stack((np.ones(len(channel)), lexical, history))
        return expit(lexical @ shared + np.einsum("ij,ij->i", inputs, heads[channel]))


@dataclass(frozen=True)
class TwoClassModel:
    """One lexical prior and two shared categorical response profiles."""

    coefficients: np.ndarray
    log_probabilities: np.ndarray

    @classmethod
    def fit(cls, lexical: np.ndarray, counts: np.ndarray) -> TwoClassModel:
        design = np.column_stack((np.ones(len(lexical)), lexical))
        columns = design.shape[1]
        initial = np.zeros((2, len(EMISSIONS)))
        # Break label symmetry using the expected ordering of the two binary targets.
        for group, response in (("reading", "no_tap"), ("first", "know"), ("match", "match")):
            initial[:, EMISSION_INDEX[group, response]] = (-1, 1)

        def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
            coefficients = parameters[:columns]
            emissions = parameters[columns:].reshape(2, -1)
            log_probabilities = _log_probabilities(emissions)
            logits = design @ coefficients
            scores = _log_prior(logits) + counts @ log_probabilities.T
            row_totals = logsumexp(scores, axis=1)
            posterior = np.exp(scores - row_totals[:, None])
            lexical_gradient = design.T @ (expit(logits) - posterior[:, 1])
            expected = posterior.T @ counts
            emission_gradient = -expected.copy()
            for indices in GROUP_SLICES:
                totals = expected[:, indices].sum(axis=1)
                emission_gradient[:, indices] += totals[:, None] * np.exp(
                    log_probabilities[:, indices]
                )
            gradient = np.concatenate((lexical_gradient, emission_gradient.ravel()))
            return (
                -row_totals.sum() + 0.5 * REGULARIZATION * (parameters @ parameters),
                gradient + REGULARIZATION * parameters,
            )

        fit = minimize(
            objective,
            np.concatenate((np.zeros(columns), initial.ravel())),
            jac=True,
            method="L-BFGS-B",
        )
        if not fit.success:
            raise RuntimeError(f"two-class fit failed: {fit.message}")
        return cls(fit.x[:columns], _log_probabilities(fit.x[columns:].reshape(2, -1)))

    def predict(self, lexical: np.ndarray, counts: np.ndarray, channel: np.ndarray) -> np.ndarray:
        logits = self.coefficients[0] + lexical @ self.coefficients[1:]
        scores = _log_prior(logits) + counts @ self.log_probabilities.T
        posterior = np.exp(scores - logsumexp(scores, axis=1)[:, None])
        read = self.log_probabilities[:, EMISSION_INDEX["reading", "no_tap"]]
        quiz = (
            self.log_probabilities[:, EMISSION_INDEX["first", "know"]]
            + self.log_probabilities[:, EMISSION_INDEX["match", "match"]]
        )
        return np.einsum("ij,ij->i", posterior, np.exp(np.array([read, quiz])[channel]))


def _log_prior(logits: np.ndarray) -> np.ndarray:
    return np.column_stack((-np.logaddexp(0, logits), -np.logaddexp(0, -logits)))


def _log_probabilities(emissions: np.ndarray) -> np.ndarray:
    log_probabilities = np.empty_like(emissions)
    for indices in GROUP_SLICES:
        group = emissions[:, indices]
        log_probabilities[:, indices] = group - logsumexp(group, axis=1, keepdims=True)
    return log_probabilities
