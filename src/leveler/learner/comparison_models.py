"""Direct and categorical spatial candidates for the chronological evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from leveler.learner.event_replay import (
    EMISSION_INDEX,
    EMISSIONS,
    GROUPS,
    READING_GROUPS,
)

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
class ClassModel:
    """A lexical prior over shared categorical response profiles."""

    coefficients: np.ndarray
    log_probabilities: np.ndarray

    @classmethod
    def fit(cls, lexical: np.ndarray, counts: np.ndarray, classes: int) -> ClassModel:
        design = np.column_stack((np.ones(len(lexical)), lexical))
        columns = design.shape[1]
        prior_size = columns * (classes - 1)
        initial = np.zeros((classes, len(EMISSIONS)))
        # Break label symmetry using the expected ordering of the two binary targets.
        for group, response in (
            *((group, "no_tap") for group in READING_GROUPS),
            ("first", "know"),
            ("after_know", "match"),
        ):
            initial[:, EMISSION_INDEX[group, response]] = np.linspace(-1, 1, classes)
        if classes == 3:
            initial[1, EMISSION_INDEX["first", "familiar"]] = 1

        def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
            coefficients = parameters[:prior_size].reshape(columns, classes - 1)
            emissions = parameters[prior_size:].reshape(classes, -1)
            log_probabilities = _log_probabilities(emissions)
            log_prior = _log_prior(design @ coefficients)
            scores = log_prior + counts @ log_probabilities.T
            row_totals = logsumexp(scores, axis=1)
            posterior = np.exp(scores - row_totals[:, None])
            lexical_gradient = design.T @ (np.exp(log_prior[:, 1:]) - posterior[:, 1:])
            expected = posterior.T @ counts
            emission_gradient = -expected.copy()
            for indices in GROUP_SLICES:
                totals = expected[:, indices].sum(axis=1)
                emission_gradient[:, indices] += totals[:, None] * np.exp(
                    log_probabilities[:, indices]
                )
            gradient = np.concatenate((lexical_gradient.ravel(), emission_gradient.ravel()))
            return (
                -row_totals.sum() + 0.5 * REGULARIZATION * (parameters @ parameters),
                gradient + REGULARIZATION * parameters,
            )

        fit = minimize(
            objective,
            np.concatenate((np.zeros(prior_size), initial.ravel())),
            jac=True,
            method="L-BFGS-B",
        )
        if not fit.success:
            raise RuntimeError(f"{classes}-class fit failed: {fit.message}")
        return cls(
            fit.x[:prior_size].reshape(columns, classes - 1),
            _log_probabilities(fit.x[prior_size:].reshape(classes, -1)),
        )

    def predict(
        self, lexical: np.ndarray, counts: np.ndarray, channel: np.ndarray, group: np.ndarray
    ) -> np.ndarray:
        logits = self.coefficients[0] + lexical @ self.coefficients[1:]
        scores = _log_prior(logits) + counts @ self.log_probabilities.T
        posterior = np.exp(scores - logsumexp(scores, axis=1)[:, None])
        reads = [self.log_probabilities[:, EMISSION_INDEX[g, "no_tap"]] for g in READING_GROUPS]
        quiz = (
            self.log_probabilities[:, EMISSION_INDEX["first", "know"]]
            + self.log_probabilities[:, EMISSION_INDEX["after_know", "match"]]
        )
        options = np.exp(np.array([quiz, *reads]))  # rows: quiz, then each reading group
        return np.einsum("ij,ij->i", posterior, options[np.where(channel == 1, 0, 1 + group)])


def _log_prior(logits: np.ndarray) -> np.ndarray:
    logits = np.column_stack((np.zeros(len(logits)), logits))
    return logits - logsumexp(logits, axis=1, keepdims=True)


def _log_probabilities(emissions: np.ndarray) -> np.ndarray:
    log_probabilities = np.empty_like(emissions)
    for indices in GROUP_SLICES:
        group = emissions[..., indices]
        log_probabilities[..., indices] = group - logsumexp(group, axis=-1, keepdims=True)
    return log_probabilities
