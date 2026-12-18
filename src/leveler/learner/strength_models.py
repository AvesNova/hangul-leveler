"""Gaussian word strengths and categorical readouts, integrated by quadrature.

Evidence is counted per slot: slot 0 holds evidence with no book (quiz answers), and slot b >= 1
the reading outcomes in book b. A reading outcome is ordered (ordered_readout.py): a tap, a
check or no tap, read off one scale eta with two thresholds c_low < c_high. A book has its own
tap-rate offset delta_b on that scale:

    eta = delta_b + slope * s
    logit P(no tap | strength s, book b)         = eta - c_high
    logit P(check or no tap | strength s, book b) = eta - c_low

so word strengths are learned from every book while each book keeps its own readiness to tap
(its text, genre, the reader's practice when reading it). The offsets share the ridge penalty
of every other parameter: a N(0, 1 / REGULARIZATION) prior.

The reading group's three intercept slots hold the thresholds: the no-tap slot is -c_high, the
check slot a raw width r with c_high - c_low = log(1 + exp(r)) > 0, the tap slot is unused (0).
The quiz groups are free categorical (softmax) readouts. Quiz answers given on three buttons
and on four (observations.py) are separate groups on the one strength scale: nothing ties a
category of one scale to a category of the other, and a scale with no answers yet keeps its
parameters at the ridge prior's zero and moves nothing else. Recall (`predict`'s quiz channel,
`quiz_readout`) is the three-button readout, Know then Match: the answers that pin it down are
on that scale.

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
from scipy.special import expit, logsumexp

from leveler.learner.class_model import Readout
from leveler.learner.comparison_models import GROUP_SLICES, REGULARIZATION
from leveler.learner.event_replay import (
    EMISSION_INDEX,
    EMISSIONS,
    FOUR_BUTTON_FIRST_GROUP,
    GROUPS,
    READING_GROUP,
    second_tap_group,
)
from leveler.learner.ordered_readout import (
    NO_TAP_INDEX,
    ordered_log_probabilities,
    ordered_logit_gradients,
)
from leveler.learner.repeat_curve import ReadingTerms, RepeatCurve, outcome_probabilities

# Each conditional group has a reference slope of zero. For the first response, the
# low-strength options may decrease and Know may increase, allowing Familiar a middle peak.
# The four-button groups follow the same pattern: Familiar is the first tap's reference,
# Unknown may only fall with strength, Guess and Known only rise; the second tap's Known may
# only rise after a first tap that claimed a meaning (Guess, Known) and is free after one that
# did not (as Recognized is).
SLOPE_BOUNDS = {
    (READING_GROUP, "no_tap"): (0, None),
    ("first", "know"): (0, None),
    ("first", "new"): (None, 0),
    ("after_know", "match"): (0, None),
    ("after_familiar", "recognized"): (None, None),
    ("after_new", "recognized"): (None, None),
    (FOUR_BUTTON_FIRST_GROUP, "unknown"): (None, 0),
    (FOUR_BUTTON_FIRST_GROUP, "guess"): (0, None),
    (FOUR_BUTTON_FIRST_GROUP, "known"): (0, None),
    (second_tap_group("unknown"), "known"): (None, None),
    (second_tap_group("familiar"), "known"): (None, None),
    (second_tap_group("guess"), "known"): (0, None),
    (second_tap_group("known"), "known"): (0, None),
}
SLOPE_INDEX = [EMISSION_INDEX[key] for key in SLOPE_BOUNDS]
EMISSION_CHANNEL = np.array([int(group != READING_GROUP) for group, _ in EMISSIONS])
CONTINUOUS_POINTS = 17
READ_TAP = EMISSION_INDEX[READING_GROUP, "tap"]
READ_CHECK = EMISSION_INDEX[READING_GROUP, "check"]
READ_NO_TAP = EMISSION_INDEX[READING_GROUP, "no_tap"]
READING_SLICE = np.array([READ_TAP, READ_CHECK, READ_NO_TAP])
QUIZ_GROUP_SLICES = tuple(indices for indices in GROUP_SLICES if READ_TAP not in indices)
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
        # A slope starts half a unit into the side its bound allows. A group with no evidence
        # has no likelihood term, only the ridge penalty: it starts at that penalty's optimum,
        # 0, stays there, and so leaves the search over every other parameter as it was.
        answered = counts.sum(axis=(0, 1)) > 0
        initial_slopes = [
            0.0
            if not any(answered[EMISSION_INDEX[group, value]] for value in GROUPS[group])
            else -0.5
            if bound == (None, 0)
            else 0.5
            for (group, _), bound in SLOPE_BOUNDS.items()
        ]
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
            for indices in QUIZ_GROUP_SLICES:
                group_counts = counts[:, :, indices].sum(axis=2)
                score_gradient[..., indices] -= group_counts[:, None, :, None] * np.exp(
                    log_emissions[..., indices]
                )
            # the ordered reading group: its no-tap slot carries the gradient by the no-tap
            # logit, its check slot the gradient by the raw check width, its tap slot nothing
            by_logit, by_width = ordered_logit_gradients(
                model._no_tap_logits(strengths), model.check_width
            )
            reading_counts = counts[:, None, :, READING_SLICE]
            score_gradient[..., READ_TAP] = 0.0
            score_gradient[..., READ_CHECK] = (reading_counts * by_width).sum(axis=-1) * expit(
                model.intercepts[READ_CHECK]
            )
            score_gradient[..., READ_NO_TAP] = (reading_counts * by_logit).sum(axis=-1)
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

    @property
    def check_width(self) -> float:
        """c_high - c_low > 0: how far the check outcome reaches below the no-tap threshold."""
        return float(np.logaddexp(0.0, self.intercepts[READ_CHECK]))

    @property
    def reading_thresholds(self) -> tuple[float, float]:
        """(c_low, c_high) on the reading scale eta = book offset + slope * strength: a tap
        below c_low, no tap above c_high, a check between."""
        high = -float(self.intercepts[READ_NO_TAP])
        return high - self.check_width, high

    def _no_tap_logits(self, strengths: np.ndarray) -> np.ndarray:
        """(words, nodes, slots): the no-tap logit at each strength node in each slot."""
        dimension = self._emission_dimensions()[READ_NO_TAP]
        slot_base = self.intercepts[READ_NO_TAP] + np.r_[0.0, self.offsets]
        return self.slopes[READ_NO_TAP] * strengths[..., dimension, None] + slot_base

    def _log_emissions(self, strengths: np.ndarray) -> np.ndarray:
        """(words, nodes, slots, emissions): softmax within each quiz group, the ordered
        readout for the reading group."""
        logits = self.slopes * strengths[..., self._emission_dimensions()] + self.intercepts
        slots = len(self.offsets) + 1
        logits = np.broadcast_to(logits[:, :, None, :], (*logits.shape[:2], slots, len(EMISSIONS)))
        log_emissions = np.empty(logits.shape)
        for indices in QUIZ_GROUP_SLICES:
            group = logits[..., indices]
            log_emissions[..., indices] = group - logsumexp(group, axis=-1, keepdims=True)
        log_emissions[..., READING_SLICE] = ordered_log_probabilities(
            self._no_tap_logits(strengths), self.check_width
        )
        return log_emissions

    def _posterior(
        self, strengths: np.ndarray, counts: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Log emission probabilities (words, nodes, slots, emissions), the posterior over
        nodes and each word's log marginal likelihood."""
        log_emissions = self._log_emissions(strengths)
        log_scores = self.log_weights + np.einsum("wse,wnse->wn", counts, log_emissions)
        totals = logsumexp(log_scores, axis=1)
        return log_emissions, np.exp(log_scores - totals[:, None]), totals

    def reading_terms(
        self, lexical: np.ndarray, counts: np.ndarray, slot: np.ndarray | None = None
    ) -> ReadingTerms:
        """The ordered reading readout of each row in its book slot (default 0: no offset), for
        the repeat curve: P(no tap) = sigmoid(base + slope * s) and P(check or no tap) =
        sigmoid(base + check_width + slope * s), averaged over the posterior of s."""
        _, posterior, _ = self._posterior(self._strengths(lexical), counts)
        slot = np.zeros(len(lexical), dtype=int) if slot is None else np.asarray(slot)
        offsets = np.r_[0.0, self.offsets][slot]
        rows = len(lexical)
        return ReadingTerms(
            posterior,
            self._strengths(lexical)[..., 0],
            self.intercepts[READ_NO_TAP] + offsets,
            np.full(rows, self.slopes[READ_NO_TAP]),
            np.full(rows, self.check_width),
        )

    def reading_outcomes(
        self,
        lexical: np.ndarray,
        counts: np.ndarray,
        slot: np.ndarray | None = None,
        repeats: np.ndarray | None = None,
        curve: RepeatCurve | None = None,
    ) -> np.ndarray:
        """(rows, 3): P(tap), P(check), P(no tap) of each row in book slot `slot` (default 0:
        no offset) at repeat count `repeats` (default 0: the static readout) along `curve`,
        averaged over the word's strength posterior."""
        return outcome_probabilities(
            self.reading_terms(lexical, counts, slot),
            np.zeros(len(lexical)) if repeats is None else repeats,
            curve or RepeatCurve(),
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
        reading rows (channel 0): no tap (the gloss stays closed; see `reading_outcomes`);
        quiz rows: recall."""
        emissions, posterior, _ = self._posterior(self._strengths(lexical), counts)
        quiz = np.einsum(
            "wn,wn->w",
            posterior,
            np.exp(emissions[:, :, 0, QUIZ_FIRST] + emissions[:, :, 0, QUIZ_MATCH]),
        )
        read = self.reading_outcomes(lexical, counts, slot, repeats, curve)[:, NO_TAP_INDEX]
        return np.where(np.asarray(channel) == 0, read, quiz)

    def quiz_readout(self, lexical: np.ndarray, counts: np.ndarray) -> Readout:
        """Recall probability, its posterior variance, and the probability of a Know response."""
        emissions, posterior, _ = self._posterior(self._strengths(lexical), counts)
        know = np.exp(emissions[:, :, 0, QUIZ_FIRST])
        recall = know * np.exp(emissions[:, :, 0, QUIZ_MATCH])
        mean = np.einsum("wn,wn->w", posterior, recall)
        variance = np.einsum("wn,wn->w", posterior, (recall - mean[:, None]) ** 2)
        return Readout(mean, variance, np.einsum("wn,wn->w", posterior, know))
