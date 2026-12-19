"""Gaussian word strengths and categorical readouts, integrated by quadrature.

A word's evidence (`Evidence`) is its quiz answers and its reading outcomes. Reading outcomes are
counted per book slot (slot 0 has no book, slot b >= 1 is book b) and per repeat count k (the
uses of the lemma within one section's length of text before the occurrence,
repeat_curve.py). A reading outcome is ordered (ordered_readout.py): a tap, a check or no tap,
read off one scale with two thresholds c_low < c_high. A book has its own tap-rate offset
delta_b, and a repeat moves the scale and flattens its slope:

    v(s, b, k) = -c_high + delta_b + shift * log(1 + k) + slope * (1 + k) ** decay * s
    logit P(no tap | s, b, k)          = v
    logit P(check or no tap | s, b, k) = v + (c_high - c_low)

Every reading outcome enters the likelihood at its own k, so shift and decay are fitted with
everything else: a repeat is never read as a first meeting (k = 0), and a no-tap at a high k says
less about s than one at a first meeting when decay < 0. Word strengths are learned from every
book while each book keeps its own readiness to tap. Every parameter, the offsets, shift and
decay included, has the ridge penalty: a N(0, 1 / REGULARIZATION) prior.

The reading group's three intercept slots hold the thresholds: the no-tap slot is -c_high, the
check slot a raw width r with c_high - c_low = log(1 + exp(r)) > 0, the tap slot is unused (0).
The quiz groups are free categorical (softmax) readouts. Quiz answers given on three buttons
and on four (observations.py) are separate groups on the one strength scale: nothing ties a
category of one scale to a category of the other, and a scale with no answers yet keeps its
parameters at the ridge prior's zero and moves nothing else. Recall (`predict`'s quiz channel,
`quiz_readout`) is the three-button readout, Know then Match: the answers that pin it down are
on that scale.

The likelihood of a word's reading outcomes is a sum over its (book, k) cells that have
outcomes: the evidence arrays are dense per word, the fit reads only the cells with counts.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import expit, logsumexp

from leveler.learner.class_model import Readout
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
    OBSERVED_READING_OUTCOMES,
    observed_log_probabilities,
    observed_logit_gradients,
)
from leveler.learner.repeat_curve import (
    REGULARIZATION,
    REPEAT_COUNT_CAP,
    ReadingTerms,
    RepeatCurve,
    outcome_probabilities,
)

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
# the emission indices of each categorical group
GROUP_SLICES = tuple(
    np.array([EMISSION_INDEX[group, value] for value in values]) for group, values in GROUPS.items()
)
CONTINUOUS_POINTS = 17
READ_TAP = EMISSION_INDEX[READING_GROUP, "tap"]
READ_CHECK = EMISSION_INDEX[READING_GROUP, "check"]
READ_NO_TAP = EMISSION_INDEX[READING_GROUP, "no_tap"]
READING_SLICE = np.array([READ_TAP, READ_CHECK, READ_NO_TAP])
QUIZ_GROUP_SLICES = tuple(indices for indices in GROUP_SLICES if READ_TAP not in indices)
QUIZ_FIRST = EMISSION_INDEX["first", "know"]
QUIZ_MATCH = EMISSION_INDEX["after_know", "match"]


@dataclass(frozen=True)
class Evidence:
    """The evidence of some words. `quiz` is (words, emissions): quiz answer counts, nothing in
    the reading group's columns. `reading` is (words, slots, REPEAT_COUNT_CAP + 1, outcomes):
    reading outcomes by book slot (0: no book) and repeat count k, outcomes in
    `OBSERVED_READING_OUTCOMES` order (the last an opening of unknown kind)."""

    quiz: np.ndarray
    reading: np.ndarray

    def __post_init__(self) -> None:
        words, emissions = self.quiz.shape
        if emissions != len(EMISSIONS):
            raise ValueError(f"quiz counts need {len(EMISSIONS)} emissions, got {emissions}")
        if self.reading.ndim != 4 or self.reading.shape[0] != words:
            raise ValueError("reading counts must be (words, slots, repeat counts, outcomes)")
        if self.reading.shape[2:] != (REPEAT_COUNT_CAP + 1, len(OBSERVED_READING_OUTCOMES)):
            raise ValueError(f"reading counts have the wrong last axes: {self.reading.shape}")
        if self.quiz[:, READING_SLICE].any():
            raise ValueError("reading outcomes belong in the reading counts, not the quiz counts")

    def __len__(self) -> int:
        return len(self.quiz)

    @property
    def slots(self) -> int:
        return self.reading.shape[1]

    @classmethod
    def first_meetings(cls, counts: np.ndarray) -> Evidence:
        """Evidence from (words, slots, emissions) counts with no text order: the quiz answers of
        slot 0, and every reading outcome read as a first meeting (k = 0)."""
        quiz = counts[:, 0].copy()
        quiz[:, READING_SLICE] = 0
        reading = np.zeros(
            (len(counts), counts.shape[1], REPEAT_COUNT_CAP + 1, len(OBSERVED_READING_OUTCOMES))
        )
        reading[:, :, 0, : len(READING_SLICE)] = counts[:, :, READING_SLICE]
        return cls(quiz, reading)


class _ReadingCells(NamedTuple):
    """The (word, slot, k) cells of some evidence that have reading outcomes."""

    word: np.ndarray  # (cells,) row of the word
    slot: np.ndarray  # (cells,)
    log_repeats: np.ndarray  # (cells,) log(1 + k)
    counts: np.ndarray  # (cells, outcomes)
    to_words: csr_matrix  # (words, cells): sums cell rows into word rows

    @classmethod
    def of(cls, reading: np.ndarray) -> _ReadingCells:
        word, slot, repeats = np.nonzero(reading.sum(axis=-1))
        to_words = csr_matrix(
            (np.ones(len(word)), (word, np.arange(len(word)))), shape=(len(reading), len(word))
        )
        return cls(word, slot, np.log1p(repeats), reading[word, slot, repeats], to_words)


class _CellReadout(NamedTuple):
    """The reading scale of each cell at each strength node."""

    no_tap_logits: np.ndarray  # (cells, nodes)
    strengths: np.ndarray  # (cells, nodes): s at the node
    slope_scale: np.ndarray  # (cells,): (1 + k) ** decay


@dataclass(frozen=True)
class StrengthModel:
    """One shared scalar strength per word, with book offsets and the repeat terms of the
    reading scale."""

    coefficients: np.ndarray
    intercepts: np.ndarray
    slopes: np.ndarray
    offsets: np.ndarray  # tap-rate offset of each book slot, slot 1 first
    repeat_curve: RepeatCurve
    nodes: np.ndarray
    log_weights: np.ndarray

    def parameters(
        self, books: Sequence[str], fitted_books: Sequence[str], columns: int
    ) -> np.ndarray | None:
        """This fit as the starting point of a fit on newer evidence (a warm start): the same
        layout as `fit` uses, each book's offset moved to its slot in `books` (a new book starts
        at 0). None when the lexical design changed shape."""
        if self.coefficients.shape != (columns, 1):
            return None
        offsets = dict(zip(fitted_books, self.offsets, strict=True))
        return np.r_[
            self.coefficients.ravel(),
            self.intercepts,
            self.slopes[SLOPE_INDEX],
            [offsets.get(book, 0.0) for book in books],
            [self.repeat_curve.shift, self.repeat_curve.decay],
        ]

    @classmethod
    def fit(
        cls,
        lexical: np.ndarray,
        evidence: Evidence,
        points: int,
        *,
        initial: np.ndarray | None = None,
    ) -> StrengthModel:
        """Fit the marginal likelihood of each word's evidence. Reading slot 0 has no offset,
        every later slot is one book. `initial` (see `parameters`) warm-starts the search; the
        optimum does not depend on it."""
        quiz = np.asarray(evidence.quiz, dtype=float)
        cells = _ReadingCells.of(np.asarray(evidence.reading, dtype=float))
        books = evidence.slots - 1
        nodes, weights = hermgauss(points)
        nodes = np.sqrt(2) * nodes
        weights = weights / np.sqrt(np.pi)
        log_weights = np.log(weights)
        columns = lexical.shape[1]
        intercept_end = columns + len(EMISSIONS)
        slope_end = intercept_end + len(SLOPE_INDEX)
        offset_end = slope_end + books
        curve_end = offset_end + 2  # shift, decay
        # A slope starts half a unit into the side its bound allows. A group with no evidence
        # has no likelihood term, only the ridge penalty: it starts at that penalty's optimum,
        # 0, stays there, and so leaves the search over every other parameter as it was.
        answered = quiz.sum(axis=0) > 0
        answered[READING_SLICE] = len(cells.word) > 0
        initial_slopes = [
            0.0
            if not any(answered[EMISSION_INDEX[group, value]] for value in GROUPS[group])
            else -0.5
            if bound == (None, 0)
            else 0.5
            for (group, _), bound in SLOPE_BOUNDS.items()
        ]
        if initial is None or initial.shape != (curve_end,):
            initial = np.r_[
                np.zeros(intercept_end),
                initial_slopes,
                np.zeros(books + 2),  # book offsets, shift, decay
            ]
        bounds = (
            [(None, None)] * intercept_end
            + list(SLOPE_BOUNDS.values())
            + [(None, None)] * (books + 2)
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
                parameters[:columns].reshape(columns, 1),
                parameters[columns:intercept_end].copy(),
                slopes,
                parameters[slope_end:offset_end].copy(),
                RepeatCurve(float(parameters[offset_end]), float(parameters[offset_end + 1])),
                nodes,
                log_weights,
            )

        def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
            model = model_at(parameters)
            strengths = model._strengths(lexical)
            log_emissions = model._quiz_log_emissions(strengths)
            readout = model._cell_readout(strengths, cells)
            log_scores = model._log_scores(quiz, log_emissions, cells, readout)
            totals = logsumexp(log_scores, axis=1)
            posterior = np.exp(log_scores - totals[:, None])

            # quiz: d log-likelihood / d logit of each emission, posterior-weighted
            quiz_gradient = np.broadcast_to(quiz[:, None], log_emissions.shape).copy()
            for indices in QUIZ_GROUP_SLICES:
                group_counts = quiz[:, indices].sum(axis=1)
                quiz_gradient[..., indices] -= group_counts[:, None, None] * np.exp(
                    log_emissions[..., indices]
                )
            quiz_gradient *= posterior[:, :, None]

            # reading: d log-likelihood / d no-tap logit and / d check width of each cell
            by_logit, by_width = observed_logit_gradients(readout.no_tap_logits, model.check_width)
            cell_posterior = posterior[cells.word]
            logit_gradient = cell_posterior * (cells.counts[:, None, :] * by_logit).sum(axis=-1)
            width_gradient = cell_posterior * (cells.counts[:, None, :] * by_width).sum(axis=-1)
            reading_slope = model.slopes[READ_NO_TAP]

            # (words,): d log-likelihood / d the word's mean strength; at a reading cell
            # d logit / d s is the slope scaled by (1 + k) ** decay
            mean_gradient = (quiz_gradient @ model.slopes).sum(axis=1) + cells.to_words @ (
                logit_gradient * (reading_slope * readout.slope_scale)[:, None]
            ).sum(axis=1)
            lexical_gradient = lexical.T @ mean_gradient[:, None]
            intercept_gradient = quiz_gradient.sum(axis=(0, 1))
            intercept_gradient[READ_TAP] = 0.0
            intercept_gradient[READ_CHECK] = width_gradient.sum() * expit(
                model.intercepts[READ_CHECK]
            )
            intercept_gradient[READ_NO_TAP] = logit_gradient.sum()
            slope_gradient = np.einsum("wne,wn->e", quiz_gradient, strengths[..., 0])
            slope_gradient[READ_NO_TAP] = (
                logit_gradient * readout.slope_scale[:, None] * readout.strengths
            ).sum()
            cell_gradient = logit_gradient.sum(axis=1)
            offset_gradient = np.bincount(cells.slot, cell_gradient, minlength=books + 1)[1:]
            shift_gradient = cell_gradient @ cells.log_repeats
            decay_gradient = (logit_gradient * readout.strengths).sum(axis=1) @ (
                reading_slope * readout.slope_scale * cells.log_repeats
            )
            gradient = np.r_[
                lexical_gradient.ravel(),
                intercept_gradient,
                slope_gradient[SLOPE_INDEX],
                offset_gradient,
                shift_gradient,
                decay_gradient,
            ]
            return (
                -totals.sum() + 0.5 * REGULARIZATION * (parameters @ parameters),
                -gradient + REGULARIZATION * parameters,
            )

        fit = minimize(objective, initial, jac=True, bounds=bounds, method="L-BFGS-B")
        if not fit.success:
            raise RuntimeError(f"strength model fit failed: {fit.message}")
        return model_at(fit.x)

    def _strengths(self, lexical: np.ndarray) -> np.ndarray:
        """(words, nodes, 1): each word's strength at every quadrature node."""
        means = lexical @ self.coefficients
        return means[:, None, :] + self.nodes[None, :, None]

    @property
    def check_width(self) -> float:
        """c_high - c_low > 0: how far the check outcome reaches below the no-tap threshold."""
        return float(np.logaddexp(0.0, self.intercepts[READ_CHECK]))

    @property
    def reading_thresholds(self) -> tuple[float, float]:
        """(c_low, c_high) on the reading scale eta = book offset + slope * strength (at k = 0):
        a tap below c_low, no tap above c_high, a check between."""
        high = -float(self.intercepts[READ_NO_TAP])
        return high - self.check_width, high

    def _reading_strengths(self, strengths: np.ndarray) -> np.ndarray:
        """(words, nodes): the strength the reading readout reads."""
        return strengths[..., 0]

    def _quiz_log_emissions(self, strengths: np.ndarray) -> np.ndarray:
        """(words, nodes, emissions): log softmax within each quiz group; the reading group's
        columns are 0 (reading outcomes are read per cell, `_cell_readout`)."""
        logits = self.slopes * strengths + self.intercepts
        log_emissions = np.zeros(logits.shape)
        for indices in QUIZ_GROUP_SLICES:
            group = logits[..., indices]
            log_emissions[..., indices] = group - logsumexp(group, axis=-1, keepdims=True)
        return log_emissions

    def _cell_readout(self, strengths: np.ndarray, cells: _ReadingCells) -> _CellReadout:
        """The no-tap logit of each reading cell at each node: v(s, b, k) above."""
        cell_strengths = self._reading_strengths(strengths)[cells.word]
        slope_scale = np.exp(self.repeat_curve.decay * cells.log_repeats)
        base = (
            self.intercepts[READ_NO_TAP]
            + np.r_[0.0, self.offsets][cells.slot]
            + self.repeat_curve.shift * cells.log_repeats
        )
        logits = base[:, None] + (self.slopes[READ_NO_TAP] * slope_scale)[:, None] * cell_strengths
        return _CellReadout(logits, cell_strengths, slope_scale)

    def _log_scores(
        self,
        quiz: np.ndarray,
        log_emissions: np.ndarray,
        cells: _ReadingCells,
        readout: _CellReadout,
    ) -> np.ndarray:
        """(words, nodes): log prior weight plus the log-likelihood of each word's evidence."""
        reading = observed_log_probabilities(readout.no_tap_logits, self.check_width)
        cell_scores = (cells.counts[:, None, :] * reading).sum(axis=-1)
        return (
            self.log_weights
            + np.einsum("we,wne->wn", quiz, log_emissions)
            + cells.to_words @ cell_scores
        )

    def _posterior(self, lexical: np.ndarray, evidence: Evidence) -> tuple[np.ndarray, np.ndarray]:
        """The strengths at each node and the posterior over nodes of each word."""
        strengths = self._strengths(lexical)
        cells = _ReadingCells.of(np.asarray(evidence.reading, dtype=float))
        log_scores = self._log_scores(
            np.asarray(evidence.quiz, dtype=float),
            self._quiz_log_emissions(strengths),
            cells,
            self._cell_readout(strengths, cells),
        )
        return strengths, np.exp(log_scores - logsumexp(log_scores, axis=1, keepdims=True))

    def reading_terms(
        self, lexical: np.ndarray, evidence: Evidence, slot: np.ndarray | None = None
    ) -> ReadingTerms:
        """The ordered reading readout of each row in its book slot (default 0: no offset)
        before its repeat count: P(no tap) = sigmoid(base + slope * s) and P(check or no tap) =
        sigmoid(base + check_width + slope * s) at k = 0, with the posterior of s."""
        strengths, posterior = self._posterior(lexical, evidence)
        slot = np.zeros(len(lexical), dtype=int) if slot is None else np.asarray(slot)
        offsets = np.r_[0.0, self.offsets][slot]
        rows = len(lexical)
        return ReadingTerms(
            posterior,
            self._reading_strengths(strengths),
            self.intercepts[READ_NO_TAP] + offsets,
            np.full(rows, self.slopes[READ_NO_TAP]),
            np.full(rows, self.check_width),
        )

    def reading_outcomes(
        self,
        lexical: np.ndarray,
        evidence: Evidence,
        slot: np.ndarray | None = None,
        repeats: np.ndarray | None = None,
    ) -> np.ndarray:
        """(rows, 3): P(tap), P(check), P(no tap) of each row in book slot `slot` (default 0:
        no offset) at repeat count `repeats` (default 0: a first meeting), averaged over the
        word's strength posterior."""
        return outcome_probabilities(
            self.reading_terms(lexical, evidence, slot),
            np.zeros(len(lexical)) if repeats is None else repeats,
            self.repeat_curve,
        )

    def predict(
        self,
        lexical: np.ndarray,
        evidence: Evidence,
        channel: np.ndarray,
        slot: np.ndarray | None = None,
        repeats: np.ndarray | None = None,
    ) -> np.ndarray:
        """Average the channel's success probability over the word's strength posterior. For
        reading rows (channel 0): no tap (the gloss stays closed; see `reading_outcomes`);
        quiz rows: recall."""
        recall = self.quiz_readout(lexical, evidence).recall
        read = self.reading_outcomes(lexical, evidence, slot, repeats)[:, NO_TAP_INDEX]
        return np.where(np.asarray(channel) == 0, read, recall)

    def quiz_readout(self, lexical: np.ndarray, evidence: Evidence) -> Readout:
        """Recall probability, its posterior variance, and the probability of a Know response."""
        strengths, posterior = self._posterior(lexical, evidence)
        emissions = self._quiz_log_emissions(strengths)
        know = np.exp(emissions[:, :, QUIZ_FIRST])
        recall = know * np.exp(emissions[:, :, QUIZ_MATCH])
        mean = np.einsum("wn,wn->w", posterior, recall)
        variance = np.einsum("wn,wn->w", posterior, (recall - mean[:, None]) ** 2)
        return Readout(mean, variance, np.einsum("wn,wn->w", posterior, know))
