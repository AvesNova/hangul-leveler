"""Gaussian word strengths and categorical readouts, integrated by quadrature.

A word's evidence (`Evidence`) is its quiz answers and its reading outcomes. Reading outcomes are
counted per book slot (slot 0 has no book, slot b >= 1 is book b), per repeat count k (the
uses of the lemma within one section's length of text before the occurrence, repeat_curve.py) and
per lasting count u (the earlier meetings of the word, in any book, that passed without an opening,
lasting_count.py). A reading outcome is ordered (ordered_readout.py): a tap, a check or no tap,
read off one scale with two thresholds c_low < c_high. A book has its own tap-rate offset
delta_b, a repeat moves the scale and flattens its slope, and a passed meeting moves it for good:

    v(s, b, k, u) = -c_high + delta_b + shift * log(1 + k) + lasting * log(1 + u)
                    + slope * (1 + k) ** decay * s
    logit P(no tap | s, b, k, u)          = v
    logit P(check or no tap | s, b, k, u) = v + (c_high - c_low)

Every reading outcome enters the likelihood at its own k and u, so shift, lasting and decay are
fitted with everything else: a repeat is never read as a first meeting (k = 0), and a no-tap at a
high k says less about s than one at a first meeting when decay < 0. Word strengths are learned from
every book while each book keeps its own readiness to tap. Every parameter, the offsets, shift,
lasting and decay included, has the ridge penalty: a N(0, 1 / REGULARIZATION) prior.

The reading group's three intercept slots hold the thresholds: the no-tap slot is -c_high, the
check slot a raw width r with c_high - c_low = log(1 + exp(r)) > 0, the tap slot is unused (0).
The quiz groups are free categorical (softmax) readouts. Quiz answers given on three buttons
and on four (observations.py) are separate groups on the one strength scale: nothing ties a
category of one scale to a category of the other, and a scale with no answers yet keeps its
parameters at the ridge prior's zero and moves nothing else. The chance known (`predict`'s quiz
channel, `quiz_readout`) is the chance that the word, shown alone, gets the top one of the four
buttons as its first tap. The second tap is evidence about the word, not part of the forecast.

The fit is Newton's method (bounded_newton.py) on the objective with its gradient and Hessian
(strength_likelihood.py), which also gives the forecasts here each word's posterior.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.hermite import hermgauss

from leveler.learner.bounded_newton import minimize_bounded
from leveler.learner.event_replay import (
    EMISSION_INDEX,
    EMISSIONS,
    FOUR_BUTTON_FIRST_GROUP,
    FOUR_BUTTON_KNOWN,
    GROUPS,
)
from leveler.learner.ordered_readout import NO_TAP_INDEX
from leveler.learner.reading_counts import ReadingCounts
from leveler.learner.repeat_curve import (
    REPEAT_COUNT_CAP,
    ReadingTerms,
    RepeatCurve,
    outcome_probabilities,
)
from leveler.learner.strength_likelihood import (
    READ_CHECK,
    READ_NO_TAP,
    READING_SLICE,
    SLOPE_BOUNDS,
    SLOPE_INDEX,
    EvidenceLikelihood,
    StrengthObjective,
    normalised,
    option_probabilities,
)

CONTINUOUS_POINTS = 17
# the emission indices of the four buttons, and the place of the top one among them
FIRST_OF_FOUR = np.array(
    [EMISSION_INDEX[FOUR_BUTTON_FIRST_GROUP, value] for value in GROUPS[FOUR_BUTTON_FIRST_GROUP]]
)
KNOWN_OPTION = GROUPS[FOUR_BUTTON_FIRST_GROUP].index(FOUR_BUTTON_KNOWN)


@dataclass(frozen=True)
class Readout:
    """Per word: the chance known (`StrengthModel.quiz_readout`) and its variance over what the
    evidence leaves open about the word."""

    recall: np.ndarray
    recall_variance: np.ndarray


@dataclass(frozen=True)
class Evidence:
    """The evidence of some words. `quiz` is (words, emissions): quiz answer counts, nothing in
    the reading group's columns. `reading`: the reading outcomes of the same words by book slot
    (0: no book), repeat count k and lasting count u."""

    quiz: np.ndarray
    reading: ReadingCounts

    def __post_init__(self) -> None:
        words, emissions = self.quiz.shape
        if emissions != len(EMISSIONS):
            raise ValueError(f"quiz counts need {len(EMISSIONS)} emissions, got {emissions}")
        if self.reading.words != words:
            raise ValueError(f"reading counts of {self.reading.words} words, answers of {words}")
        if len(self.reading) and self.reading.repeats.max() > REPEAT_COUNT_CAP:
            raise ValueError(f"reading outcomes at a repeat count over {REPEAT_COUNT_CAP}")
        if self.quiz[:, READING_SLICE].any():
            raise ValueError("reading outcomes belong in the reading counts, not the quiz counts")

    def __len__(self) -> int:
        return len(self.quiz)

    @classmethod
    def first_meetings(cls, counts: np.ndarray) -> Evidence:
        """Evidence from (words, slots, emissions) counts with no text order: the quiz answers of
        slot 0, and every reading outcome read as a first meeting (k = 0, u = 0)."""
        quiz = counts[:, 0].copy()
        quiz[:, READING_SLICE] = 0
        words, slots = counts.shape[:2]
        word, slot = np.indices((words, slots)).reshape(2, -1)
        cells = np.column_stack((word, slot, np.zeros((words * slots, 2), dtype=int)))
        outcomes = counts[:, :, READING_SLICE].reshape(words * slots, -1)
        return cls(quiz, ReadingCounts.of(words, slots, cells, outcomes))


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
            self._readout_parameters([offsets.get(book, 0.0) for book in books]),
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
        reading = evidence.reading
        nodes, weights = hermgauss(points)
        nodes = np.sqrt(2) * nodes
        log_weights = np.log(weights / np.sqrt(np.pi))
        objective = StrengthObjective(lexical, quiz, reading, nodes, log_weights)
        layout = objective.layout
        if initial is None or initial.shape != (layout.size,):
            # A slope starts half a unit into the side its bound allows. A group with no evidence
            # has no likelihood term, only the ridge penalty: it starts at that penalty's optimum,
            # 0, stays there, and so leaves the search over every other parameter as it was.
            answered = quiz.sum(axis=0) > 0
            answered[READING_SLICE] = len(reading) > 0
            initial = np.zeros(layout.size)
            initial[layout.slopes] = [
                0.0
                if not any(answered[EMISSION_INDEX[group, value]] for value in GROUPS[group])
                else -0.5
                if bound == (None, 0)
                else 0.5
                for (group, _), bound in SLOPE_BOUNDS.items()
            ]
        lower, upper = np.full(layout.size, -np.inf), np.full(layout.size, np.inf)
        lower[layout.slopes] = [-np.inf if low is None else low for low, _ in SLOPE_BOUNDS.values()]
        upper[layout.slopes] = [
            np.inf if high is None else high for _, high in SLOPE_BOUNDS.values()
        ]
        fitted = minimize_bounded(objective, initial, lower, upper)
        slopes = np.zeros(len(EMISSIONS))
        slopes[SLOPE_INDEX] = fitted[layout.slopes]
        return cls(
            fitted[: layout.columns].reshape(-1, 1),
            fitted[layout.intercepts].copy(),
            slopes,
            fitted[layout.offsets].copy(),
            RepeatCurve(
                shift=float(fitted[layout.shift]),
                lasting=float(fitted[layout.lasting]),
                decay=float(fitted[layout.decay]),
            ),
            nodes,
            log_weights,
        )

    def _strengths(self, lexical: np.ndarray) -> np.ndarray:
        """(words, nodes): each word's strength at every quadrature node."""
        return lexical @ self.coefficients + self.nodes

    @property
    def check_width(self) -> float:
        """c_high - c_low > 0: how far the check outcome reaches below the no-tap threshold."""
        return float(np.logaddexp(0.0, self.intercepts[READ_CHECK]))

    @property
    def reading_thresholds(self) -> tuple[float, float]:
        """(c_low, c_high) on the reading scale eta = book offset + slope * strength (at k = 0 and
        u = 0): a tap below c_low, no tap above c_high, a check between."""
        high = -float(self.intercepts[READ_NO_TAP])
        return high - self.check_width, high

    def _posterior(self, lexical: np.ndarray, evidence: Evidence) -> tuple[np.ndarray, np.ndarray]:
        """The strengths at each node and the posterior over nodes of each word."""
        strengths, scores = self._scores(lexical, evidence)
        return strengths, normalised(scores)[1]

    def _scores(self, lexical: np.ndarray, evidence: Evidence) -> tuple[np.ndarray, np.ndarray]:
        """The strengths at each node and the scores of the nodes (`EvidenceLikelihood.scores`)."""
        strengths = self._strengths(lexical)
        likelihood = EvidenceLikelihood(
            np.asarray(evidence.quiz, dtype=float),
            evidence.reading,
            len(self.offsets),
            self.log_weights,
        )
        return strengths, likelihood.scores(strengths, self._readout_parameters(self.offsets))

    def _readout_parameters(self, offsets: Sequence[float]) -> np.ndarray:
        """The readout parameters in the layout of a fit (`ParameterLayout`), with these offsets."""
        return np.r_[
            self.intercepts,
            self.slopes[SLOPE_INDEX],
            offsets,
            self.repeat_curve.shift,
            self.repeat_curve.lasting,
            self.repeat_curve.decay,
        ]

    def reading_terms(
        self, lexical: np.ndarray, evidence: Evidence, slot: np.ndarray | None = None
    ) -> ReadingTerms:
        """The ordered reading readout of each row in its book slot (default 0: no offset)
        before its earlier uses: P(no tap) = sigmoid(base + slope * s) and P(check or no tap) =
        sigmoid(base + check_width + slope * s) at k = 0 and u = 0, with the posterior of s."""
        strengths, posterior = self._posterior(lexical, evidence)
        slot = np.zeros(len(lexical), dtype=int) if slot is None else np.asarray(slot)
        offsets = np.r_[0.0, self.offsets][slot]
        rows = len(lexical)
        return ReadingTerms(
            posterior,
            strengths,
            self.intercepts[READ_NO_TAP] + offsets,
            np.full(rows, self.slopes[READ_NO_TAP]),
            np.full(rows, self.check_width),
        )

    def reading_outcomes(
        self,
        lexical: np.ndarray,
        evidence: Evidence,
        passed: np.ndarray,
        slot: np.ndarray | None = None,
        repeats: np.ndarray | None = None,
    ) -> np.ndarray:
        """(rows, 3): P(tap), P(check), P(no tap) of each row at its lasting count `passed`, in book
        slot `slot` (default 0: no offset) at repeat count `repeats` (default 0: no recent use),
        averaged over the word's strength posterior."""
        return outcome_probabilities(
            self.reading_terms(lexical, evidence, slot),
            np.zeros(len(lexical)) if repeats is None else repeats,
            passed,
            self.repeat_curve,
        )

    def predict(
        self,
        lexical: np.ndarray,
        evidence: Evidence,
        channel: np.ndarray,
        passed: np.ndarray,
        slot: np.ndarray | None = None,
        repeats: np.ndarray | None = None,
    ) -> np.ndarray:
        """Average the channel's success probability over the word's strength posterior. For
        reading rows (channel 0): no tap (the gloss stays closed; see `reading_outcomes`);
        quiz rows: recall."""
        recall = self.quiz_readout(lexical, evidence).recall
        read = self.reading_outcomes(lexical, evidence, passed, slot, repeats)[:, NO_TAP_INDEX]
        return np.where(np.asarray(channel) == 0, read, recall)

    def quiz_readout(self, lexical: np.ndarray, evidence: Evidence) -> Readout:
        """The chance known of each word (module docstring) and its posterior variance."""
        strengths, posterior = self._posterior(lexical, evidence)
        known = self._known(strengths)
        mean = np.einsum("wn,wn->w", posterior, known)
        variance = np.einsum("wn,wn->w", posterior, (known - mean[:, None]) ** 2)
        return Readout(mean, variance)

    def _known(self, strengths: np.ndarray) -> np.ndarray:
        """The chance known at each strength."""
        _, _, options = option_probabilities(FIRST_OF_FOUR, strengths, self.intercepts, self.slopes)
        return options[KNOWN_OPTION]

    def recall_as_evidence_adds_up(
        self, lexical: np.ndarray, evidence: Evidence, first: np.ndarray
    ) -> np.ndarray:
        """The chance known of words whose evidence came in parts. Each row is one part: the rows of
        a word follow one another in order of time, and `first` marks the first of each. A row's
        chance is on the evidence of the word's rows up to and with it: the log-likelihoods of the
        parts add up at every node, so each part is worked out once."""
        strengths, scores = self._scores(lexical, evidence)
        added = np.cumsum(scores - self.log_weights, axis=0)
        before = np.vstack((np.zeros(len(self.nodes)), added))[np.flatnonzero(first)]
        since_first = added - before[np.cumsum(first) - 1]
        posterior = normalised(self.log_weights + since_first)[1]
        return np.einsum("wn,wn->w", posterior, self._known(strengths))
