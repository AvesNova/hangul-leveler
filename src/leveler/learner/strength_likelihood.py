"""The likelihood of the strength model and the objective of its fit.

`EvidenceLikelihood` is the one implementation of the likelihood that strength_models.py describes:
the forecasts take each word's posterior from it, and the fit its value and derivatives.

The objective is the negative log-likelihood plus the ridge penalty, its value, gradient and Hessian
computed in one evaluation.
With l(w, n) the log prior weight of node n plus the log-likelihood of word w's evidence at
strength s(w, n) = mean(w) + node(n), the word's term is L(w) = log sum_n exp l(w, n), and with
p(w, n) = exp(l(w, n) - L(w)) the word's posterior over the nodes

    gradient of L = E_p[grad l]
    Hessian of L  = E_p[Hessian of l] + E_p[grad l grad l'] - E_p[grad l] E_p[grad l]'

(Louis 1982). The lexical coefficients enter l only through mean(w), so everything is summed first
over the nodes, per word, in the word's mean and the readout parameters, and only then multiplied
by the lexical design. A word enters the arithmetic only where it has evidence: in the quiz groups
it was answered in and the (book, k, u) cells it was read in.
"""

from __future__ import annotations

from functools import cached_property
from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix, vstack
from scipy.special import expit

from leveler.learner.event_replay import (
    EMISSION_INDEX,
    EMISSIONS,
    FOUR_BUTTON_FIRST_GROUP,
    GROUPS,
    READING_GROUP,
    second_tap_group,
)
from leveler.learner.reading_counts import ReadingCounts
from leveler.learner.repeat_curve import REGULARIZATION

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
READ_TAP = EMISSION_INDEX[READING_GROUP, "tap"]
READ_CHECK = EMISSION_INDEX[READING_GROUP, "check"]
READ_NO_TAP = EMISSION_INDEX[READING_GROUP, "no_tap"]
READING_SLICE = np.array([READ_TAP, READ_CHECK, READ_NO_TAP])
# the emission indices of each categorical quiz group
QUIZ_GROUP_SLICES = tuple(
    np.array([EMISSION_INDEX[group, value] for value in values])
    for group, values in GROUPS.items()
    if group != READING_GROUP
)


class ReadingCells(NamedTuple):
    """The cells of some reading outcomes (`ReadingCounts`) as the likelihood uses them."""

    word: np.ndarray  # (cells,) row of the word
    slot: np.ndarray  # (cells,)
    log_repeats: np.ndarray  # (cells,) log(1 + k)
    log_passed: np.ndarray  # (cells,) log(1 + u)
    counts: np.ndarray  # (cells, outcomes)
    to_words: csr_matrix  # (words, cells): sums cell rows into word rows

    @classmethod
    def of(cls, reading: ReadingCounts) -> ReadingCells:
        cells = len(reading)
        to_words = csr_matrix(
            (np.ones(cells), (reading.word, np.arange(cells))), shape=(reading.words, cells)
        )
        return cls(
            reading.word,
            reading.slot,
            np.log1p(reading.repeats),
            np.log1p(reading.passed),
            reading.outcomes,
            to_words,
        )


class ParameterLayout(NamedTuple):
    """Where each parameter of the fit is: the lexical coefficients, then the readout parameters
    (an intercept per emission, the slopes of `SLOPE_INDEX`, the book offsets, shift, lasting,
    decay)."""

    columns: int  # lexical coefficients
    books: int

    @property
    def intercepts(self) -> slice:
        return slice(self.columns, self.columns + len(EMISSIONS))

    @property
    def slopes(self) -> slice:
        return slice(self.intercepts.stop, self.intercepts.stop + len(SLOPE_INDEX))

    @property
    def offsets(self) -> slice:
        return slice(self.slopes.stop, self.slopes.stop + self.books)

    @property
    def shift(self) -> int:
        return self.offsets.stop

    @property
    def lasting(self) -> int:
        return self.offsets.stop + 1

    @property
    def decay(self) -> int:
        return self.offsets.stop + 2

    @property
    def size(self) -> int:
        return self.offsets.stop + 3


class _WordSums:
    """The derivatives of l(w, n), the readout parameters numbered from 0 (`ParameterLayout`
    without the lexical coefficients). The evidence terms add to all of them but
    `readout_scores`, whose rows they set: each row belongs to one term."""

    def __init__(self, readout_scores: np.ndarray) -> None:
        parameters, words, _ = readout_scores.shape
        self.readout_scores = readout_scores  # (parameters, words, nodes): d l / d parameter
        self.mean_scores = np.zeros(readout_scores.shape[1:])  # (words, nodes): d l / d mean
        # posterior-averaged second derivatives of l
        self.mean_curvature = np.zeros(words)  # by the mean twice
        self.mixed_curvature = np.zeros((parameters, words))  # by a parameter and the mean
        self.readout_curvature = np.zeros((parameters, parameters))  # summed over the words


def option_probabilities(
    emissions: np.ndarray, strengths: np.ndarray, intercepts: np.ndarray, slopes: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The softmax readout of one quiz group: the logits a_o + b_o * s of its options, the log of
    the sum of their exponentials and their probabilities, the options on a new first axis.
    `intercepts` and `slopes` are per emission."""
    options = (-1, *(1 for _ in strengths.shape))
    logits = intercepts[emissions].reshape(options) + slopes[emissions].reshape(options) * strengths
    highest = logits.max(axis=0)
    probabilities = np.exp(logits - highest)
    total = probabilities.sum(axis=0)
    probabilities /= total
    return logits, highest + np.log(total), probabilities


class _QuizGroup:
    """The answers in one quiz group: `option_probabilities`."""

    def __init__(self, quiz: np.ndarray, emissions: np.ndarray) -> None:
        answers = quiz[:, emissions]
        self.emissions = emissions
        self.words = np.flatnonzero(answers.any(axis=1))
        self.counts = answers[self.words].T[:, :, None]  # (options, rows, 1)
        self.answers = self.counts.sum(axis=0)  # (rows, 1)
        # the options with a slope of their own, and the parameters of each option
        self.sloped = [option for option, e in enumerate(emissions) if e in SLOPE_INDEX]
        self.parameters = np.r_[
            emissions, [len(EMISSIONS) + SLOPE_INDEX.index(emissions[o]) for o in self.sloped]
        ]

    def add_log_likelihood(
        self, scores: np.ndarray, strengths: np.ndarray, intercepts: np.ndarray, slopes: np.ndarray
    ) -> None:
        self.strengths = strengths[self.words]
        self.slopes = slopes[self.emissions][:, None, None]
        logits, log_sum, self.probabilities = option_probabilities(
            self.emissions, self.strengths, intercepts, slopes
        )
        scores[self.words] += (self.counts * logits).sum(axis=0) - self.answers * log_sum

    def add_derivatives(self, sums: _WordSums, posterior: np.ndarray) -> None:
        options = len(self.emissions)
        by_logit = self.counts - self.answers * self.probabilities
        by_parameter = np.concatenate((by_logit, by_logit[self.sloped] * self.strengths))
        sums.readout_scores[self.parameters[:, None], self.words] = by_parameter
        sums.mean_scores[self.words] += (self.slopes * by_logit).sum(axis=0)

        # The Hessian of l by the logits is -answers * (diag(q) - q q'), q the probabilities.
        posterior = posterior[self.words]
        weighted = self.answers * posterior * self.probabilities
        mean_slope = (self.slopes * self.probabilities).sum(axis=0)
        # d2 l / d logit d mean, averaged over the posterior below
        mixed = -weighted * (self.slopes - mean_slope)
        sums.mean_curvature[self.words] += (self.slopes * mixed).sum(axis=(0, 2))
        by_slope = (mixed * self.strengths + posterior * by_logit)[self.sloped]
        sums.mixed_curvature[self.parameters[:, None], self.words] += np.concatenate(
            (mixed.sum(axis=2), by_slope.sum(axis=2))
        )
        # d logit_o / d parameter: 1 for the option's intercept, s for its slope
        option = np.r_[np.arange(options), self.sloped]
        jacobian = np.concatenate(
            (np.ones((options, *self.strengths.shape)), [self.strengths] * len(self.sloped))
        )
        flat = (len(self.parameters), -1)
        effects = (self.probabilities[option] * jacobian).reshape(flat)
        weighted_effects = (weighted[option] * jacobian).reshape(flat)
        curvature = weighted_effects @ effects.T
        same_option = option[:, None] == option
        curvature -= same_option * (weighted_effects @ jacobian.reshape(flat).T)
        sums.readout_curvature[np.ix_(self.parameters, self.parameters)] += curvature


class _Reading:
    """The reading outcomes: one ordered readout (ordered_readout.py) per cell. With v the no-tap
    logit, w the check width and h = v + w, a cell with t taps, c checks and m no-taps has

        l = c h + m v - (t + c) log(1 + e^h) - (c + m) log(1 + e^v) + c log(1 - e^-w)

    and v is linear in the strength: v = fixed + slope * scale * s, scale = (1 + k) ** decay."""

    def __init__(self, cells: ReadingCells, books: int) -> None:
        if cells.slot.max() > books:
            raise ValueError(f"reading outcomes in book slot {cells.slot.max()} of {books}")
        self.cells = cells
        taps, checks, no_taps = cells.counts.T[:, :, None]
        self.checks, self.no_taps = checks, no_taps
        # the cells whose gloss was opened: log(1 + e^h) enters only these
        self.opened = np.flatnonzero(taps + checks)
        self.openings = (taps + checks)[self.opened]
        self.not_looked_up = checks + no_taps
        number = len(cells.word)
        slopes = len(EMISSIONS)
        offsets = slopes + len(SLOPE_INDEX)
        self.slope = slopes + SLOPE_INDEX.index(READ_NO_TAP)
        self.decay = offsets + books + 2
        # The parameters of v's fixed part, and d v / d each: (cells, parameters). Slot 0 has no
        # offset.
        self.fixed = np.r_[READ_NO_TAP, offsets : offsets + books + 2]
        in_book = cells.slot[:, None] == np.arange(1, books + 1)
        self.by_fixed = np.column_stack(
            (np.ones(number), in_book, cells.log_repeats, cells.log_passed)
        )

    @cached_property
    def fixed_to_words(self) -> csr_matrix:
        """(parameters * words, cells): sums d l / d fixed parameter over each word's cells."""
        return vstack(
            [self.cells.to_words.multiply(effect).tocsr() for effect in self.by_fixed.T],
            format="csr",
        )

    def add_log_likelihood(
        self, scores: np.ndarray, strengths: np.ndarray, readout: np.ndarray
    ) -> None:
        """`readout`: the readout parameters."""
        cells = self.cells
        self.strengths = strengths
        self.cell_strengths = strengths[cells.word]
        self.scale = np.exp(readout[self.decay] * cells.log_repeats)[:, None]
        self.by_strength = readout[self.slope] * self.scale  # d v / d s
        raw_width = readout[READ_CHECK]
        self.width = np.logaddexp(0.0, raw_width)
        self.width_rate = expit(raw_width)  # d width / d its parameter
        logits = (self.by_fixed @ readout[self.fixed])[:, None] + (
            self.by_strength * self.cell_strengths
        )
        log_sum, self.no_tap = _softplus_and_sigmoid(logits)
        log_likelihood = self.not_looked_up * (logits - log_sum)
        opened_log_sum, self.opened_sigmoid = _softplus_and_sigmoid(
            logits[self.opened] + self.width
        )
        log_likelihood[self.opened] -= self.openings * opened_log_sum
        # c log(1 - e^-w) + c w: the part of l that does not depend on the strength
        log_likelihood += self.checks * np.log(np.expm1(self.width))
        scores += cells.to_words @ log_likelihood

    def add_derivatives(self, sums: _WordSums, posterior: np.ndarray) -> None:
        cells, to_words = self.cells, self.cells.to_words
        posterior = posterior[cells.word]
        cell_checks = self.checks[self.opened]

        # first derivatives of l by v and by w (w: 0 in the cells never opened)
        opened_sigmoid = self.openings * self.opened_sigmoid
        by_logit = self.not_looked_up * (1 - self.no_tap)
        by_logit[self.opened] -= opened_sigmoid
        by_width = cell_checks * (1 + 1 / np.expm1(self.width)) - opened_sigmoid
        opened_to_words = to_words[:, self.opened]
        # d v / d slope = scale * s and d v / d decay = log(1 + k) * slope * scale * s
        decay_rate = cells.log_repeats[:, None] * self.by_strength
        scores = sums.readout_scores
        scores[self.fixed] = (self.fixed_to_words @ by_logit).reshape(
            len(self.fixed), *self.strengths.shape
        )
        scores[self.slope] = self.strengths * (to_words @ (self.scale * by_logit))
        scores[self.decay] = self.strengths * (to_words @ (decay_rate * by_logit))
        scores[READ_CHECK] = self.width_rate * (opened_to_words @ by_width)
        sums.mean_scores += to_words @ (self.by_strength * by_logit)

        # Second derivatives by v, averaged over the posterior with s ** 0, 1, 2. Those by v and w,
        # and by w twice but for the term of 1 / expm1(w), are the part of the opened cells.
        opened_curvature = -opened_sigmoid * (1 - self.opened_sigmoid)
        curvature = -self.not_looked_up * self.no_tap * (1 - self.no_tap)
        curvature[self.opened] += opened_curvature
        by_fixed, by_scaled = self.by_fixed, np.column_stack((self.scale, decay_rate))
        scaled = np.array([self.slope, self.decay])
        moments = _strength_moments(posterior * curvature, self.cell_strengths)
        table = sums.readout_curvature
        table[np.ix_(self.fixed, self.fixed)] += by_fixed.T @ (moments[0] * by_fixed)
        table[np.ix_(scaled, scaled)] += by_scaled.T @ (moments[2] * by_scaled)
        _add_both_ways(table, self.fixed, scaled, by_fixed.T @ (moments[1] * by_scaled))

        opened_posterior = posterior[self.opened]
        width_moments = _strength_moments(
            opened_posterior * opened_curvature, self.cell_strengths[self.opened]
        )
        width = np.array([READ_CHECK])
        for parameters, effects, moment in (
            (self.fixed, by_fixed, width_moments[0]),
            (scaled, by_scaled, width_moments[1]),
        ):
            _add_both_ways(
                table, parameters, width, self.width_rate * (effects[self.opened].T @ moment)
            )
        width_curvature = width_moments[0].sum() - cell_checks.sum() * (
            np.exp(self.width) / np.expm1(self.width) ** 2
        )
        table[READ_CHECK, READ_CHECK] += self.width_rate**2 * width_curvature + (
            self.width_rate * (1 - self.width_rate) * (opened_posterior * by_width).sum()
        )

        # v is not linear in slope, decay and s together: d l / d v times its second derivatives
        first = _strength_moments(posterior * by_logit, self.cell_strengths)
        slope_decay = (cells.log_repeats[:, None] * self.scale * first[1]).sum()
        table[self.slope, self.decay] += slope_decay
        table[self.decay, self.slope] += slope_decay
        table[self.decay, self.decay] += (cells.log_repeats[:, None] * decay_rate * first[1]).sum()

        mixed = sums.mixed_curvature
        mixed[self.fixed] += (to_words @ (self.by_strength * moments[0] * by_fixed)).T
        mixed[scaled] += (to_words @ ((self.by_strength * moments[1] + first[0]) * by_scaled)).T
        mixed[READ_CHECK] += self.width_rate * (
            opened_to_words @ (self.by_strength[self.opened] * width_moments[0])[:, 0]
        )
        sums.mean_curvature += to_words @ (self.by_strength**2 * moments[0])[:, 0]


def _softplus_and_sigmoid(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """log(1 + e^x) and 1 / (1 + e^-x) from one exponential that cannot overflow."""
    small = np.exp(-np.abs(x))
    larger = 1 / (1 + small)
    return np.maximum(x, 0) - np.log(larger), np.where(x > 0, larger, small * larger)


def _strength_moments(weights: np.ndarray, strengths: np.ndarray) -> list[np.ndarray]:
    """(rows, 1) each: the sum over the nodes of weights * s ** power, for power 0, 1, 2."""
    by_strength = weights * strengths
    return [
        weights.sum(axis=1, keepdims=True),
        by_strength.sum(axis=1, keepdims=True),
        np.einsum("rn,rn->r", by_strength, strengths)[:, None],
    ]


def _add_both_ways(
    table: np.ndarray, rows: np.ndarray, columns: np.ndarray, block: np.ndarray
) -> None:
    """Add an off-diagonal block to a symmetric table and its mirror image."""
    table[np.ix_(rows, columns)] += block
    table[np.ix_(columns, rows)] += block.T


def normalised(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The log of the sum of each row of exp(`scores`), and the rows divided by their sums."""
    highest = scores.max(axis=1, keepdims=True)
    posterior = np.exp(scores - highest)
    total = posterior.sum(axis=1, keepdims=True)
    posterior /= total
    return (highest + np.log(total))[:, 0], posterior


class EvidenceLikelihood:
    """The likelihood of one body of evidence. `quiz` and `reading` are those of `Evidence`, `quiz`
    as floats, `books` the number of books the model has an offset for, `log_weights` the log prior
    weight of each strength node."""

    def __init__(
        self, quiz: np.ndarray, reading: ReadingCounts, books: int, log_weights: np.ndarray
    ) -> None:
        self.log_weights = log_weights
        groups = [_QuizGroup(quiz, emissions) for emissions in QUIZ_GROUP_SLICES]
        self.quiz_groups = [group for group in groups if len(group.words)]
        cells = ReadingCells.of(reading)
        self.reading = _Reading(cells, books) if len(cells.word) else None

    def scores(self, strengths: np.ndarray, readout: np.ndarray) -> np.ndarray:
        """(words, nodes): the log prior weight of each node plus the log-likelihood of the word's
        evidence there, at the strengths of the nodes, (words, nodes), and the readout parameters
        (`ParameterLayout`)."""
        intercepts, slopes = readout[: len(EMISSIONS)], np.zeros(len(EMISSIONS))
        slopes[SLOPE_INDEX] = readout[len(EMISSIONS) : len(EMISSIONS) + len(SLOPE_INDEX)]
        scores = np.tile(self.log_weights, (len(strengths), 1))
        for group in self.quiz_groups:
            group.add_log_likelihood(scores, strengths, intercepts, slopes)
        if self.reading is not None:
            self.reading.add_log_likelihood(scores, strengths, readout)
        return scores

    def posterior(
        self, strengths: np.ndarray, readout: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The log-likelihood of each word and its posterior over the nodes, (words, nodes), from
        the `scores` at the same arguments."""
        return normalised(self.scores(strengths, readout))

    def derivatives(self, posterior: np.ndarray, readout_scores: np.ndarray) -> _WordSums:
        """The derivatives of l(w, n) at the arguments of the last call of `posterior`, which
        returned `posterior`. `readout_scores`: the array to put the first ones in (`_WordSums`)."""
        sums = _WordSums(readout_scores)
        for group in self.quiz_groups:
            group.add_derivatives(sums, posterior)
        if self.reading is not None:
            self.reading.add_derivatives(sums, posterior)
        return sums


class StrengthObjective:
    """The objective of a fit on one body of evidence, as a function of the parameters
    (`ParameterLayout`). `quiz` and `reading` as in `EvidenceLikelihood`."""

    def __init__(
        self,
        lexical: np.ndarray,
        quiz: np.ndarray,
        reading: ReadingCounts,
        nodes: np.ndarray,
        log_weights: np.ndarray,
    ) -> None:
        books = reading.slots - 1  # slot 0 has no book
        self.layout = ParameterLayout(lexical.shape[1], books)
        self.lexical = lexical
        self.nodes = nodes
        self.likelihood = EvidenceLikelihood(quiz, reading, books, log_weights)
        # kept between evaluations: allocating it anew costs more than filling it
        self._readout_scores = np.zeros(
            (self.layout.size - self.layout.columns, len(lexical), len(nodes))
        )
        self.blocks = self._blocks()

    def _blocks(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """The words split by which readout parameters their evidence depends on: (parameters,
        words) of each part."""
        depends = np.zeros(self._readout_scores.shape[:2], dtype=bool)  # (parameters, words)
        for group in self.likelihood.quiz_groups:
            depends[np.ix_(group.parameters, group.words)] = True
        reading = self.likelihood.reading
        if reading is not None:
            cells = reading.cells
            always = [READ_CHECK, reading.slope, reading.decay]
            depends[np.ix_(always, cells.word)] = True
            for parameter, effect in zip(reading.fixed, reading.by_fixed.T, strict=True):
                depends[parameter, cells.word[effect != 0]] = True
        patterns, pattern_of = np.unique(depends, axis=1, return_inverse=True)
        return [
            (np.flatnonzero(pattern), np.flatnonzero(pattern_of == number))
            for number, pattern in enumerate(patterns.T)
            if pattern.any()
        ]

    def __call__(self, parameters: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """(value, gradient, Hessian) at `parameters`."""
        columns = self.layout.columns
        strengths = (self.lexical @ parameters[:columns])[:, None] + self.nodes
        log_likelihood, posterior = self.likelihood.posterior(strengths, parameters[columns:])
        sums = self.likelihood.derivatives(posterior, self._readout_scores)
        gradient, hessian = self._in_parameters(sums, posterior)
        return (
            -log_likelihood.sum() + 0.5 * REGULARIZATION * (parameters @ parameters),
            -gradient + REGULARIZATION * parameters,
            -hessian + REGULARIZATION * np.eye(len(parameters)),
        )

    def _in_parameters(
        self, sums: _WordSums, posterior: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Gradient and Hessian of the log-likelihood (module docstring) from the word sums."""
        lexical, columns = self.lexical, self.layout.columns
        mean_score = np.einsum("wn,wn->w", posterior, sums.mean_scores)
        # E_p[x * deviation] is the posterior covariance of x and d l / d mean
        deviations = posterior * (sums.mean_scores - mean_score[:, None])
        mean_curvature = sums.mean_curvature + np.einsum("wn,wn->w", deviations, sums.mean_scores)
        mixed = sums.mixed_curvature
        readout_curvature = sums.readout_curvature
        readout_gradient = np.zeros(len(readout_curvature))
        root = np.sqrt(posterior)
        for parameters, words in self.blocks:
            block = np.ix_(parameters, words)
            scores = sums.readout_scores[block]
            mixed[block] += np.einsum("pwn,wn->pw", scores, deviations[words])
            scores *= root[words]
            score = np.einsum("pwn,wn->pw", scores, root[words])
            scores = scores.reshape(len(parameters), -1)
            readout_gradient[parameters] += score.sum(axis=1)
            readout_curvature[np.ix_(parameters, parameters)] += scores @ scores.T - score @ score.T
        hessian = np.empty((self.layout.size, self.layout.size))
        hessian[:columns, :columns] = lexical.T @ (mean_curvature[:, None] * lexical)
        hessian[columns:, :columns] = mixed @ lexical
        hessian[:columns, columns:] = hessian[columns:, :columns].T
        hessian[columns:, columns:] = readout_curvature
        return np.r_[mean_score @ lexical, readout_gradient], hessian
