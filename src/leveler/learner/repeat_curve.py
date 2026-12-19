"""The repeat curve: how a word's recent uses in the text change its reading outcome.

A forecast is made at a present (the last page read). The static model fitted on the evidence
before the present gives each word an ordered reading readout (ordered_readout.py: tap, check,
no tap); an occurrence m of the word has k = `repeat_counts`: the uses of the same lemma within
one section's length of text before m (`REPEAT_WINDOW_EOJEOL`), read or not, section and
chapter breaks ignored:

    logit P(no tap at m | strength s)          = v = base + shift * log(1 + k)
                                                     + slope * (1 + k) ** decay * s
    logit P(check or no tap at m | strength s) = v + check_width

`base` is minus the static no-tap threshold plus the book's tap-rate offset, `slope` the static
readout slope and `check_width` the distance between the static model's two thresholds; k = 0
is the static readout itself. It is one curve: a repeat moves the word along the one reading
scale and the two thresholds cut it into the three outcomes. The probabilities are averaged
over the word's strength posterior at the present. `shift` and `decay` are fitted on (present,
occurrence) pairs of the reading log (the three-way outcome of each) with the static fits at
each present held fixed; the ridge penalty of every other parameter pulls both to 0 (with
little data a repeat reads like a first meeting).
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from leveler.learner.ordered_readout import NO_TAP_INDEX, ordered_probabilities
from leveler.rewrite.sections import SECTION_LENGTH_EOJEOL
from leveler.text.lexicon.table import Resolved

# How far back in the text a use of a lemma counts towards k: one section's length (the
# retelling's configured section size), the same for every book.
REPEAT_WINDOW_EOJEOL = SECTION_LENGTH_EOJEOL
# The ridge penalty of the learner model's fits (this curve and strength_models.py): a
# N(0, 1 / REGULARIZATION) prior on every parameter.
REGULARIZATION = 2.0


@dataclass(frozen=True)
class RepeatCurve:
    shift: float = 0.0  # added to the reading scale (both outcome logits) per log(1 + k)
    decay: float = 0.0  # the readout slope is scaled by (1 + k) ** decay


@dataclass(frozen=True)
class ReadingTerms:
    """The static reading readout of some rows (one word in one book each): the posterior
    weight of each strength quadrature node, the strength there, the base no-tap logit, the
    slope and the check width (the distance between the two outcome thresholds)."""

    posterior: np.ndarray  # (rows, nodes), each row sums to 1
    strengths: np.ndarray  # (rows, nodes)
    base: np.ndarray  # (rows,)
    slope: np.ndarray  # (rows,): one value per row, so rows of different fits can be stacked
    check_width: np.ndarray  # (rows,), positive

    def __len__(self) -> int:
        return len(self.base)

    def take(self, rows: np.ndarray | Sequence[int]) -> ReadingTerms:
        rows = np.asarray(rows, dtype=int)
        return ReadingTerms(*(getattr(self, name)[rows] for name in _FIELDS))

    @staticmethod
    def stacked(parts: Sequence[ReadingTerms]) -> ReadingTerms:
        return ReadingTerms(
            *(np.concatenate([getattr(part, name) for part in parts]) for name in _FIELDS)
        )


_FIELDS = ("posterior", "strengths", "base", "slope", "check_width")


class PlacedUnit(NamedTuple):
    """A content unit and the eojeol it starts in, counted through its text."""

    unit: Resolved
    eojeol: int


@dataclass(frozen=True)
class TextUnits:
    """The content units of a text, placed from its start, and its length in eojeol."""

    units: tuple[PlacedUnit, ...]
    eojeol: int

    def only(self, lemmas: Collection[str]) -> TextUnits:
        """The text with only the units of `lemmas` left (a planned section: its kept words)."""
        return TextUnits(tuple(u for u in self.units if u.unit.lemma in lemmas), self.eojeol)


def units_before(texts: Sequence[TextUnits]) -> tuple[PlacedUnit, ...]:
    """The units of consecutive texts that lie within `REPEAT_WINDOW_EOJEOL` before the end of
    the last, placed from that end (negative: -1 is the last eojeol), in reading order: what
    the text after them is scored after (`repeat_counts`)."""
    found: list[PlacedUnit] = []
    end = 0  # eojeol from the end of the last text back to the end of this one
    for text in reversed(texts):
        if end >= REPEAT_WINDOW_EOJEOL:
            break
        start = -end - text.eojeol
        found[:0] = [
            PlacedUnit(unit.unit, start + unit.eojeol)
            for unit in text.units
            if start + unit.eojeol >= -REPEAT_WINDOW_EOJEOL
        ]
        end += text.eojeol
    return tuple(found)


def repeat_counts(lemmas: Sequence[str], eojeol: Sequence[int], first: int = 0) -> list[int]:
    """k of each occurrence from index `first` on: the earlier occurrences of its lemma that
    start at most `REPEAT_WINDOW_EOJEOL` eojeol before it. `lemmas` and `eojeol` are a text's
    occurrences in reading order with the eojeol each starts in (non-decreasing); the ones
    before `first` only count. The one count used by the fit, the rewrite loop and the reader."""
    seen: dict[str, list[int]] = {}
    counts = []
    for index, (lemma, position) in enumerate(zip(lemmas, eojeol, strict=True)):
        uses = seen.setdefault(lemma, [])
        if index >= first:
            counts.append(len(uses) - bisect_left(uses, position - REPEAT_WINDOW_EOJEOL))
        uses.append(position)
    return counts


def outcome_probabilities(
    terms: ReadingTerms, counts: np.ndarray | Sequence[int], curve: RepeatCurve
) -> np.ndarray:
    """(rows, 3): P(tap), P(check), P(no tap) of each row at its repeat count `counts` (k),
    averaged over the posterior."""
    logits, _ = _logits(terms, np.asarray(counts, dtype=float), curve)
    by_node = ordered_probabilities(logits, terms.check_width[:, None])
    return np.einsum("rn,rno->ro", terms.posterior, by_node)


def no_tap_probability(
    terms: ReadingTerms, counts: np.ndarray | Sequence[int], curve: RepeatCurve
) -> np.ndarray:
    """P(no tap) of each row at its repeat count `counts` (k): the gloss stays closed."""
    return outcome_probabilities(terms, counts, curve)[:, NO_TAP_INDEX]


def _logits(
    terms: ReadingTerms, counts: np.ndarray, curve: RepeatCurve
) -> tuple[np.ndarray, np.ndarray]:
    """The no-tap logit of each row at each strength node, and log(1 + k) of each row."""
    log_repeats = np.log1p(counts)
    scale = np.exp(curve.decay * log_repeats)  # (1 + k) ** decay
    logits = (
        terms.base[:, None]
        + curve.shift * log_repeats[:, None]
        + (terms.slope * scale)[:, None] * terms.strengths
    )
    return logits, log_repeats


def fit_repeat_curve(
    terms: ReadingTerms,
    counts: np.ndarray | Sequence[int],
    outcomes: np.ndarray | Sequence[int],
    initial: RepeatCurve | None = None,
) -> RepeatCurve:
    """Fit shift and decay on pairs: each row's static terms (from the fit at its present), its
    repeat count and its outcome as an index into `READING_OUTCOMES` (tap, check, no tap).
    The thresholds stay those of the static terms. `initial` warm-starts the search."""
    counts = np.asarray(counts, dtype=float)
    outcomes = np.asarray(outcomes, dtype=int)
    if not len(counts):
        return RepeatCurve()
    start = initial or RepeatCurve()
    rows = np.arange(len(counts))
    width = terms.check_width[:, None]

    def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
        curve = RepeatCurve(*parameters)
        logits, log_repeats = _logits(terms, counts, curve)
        by_node = ordered_probabilities(logits, width)  # (rows, nodes, outcomes)
        probability = np.einsum("rn,rno->ro", terms.posterior, by_node)[rows, outcomes]
        probability = np.clip(probability, 1e-12, 1.0)
        # d P(outcome) / d logit at each node: the densities at the two thresholds
        no_tap_density = _density(logits)
        not_looked_up_density = _density(logits + width)
        by_logit = np.stack(
            (-not_looked_up_density, not_looked_up_density - no_tap_density, no_tap_density),
            axis=-1,
        )[rows, :, outcomes]
        weighted = terms.posterior * by_logit  # (rows, nodes)
        scale = np.exp(curve.decay * log_repeats)
        d_shift = weighted.sum(axis=1) * log_repeats
        d_decay = (weighted * terms.strengths).sum(axis=1) * terms.slope * scale * log_repeats
        outer = -1 / probability  # d(-log likelihood) / d probability
        gradient = np.array([outer @ d_shift, outer @ d_decay])
        return (
            -np.log(probability).sum() + 0.5 * REGULARIZATION * (parameters @ parameters),
            gradient + REGULARIZATION * parameters,
        )

    fit = minimize(objective, np.array([start.shift, start.decay]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(f"repeat curve fit failed: {fit.message}")
    return RepeatCurve(float(fit.x[0]), float(fit.x[1]))


def _density(logits: np.ndarray) -> np.ndarray:
    """The logistic density: d sigmoid(x) / dx."""
    sigma = expit(logits)
    return sigma * (1 - sigma)
