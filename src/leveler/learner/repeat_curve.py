"""The repeat curve: how a word's recent uses in the text change its tap chance.

A forecast is made at a present (the last page read). The static model fitted on the evidence
before the present gives each word a no-tap readout; an occurrence m of the word has k =
`repeat_counts`: the uses of the same lemma within one section's length of text before m
(`REPEAT_WINDOW_EOJEOL`), read or not, section and chapter breaks ignored:

    logit P(no tap at m | strength s) = base + shift * log(1 + k) + slope * (1 + k) ** decay * s

`base` is the static no-tap intercept plus the book's tap-rate offset and `slope` the static
readout slope; k = 0 is the static readout itself. The probability is averaged over the word's
strength posterior at the present. `shift` and `decay` are fitted on (present, occurrence)
pairs of the reading log with the static fits at each present held fixed; the ridge penalty
of every other parameter pulls both to 0 (with little data a repeat reads like a first meeting).
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from leveler.learner.comparison_models import REGULARIZATION
from leveler.rewrite.sections import SECTION_LENGTH_EOJEOL
from leveler.text.lexicon.table import Resolved

# How far back in the text a use of a lemma counts towards k: one section's length (the
# retelling's configured section size), the same for every book.
REPEAT_WINDOW_EOJEOL = SECTION_LENGTH_EOJEOL


@dataclass(frozen=True)
class RepeatCurve:
    shift: float = 0.0  # added to the no-tap logit per log(1 + k)
    decay: float = 0.0  # the readout slope is scaled by (1 + k) ** decay


@dataclass(frozen=True)
class ReadingTerms:
    """The static no-tap readout of some rows (one word in one book each): the posterior
    weight of each strength quadrature node, the strength there, the base logit and the slope."""

    posterior: np.ndarray  # (rows, nodes), each row sums to 1
    strengths: np.ndarray  # (rows, nodes)
    base: np.ndarray  # (rows,)
    slope: np.ndarray  # (rows,): one value per row, so rows of different fits can be stacked

    def __len__(self) -> int:
        return len(self.base)

    def take(self, rows: np.ndarray | Sequence[int]) -> ReadingTerms:
        rows = np.asarray(rows, dtype=int)
        return ReadingTerms(
            self.posterior[rows], self.strengths[rows], self.base[rows], self.slope[rows]
        )

    @staticmethod
    def stacked(parts: Sequence[ReadingTerms]) -> ReadingTerms:
        return ReadingTerms(
            *(np.concatenate([getattr(part, name) for part in parts]) for name in _FIELDS)
        )


_FIELDS = ("posterior", "strengths", "base", "slope")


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


def no_tap_probability(
    terms: ReadingTerms, counts: np.ndarray | Sequence[int], curve: RepeatCurve
) -> np.ndarray:
    """P(no tap) of each row at its repeat count `counts` (k), averaged over the posterior."""
    logits, _ = _logits(terms, np.asarray(counts, dtype=float), curve)
    return np.einsum("rn,rn->r", terms.posterior, expit(logits))


def _logits(
    terms: ReadingTerms, counts: np.ndarray, curve: RepeatCurve
) -> tuple[np.ndarray, np.ndarray]:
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
    tapped: np.ndarray | Sequence[bool],
    initial: RepeatCurve | None = None,
) -> RepeatCurve:
    """Fit shift and decay on pairs: each row's static terms (from the fit at its present), its
    repeat count and whether the occurrence was tapped. `initial` warm-starts the search."""
    counts = np.asarray(counts, dtype=float)
    not_tapped = 1.0 - np.asarray(tapped, dtype=float)
    if not len(counts):
        return RepeatCurve()
    start = initial or RepeatCurve()

    def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
        curve = RepeatCurve(*parameters)
        logits, log_repeats = _logits(terms, counts, curve)
        sigma = expit(logits)
        probability = np.clip(np.einsum("rn,rn->r", terms.posterior, sigma), 1e-12, 1 - 1e-12)
        log_likelihood = not_tapped * np.log(probability) + (1 - not_tapped) * np.log1p(
            -probability
        )
        # d(-log likelihood)/d probability, then through the posterior average of sigmoids
        outer = -(not_tapped / probability - (1 - not_tapped) / (1 - probability))
        weighted = terms.posterior * sigma * (1 - sigma)  # (rows, nodes)
        scale = np.exp(curve.decay * log_repeats)
        d_shift = weighted.sum(axis=1) * log_repeats
        d_decay = (weighted * terms.strengths).sum(axis=1) * terms.slope * scale * log_repeats
        gradient = np.array([outer @ d_shift, outer @ d_decay])
        return (
            -log_likelihood.sum() + 0.5 * REGULARIZATION * (parameters @ parameters),
            gradient + REGULARIZATION * parameters,
        )

    fit = minimize(objective, np.array([start.shift, start.decay]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(f"repeat curve fit failed: {fit.message}")
    return RepeatCurve(float(fit.x[0]), float(fit.x[1]))
