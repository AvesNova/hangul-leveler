"""The repeat curve: how a word's recent uses in the text change its reading outcome.

An occurrence m of a word has k = `repeat_counts`: the uses of the same lemma within one
section's length of text before m (`REPEAT_WINDOW_EOJEOL`), read or not, section and chapter
breaks ignored. With strength s, the reading scale at m is

    logit P(no tap at m | s)          = v = base + shift * log(1 + k)
                                            + slope * (1 + k) ** decay * s
    logit P(check or no tap at m | s) = v + check_width

`base` is minus the no-tap threshold plus the book's tap-rate offset, `slope` the readout slope
and `check_width` the distance between the two thresholds; k = 0 is a first meeting. `shift`
and `decay` are parameters of the static strength model (strength_models.py), fitted together
with everything else: every reading outcome enters that likelihood at its own k, so a repeat is
never read as a first meeting, and a no-tap at a high k (decay < 0) says less about s. A
forecast averages these probabilities over the word's strength posterior. Counts above
`REPEAT_COUNT_CAP` are read as the cap, in the fit and in forecasts alike.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from leveler.learner.ordered_readout import NO_TAP_INDEX, ordered_probabilities
from leveler.rewrite.sections import SECTION_LENGTH_EOJEOL
from leveler.text.lexicon.table import Resolved

# How far back in the text a use of a lemma counts towards k: one section's length (the
# retelling's configured section size), the same for every book.
REPEAT_WINDOW_EOJEOL = SECTION_LENGTH_EOJEOL
# The ridge penalty of the learner model's fits (this curve and strength_models.py): a
# N(0, 1 / REGULARIZATION) prior on every parameter.
REGULARIZATION = 2.0
# The largest repeat count told apart: a word used this often within one section's length is
# read the same with more uses. Higher counts are read as the cap.
REPEAT_COUNT_CAP = 30


@dataclass(frozen=True)
class RepeatCurve:
    """The repeat terms of the reading scale (see the module docstring)."""

    shift: float = 0.0  # added to the reading scale (both outcome logits) per log(1 + k)
    decay: float = 0.0  # the readout slope is scaled by (1 + k) ** decay


@dataclass(frozen=True)
class ReadingTerms:
    """The reading readout of some rows (one word in one book each) before its repeat count:
    the posterior weight of each strength quadrature node, the strength there, the base no-tap
    logit, the slope and the check width (the distance between the two outcome thresholds)."""

    posterior: np.ndarray  # (rows, nodes), each row sums to 1
    strengths: np.ndarray  # (rows, nodes)
    base: np.ndarray  # (rows,)
    slope: np.ndarray  # (rows,)
    check_width: np.ndarray  # (rows,), positive

    def __len__(self) -> int:
        return len(self.base)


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


def repeat_counts(words: Sequence[str], eojeol: Sequence[int], first: int = 0) -> list[int]:
    """k of each occurrence from index `first` on: the earlier occurrences of its distinct word
    that start at most `REPEAT_WINDOW_EOJEOL` eojeol before it. `words` and `eojeol` are a text's
    occurrences in reading order with the eojeol each starts in (non-decreasing); the ones
    before `first` only count. The one count used by the fit, the rewrite loop and the reader."""
    seen: dict[str, list[int]] = {}
    counts = []
    for index, (word, position) in enumerate(zip(words, eojeol, strict=True)):
        uses = seen.setdefault(word, [])
        if index >= first:
            counts.append(len(uses) - bisect_left(uses, position - REPEAT_WINDOW_EOJEOL))
        uses.append(position)
    return counts


def outcome_probabilities(
    terms: ReadingTerms, counts: np.ndarray | Sequence[int], curve: RepeatCurve
) -> np.ndarray:
    """(rows, 3): P(tap), P(check), P(no tap) of each row at its repeat count `counts` (k),
    averaged over the posterior."""
    logits = _logits(terms, np.asarray(counts, dtype=float), curve)
    by_node = ordered_probabilities(logits, terms.check_width[:, None])
    return np.einsum("rn,rno->ro", terms.posterior, by_node)


def no_tap_probability(
    terms: ReadingTerms, counts: np.ndarray | Sequence[int], curve: RepeatCurve
) -> np.ndarray:
    """P(no tap) of each row at its repeat count `counts` (k): the gloss stays closed."""
    return outcome_probabilities(terms, counts, curve)[:, NO_TAP_INDEX]


def _logits(terms: ReadingTerms, counts: np.ndarray, curve: RepeatCurve) -> np.ndarray:
    """The no-tap logit of each row at each strength node (k capped at `REPEAT_COUNT_CAP`)."""
    log_repeats = np.log1p(np.minimum(counts, REPEAT_COUNT_CAP))
    scale = np.exp(curve.decay * log_repeats)  # (1 + k) ** decay
    logits = (
        terms.base[:, None]
        + curve.shift * log_repeats[:, None]
        + (terms.slope * scale)[:, None] * terms.strengths
    )
    return logits
