"""The repeat curve: how a word's earlier uses change its reading outcome.

An occurrence m of a word has k = `repeat_counts`: the uses of the same lemma within one
section's length of text before m (`REPEAT_WINDOW_EOJEOL`), read or not, section and chapter
breaks ignored. It has u = the earlier meetings of the word, in any book, that passed without an
opening (lasting_count.py). With strength s, the reading scale at m is

    logit P(no tap at m | s)          = v = base + shift * log(1 + k) + lasting * log(1 + u)
                                            + slope * (1 + k) ** decay * s
    logit P(check or no tap at m | s) = v + check_width

`base` is minus the no-tap threshold plus the book's tap-rate offset, `slope` the readout slope
and `check_width` the distance between the two thresholds. `shift`, `lasting` and `decay` are
parameters of the static strength model (strength_models.py), fitted together with everything else:
every reading outcome enters that likelihood at its own k and u, so a repeat is never read as a
first meeting, and a no-tap at a high k (decay < 0) says less about s. A forecast averages these
probabilities over the word's strength posterior. Repeat counts above `REPEAT_COUNT_CAP` are read as
the cap, in the fit and in forecasts alike; the lasting count has no cap.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Collection, Container, Iterable, Sequence
from dataclasses import dataclass, fields
from typing import NamedTuple

import numpy as np

from leveler.learner.ordered_readout import ordered_probabilities
from leveler.learner.own_words import is_own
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

    shift: float  # added to the reading scale (both outcome logits) per log(1 + k)
    lasting: float  # the same per log(1 + u)
    decay: float  # the readout slope is scaled by (1 + k) ** decay

    def __setstate__(self, state: dict) -> None:
        """Refuses a stored fit made when the model had other parameters."""
        expected = {field.name for field in fields(self)}
        if state.keys() != expected:
            raise ValueError(
                f"this stored fit is of another version of the learner model: its repeat terms are "
                f"{sorted(state)}, this version's are {sorted(expected)}. It must be fitted again"
            )
        self.__dict__.update(state)


@dataclass(frozen=True)
class ReadingTerms:
    """The reading readout of some rows (one word in one book each) before its earlier uses:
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
    """A content unit or an own word of the book (own_words.py), the eojeol it starts in, counted
    through its text, and whether that place of the text was read."""

    unit: Resolved
    eojeol: int
    read: bool


@dataclass(frozen=True)
class TextUnits:
    """The units of a text that are forecast, placed from its start, and its length in eojeol."""

    units: tuple[PlacedUnit, ...]
    eojeol: int

    def only(self, lemmas: Collection[str]) -> TextUnits:
        """The text with only the units of `lemmas` and the book's own words left (a planned
        section: its kept words, and its names, which stay)."""
        return TextUnits(
            tuple(u for u in self.units if is_own(u.unit.word) or u.unit.lemma in lemmas),
            self.eojeol,
        )

    def with_read(self, eojeol: Container[int]) -> TextUnits:
        """The text with exactly the units that start in one of `eojeol` read."""
        units = tuple(placed._replace(read=placed.eojeol in eojeol) for placed in self.units)
        return TextUnits(units, self.eojeol)


def units_before(texts: Iterable[TextUnits]) -> tuple[PlacedUnit, ...]:
    """What a text is scored after: the units of the consecutive texts before it, given the nearest
    first, that one of its counts reaches: those within `REPEAT_WINDOW_EOJEOL` of its start
    (`repeat_counts`) and all after the last unit read (`lasting_count.passed_counts`). In reading
    order and placed from the text's start (negative: -1 is the last eojeol before it). No more of
    `texts` is asked for than that takes."""
    found: list[PlacedUnit] = []
    end = 0  # eojeol from the start of the text scored back to the end of this one
    for text in texts:
        start = -end - text.eojeol
        found[:0] = [unit._replace(eojeol=start + unit.eojeol) for unit in text.units]
        end += text.eojeol
        if end >= REPEAT_WINDOW_EOJEOL and any(unit.read for unit in text.units):
            break
    last_read = max((index for index, unit in enumerate(found) if unit.read), default=-1)
    return tuple(
        unit
        for index, unit in enumerate(found)
        if index > last_read or unit.eojeol >= -REPEAT_WINDOW_EOJEOL
    )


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
    terms: ReadingTerms,
    counts: np.ndarray | Sequence[int],
    passed: np.ndarray | Sequence[int],
    curve: RepeatCurve,
) -> np.ndarray:
    """(rows, 3): P(tap), P(check), P(no tap) of each row at its repeat count `counts` (k) and its
    lasting count `passed` (u), averaged over the posterior."""
    counts, passed = np.asarray(counts, dtype=float), np.asarray(passed, dtype=float)
    if counts.shape != (len(terms),) or passed.shape != (len(terms),):
        raise ValueError(
            f"{len(terms)} rows need as many repeat counts and lasting counts, got "
            f"{counts.shape} and {passed.shape}"
        )
    by_node = ordered_probabilities(
        _logits(terms, counts, passed, curve), terms.check_width[:, None]
    )
    return np.einsum("rn,rno->ro", terms.posterior, by_node)


def _logits(
    terms: ReadingTerms, counts: np.ndarray, passed: np.ndarray, curve: RepeatCurve
) -> np.ndarray:
    """The no-tap logit of each row at each strength node (k capped at `REPEAT_COUNT_CAP`)."""
    log_repeats = np.log1p(np.minimum(counts, REPEAT_COUNT_CAP))
    scale = np.exp(curve.decay * log_repeats)  # (1 + k) ** decay
    fixed = terms.base + curve.shift * log_repeats + curve.lasting * np.log1p(passed)
    return fixed[:, None] + (terms.slope * scale)[:, None] * terms.strengths
