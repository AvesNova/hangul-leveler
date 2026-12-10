"""How hard a section is for the learner, and whether it meets the rewrite budget.

Every content unit gets its expected tap, 1 - P(no tap), from the learner model at its
appearance in the section (the section is one scoring window, as in the reader). Each unit is
placed on the eojeol it starts in, so expected taps become a sequence over the section's eojeol.

The budget (docs/SPEC.md, Rewriter, Budgets) has three levels:

  section   expected taps per 100 eojeol inside a band [low, high]. 100 - rate is roughly the
            lexical coverage of the reading literature (95% minimum, 98% optimum for fiction);
            the default 1.5-3 is 97-98.5% coverage. Above the band is too hard; below it the
            rewrite has been made easier than it needs to be.
  paragraph any 50 consecutive eojeol: at most 2.5 expected taps (95% locally)
  clause    any 8 consecutive eojeol: at most 1 expected tap (no clusters of unknown words)

Windows slide across paragraph breaks, so a dense spot is caught wherever it falls. All numbers
are starting values, to be tuned against the owner's taps.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from leveler.text import tags
from leveler.text.lexicon.table import Resolved


class AnalysedUnit(Protocol):
    start: int  # character offset in its paragraph
    resolved: Resolved
    kind: str


AnalyseParagraphs = Callable[[list[str]], list[list[AnalysedUnit]]]
WindowReading = Callable[[list[Resolved]], list[float]]


@dataclass(frozen=True)
class WindowCap:
    eojeol: int
    taps: float  # most expected taps allowed in any window of `eojeol` consecutive eojeol


@dataclass(frozen=True)
class Budget:
    low: float = 1.5  # expected taps per 100 eojeol
    high: float = 3.0
    caps: tuple[WindowCap, ...] = (WindowCap(50, 2.5), WindowCap(8, 1.0))


@dataclass(frozen=True)
class WordTap:
    paragraph: int
    eojeol: int  # index of the eojeol it starts in, counted over the whole section
    surface: str
    lemma: str
    tap: float  # expected tap, 1 - P(no tap)


@dataclass(frozen=True)
class DenseSpot:
    """Consecutive windows over a cap, merged: eojeol [start, end) of the section."""

    cap: WindowCap
    start: int
    end: int
    peak: float  # the largest window sum inside
    paragraphs: tuple[int, ...]
    words: tuple[WordTap, ...]  # the words in the spot, hardest first


@dataclass(frozen=True)
class Problem:
    kind: str  # too_hard | too_easy | dense
    message: str
    spot: DenseSpot | None = None


@dataclass
class Difficulty:
    paragraphs: list[str]
    paragraph_starts: list[int]  # eojeol index where each paragraph starts
    taps: np.ndarray  # expected taps per eojeol of the section
    words: list[WordTap] = field(default_factory=list)

    @property
    def eojeol(self) -> int:
        return len(self.taps)

    @property
    def expected_taps(self) -> float:
        return float(self.taps.sum())

    @property
    def rate(self) -> float:
        """Expected taps per 100 eojeol."""
        return 100 * self.expected_taps / self.eojeol if self.eojeol else 0.0

    def window_sums(self, size: int) -> np.ndarray:
        """Expected taps in every window of `size` eojeol (the whole section if shorter)."""
        size = min(size, self.eojeol)
        if size == 0:
            return np.zeros(0)
        cumulative = np.concatenate([[0.0], np.cumsum(self.taps)])
        return cumulative[size:] - cumulative[:-size]

    def window_max(self, size: int) -> float:
        sums = self.window_sums(size)
        return float(sums.max()) if len(sums) else 0.0

    def paragraph_of(self, eojeol: int) -> int:
        return int(np.searchsorted(self.paragraph_starts, eojeol, side="right") - 1)

    def dense_spots(self, cap: WindowCap) -> list[DenseSpot]:
        size = min(cap.eojeol, self.eojeol)
        sums = self.window_sums(size)
        over = np.flatnonzero(sums > cap.taps + 1e-9)
        spots = []
        for run in np.split(over, np.flatnonzero(np.diff(over) > 1) + 1) if len(over) else []:
            start, end = int(run[0]), int(run[-1]) + size
            words = sorted((w for w in self.words if start <= w.eojeol < end), key=lambda w: -w.tap)
            spots.append(
                DenseSpot(
                    cap,
                    start,
                    end,
                    float(sums[run].max()),
                    tuple(range(self.paragraph_of(start), self.paragraph_of(end - 1) + 1)),
                    tuple(words),
                )
            )
        return spots

    def problems(self, budget: Budget) -> list[Problem]:
        found = []
        if self.rate > budget.high:
            found.append(
                Problem(
                    "too_hard",
                    f"{self.rate:.2f} expected taps per 100 eojeol; the band is "
                    f"{budget.low:g}-{budget.high:g}",
                )
            )
        elif self.rate < budget.low:
            found.append(
                Problem(
                    "too_easy",
                    f"{self.rate:.2f} expected taps per 100 eojeol; the band is "
                    f"{budget.low:g}-{budget.high:g}",
                )
            )
        for cap in budget.caps:
            for spot in self.dense_spots(cap):
                found.append(
                    Problem(
                        "dense",
                        f"{spot.peak:.2f} expected taps within {cap.eojeol} eojeol "
                        f"(at most {cap.taps:g})",
                        spot,
                    )
                )
        return found

    def hardest(self, count: int = 20) -> list[tuple[str, float, int]]:
        """(lemma, expected taps summed over its occurrences, occurrences), hardest first."""
        totals: dict[str, list[float]] = {}
        for word in self.words:
            totals.setdefault(word.lemma, []).append(word.tap)
        ranked = sorted(totals.items(), key=lambda item: -sum(item[1]))
        return [(lemma, sum(taps), len(taps)) for lemma, taps in ranked[:count]]


class SectionScorer:
    """Scores section text with one analysis and one learner model (the reader's)."""

    def __init__(self, analyse: AnalyseParagraphs, window_reading: WindowReading):
        self.analyse = analyse
        self.window_reading = window_reading

    def difficulty(self, paragraphs: Sequence[str]) -> Difficulty:
        paragraphs = list(paragraphs)
        analysed = self.analyse(paragraphs)
        starts = []
        group_starts = []  # per paragraph: character offset of each eojeol
        count = 0
        for paragraph in paragraphs:
            starts.append(count)
            offsets = [index for index in range(len(paragraph)) if _starts_word(paragraph, index)]
            group_starts.append(offsets)
            count += len(offsets)
        placed = []
        for number, units in enumerate(analysed):
            offsets = group_starts[number]
            for unit in units:
                if unit.kind != tags.KIND_CONTENT:
                    continue
                local = max(0, int(np.searchsorted(offsets, unit.start, side="right")) - 1)
                placed.append((number, starts[number] + local, unit))
        no_tap = self.window_reading([unit.resolved for _, _, unit in placed])
        taps = np.zeros(count)
        words = []
        for (number, position, unit), probability in zip(placed, no_tap, strict=True):
            taps[position] += 1 - probability
            paragraph = paragraphs[number]
            end = max((m.end for m in unit.resolved.unit.morphs), default=unit.start)
            words.append(
                WordTap(
                    number,
                    position,
                    paragraph[unit.start : end],
                    unit.resolved.lemma,
                    1 - probability,
                )
            )
        return Difficulty(paragraphs, starts, taps, words)


def _starts_word(text: str, index: int) -> bool:
    return not text[index].isspace() and (index == 0 or text[index - 1].isspace())
