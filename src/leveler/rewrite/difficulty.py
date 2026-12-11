"""How hard a section is for the learner, and whether it meets the rewrite budget.

Every content unit gets its expected tap, 1 - P(no tap), from the learner model at its
appearance in the section (the section is one scoring window, as in the reader). Each unit is
placed on the eojeol it starts in, so expected taps become a sequence over the section's eojeol.

The budget (docs/SPEC.md, Rewriter, Budgets) has three levels:

  section   expected taps per 100 eojeol inside a band [low, high], default 2.5-4.5. There
            are about 0.95 content words per eojeol, and in English about half of running words
            are function words, so 3.5 per 100 eojeol is roughly 98% coverage of running words
            (the fiction literature: 95% minimum, 98% optimum). The owner's first rewritten
            sections: 4.6 per 100 read as "a touch too hard" with moments of flow, 7.3 as "too
            hard but passable" (2026-12-11).
  paragraph any 50 consecutive eojeol: at most 3.5 expected taps
  clause    any 8 consecutive eojeol: at most 1.2 expected taps (no clusters of unknown words)
  glosses   inline English glosses: about 1.5 glossed words per 100 eojeol, at most 2.5, and
            no two within 8 eojeol; each glossed occurrence counts as GLOSS_TAP_COST of a tap

Windows slide across paragraph breaks, so a dense spot is caught wherever it falls. All numbers
are starting values, to be tuned against the owner's taps.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol

import numpy as np

from leveler.text import tags
from leveler.text.lexicon.table import Resolved

from .marks import CUE, CUE_TAP_SHARE, GLOSS, GLOSS_TAP_COST, GLOSS_TEXT, read_marks, support_at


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
class Band:
    low: float  # expected taps per 100 eojeol
    high: float
    caps: tuple[WindowCap, ...]  # wide (paragraph) first, then narrow (clause)


@dataclass(frozen=True)
class Budget:
    """`target` is what the rewriter is told; `accept` is looser and hidden from it: repairs
    stop once a section is inside it, so the rewriter aims at the target without being sent
    back for small misses."""

    target: Band = Band(2.5, 4.5, (WindowCap(50, 3.5), WindowCap(8, 1.2)))
    accept: Band = Band(2.0, 5.5, (WindowCap(50, 4.5), WindowCap(8, 1.6)))
    # Inline English glosses, in glossed words per 100 eojeol: the rewriter is told the target
    # and the cap; above the cap, or two glossed words closer than `gloss_spacing_eojeol`, is a
    # problem.
    gloss_rate_target: float = 1.5
    gloss_rate_cap: float = 2.5
    gloss_spacing_eojeol: int = 8
    # The editor's pass for naturalness tends to make a section harder (it brings back the
    # source's wording), so the rewriter aims this fraction of every band and cap, and only the
    # edit is judged against the full bands.
    rewriter_aim: float = 0.85

    def for_rewriter(self) -> Budget:
        """The budget the rewriter writes and repairs against: every band and cap scaled by
        `rewriter_aim` (the gloss limits stay as they are)."""
        return replace(
            self,
            target=_scaled(self.target, self.rewriter_aim),
            accept=_scaled(self.accept, self.rewriter_aim),
            rewriter_aim=1.0,
        )


def _scaled(band: Band, factor: float) -> Band:
    caps = tuple(WindowCap(cap.eojeol, round(cap.taps * factor, 2)) for cap in band.caps)
    return Band(round(band.low * factor, 2), round(band.high * factor, 2), caps)


@dataclass(frozen=True)
class WordTap:
    paragraph: int
    eojeol: int  # index of the eojeol it starts in, counted over the whole section
    surface: str
    lemma: str
    tap: float  # expected tap as counted: 1 - P(no tap), reduced for a cue, fixed for a gloss
    model_tap: float  # 1 - P(no tap) from the learner model, before any support mark
    support: str = ""  # cue | gloss (marks.py) | empty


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
    kind: str  # too_hard | too_easy | dense | glosses | gloss_spacing
    message: str
    spot: DenseSpot | None = None
    paragraphs: tuple[int, ...] = ()  # where it is (from 0), for a dense spot or close glosses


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
        """What falls outside the acceptance band; messages state the target."""
        target, accept = budget.target, budget.accept
        band = f"the target is {target.low:g}-{target.high:g}"
        found = []
        if self.rate > accept.high:
            found.append(
                Problem("too_hard", f"{self.rate:.2f} expected taps per 100 eojeol; {band}")
            )
        elif self.rate < accept.low:
            found.append(
                Problem("too_easy", f"{self.rate:.2f} expected taps per 100 eojeol; {band}")
            )
        found += self.gloss_problems(budget)
        for accepted, aimed in zip(accept.caps, target.caps, strict=True):
            for spot in self.dense_spots(accepted):
                found.append(
                    Problem(
                        "dense",
                        f"{spot.peak:.2f} expected taps within {aimed.eojeol} eojeol "
                        f"(aim for at most {aimed.taps:g})",
                        spot,
                        spot.paragraphs,
                    )
                )
        return found

    def gloss_problems(self, budget: Budget) -> list[Problem]:
        """Too many glossed words for the section's length, and glossed words too close."""
        glossed = self.supported(GLOSS)
        found = []
        rate = 100 * len(glossed) / self.eojeol if self.eojeol else 0.0
        if rate > budget.gloss_rate_cap + 1e-9:
            found.append(
                Problem(
                    "glosses",
                    f"{len(glossed)} English glosses, {rate:.1f} per 100 eojeol; at most "
                    f"{budget.gloss_rate_cap:g} per 100 (about {budget.gloss_rate_target:g} is "
                    "right)",
                )
            )
        for first, second in zip(glossed, glossed[1:], strict=False):
            if second.eojeol - first.eojeol < budget.gloss_spacing_eojeol:
                found.append(
                    Problem(
                        "gloss_spacing",
                        f"the English glosses of {first.surface} and {second.surface} are "
                        f"{second.eojeol - first.eojeol} eojeol apart; keep glossed words at "
                        f"least {budget.gloss_spacing_eojeol} apart",
                        paragraphs=tuple(sorted({first.paragraph, second.paragraph})),
                    )
                )
        return found

    def paragraph_taps(self) -> list[float]:
        """Expected taps in each paragraph."""
        ends = [*self.paragraph_starts[1:], self.eojeol]
        return [
            float(self.taps[start:end].sum())
            for start, end in zip(self.paragraph_starts, ends, strict=True)
        ]

    def paragraph_eojeol(self) -> list[int]:
        ends = [*self.paragraph_starts[1:], self.eojeol]
        return [end - start for start, end in zip(self.paragraph_starts, ends, strict=True)]

    def supported(self, kind: str) -> list[WordTap]:
        return [w for w in self.words if w.support == kind]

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
        """Difficulty of paragraphs that may hold support marks (marks.py); the returned
        paragraphs and word positions are those of the published text."""
        marked = [read_marks(paragraph) for paragraph in paragraphs]
        paragraphs = [plain for plain, _ in marked]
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
        glossed = set()  # (paragraph, start) of the glosses already placed
        for number, units in enumerate(analysed):
            offsets = group_starts[number]
            for unit in units:
                support = support_at(marked[number][1], unit.start)
                if unit.kind != tags.KIND_CONTENT or (support and support.kind == GLOSS_TEXT):
                    continue
                if support and support.kind == GLOSS:
                    # a glossed word analysed as several units is one glossed word
                    if (number, support.start) in glossed:
                        continue
                    glossed.add((number, support.start))
                local = max(0, int(np.searchsorted(offsets, unit.start, side="right")) - 1)
                placed.append(
                    (number, starts[number] + local, unit, support.kind if support else "")
                )
        no_tap = self.window_reading([unit.resolved for _, _, unit, _ in placed])
        taps = np.zeros(count)
        words = []
        for (number, position, unit, support), probability in zip(placed, no_tap, strict=True):
            model_tap = 1 - probability
            counted = {CUE: model_tap * CUE_TAP_SHARE, GLOSS: GLOSS_TAP_COST}.get(
                support, model_tap
            )
            taps[position] += counted
            paragraph = paragraphs[number]
            end = max((m.end for m in unit.resolved.unit.morphs), default=unit.start)
            words.append(
                WordTap(
                    number,
                    position,
                    paragraph[unit.start : end],
                    unit.resolved.lemma,
                    counted,
                    model_tap,
                    support,
                )
            )
        return Difficulty(paragraphs, starts, taps, words)


def _starts_word(text: str, index: int) -> bool:
    return not text[index].isspace() and (index == 0 or text[index - 1].isspace())
