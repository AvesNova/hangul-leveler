"""How hard a section is for the learner, and whether it meets the rewrite budget.

Every content unit gets its expected tap, 1 - P(no tap), from the learner model at its
appearance in the section (the section is one scoring window, as in the reader). Each unit is
placed on the eojeol it starts in, so expected taps become a sequence over the section's eojeol.

The budget (docs/SPEC.md, Rewriter, Budgets) has three levels:

  section   expected taps per 100 eojeol inside a band [low, high], default 3-6. There are
            about 0.95 content words per eojeol, and in English about half of running words
            are function words, so 5 per 100 eojeol is roughly 97.5% coverage of running words
            (the fiction literature: 95% minimum, 98% optimum). The owner read The Hand in the
            Darkness at about 17 per 100 (~91%) and found it a little too hard. Below the band
            the rewrite has been made easier than it needs to be.
  paragraph any 50 consecutive eojeol: at most 5 expected taps
  clause    any 8 consecutive eojeol: at most 1.5 expected taps (no clusters of unknown words)
  glosses   at most 2 inline English glosses per section (they are not counted as taps)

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

from .marks import CUE, CUE_TAP_SHARE, GLOSS, GLOSS_TEXT, read_marks, support_at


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

    target: Band = Band(3.0, 6.0, (WindowCap(50, 5.0), WindowCap(8, 1.5)))
    accept: Band = Band(2.0, 7.0, (WindowCap(50, 6.0), WindowCap(8, 2.0)))
    english_glosses: int = 2  # most inline English glosses per section
    # The editor's pass for naturalness tends to make a section harder (it brings back the
    # source's wording), so the rewriter aims this fraction of every band and cap, and only the
    # edit is judged against the full bands.
    rewriter_aim: float = 0.85

    def for_rewriter(self) -> Budget:
        """The budget the rewriter writes and repairs against: every band and cap scaled by
        `rewriter_aim`."""
        return Budget(
            _scaled(self.target, self.rewriter_aim),
            _scaled(self.accept, self.rewriter_aim),
            self.english_glosses,
            1.0,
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
    tap: float  # expected tap as counted: 1 - P(no tap), reduced for a cue, 0 for a gloss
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
    kind: str  # too_hard | too_easy | dense | glosses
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
        glosses = len(self.supported(GLOSS))
        if glosses > budget.english_glosses:
            found.append(
                Problem(
                    "glosses",
                    f"{glosses} English glosses; at most {budget.english_glosses} per section",
                )
            )
        for accepted, aimed in zip(accept.caps, target.caps, strict=True):
            for spot in self.dense_spots(accepted):
                found.append(
                    Problem(
                        "dense",
                        f"{spot.peak:.2f} expected taps within {aimed.eojeol} eojeol "
                        f"(aim for at most {aimed.taps:g})",
                        spot,
                    )
                )
        return found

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
        for number, units in enumerate(analysed):
            offsets = group_starts[number]
            for unit in units:
                support = support_at(marked[number][1], unit.start)
                if unit.kind != tags.KIND_CONTENT or (support and support.kind == GLOSS_TEXT):
                    continue
                local = max(0, int(np.searchsorted(offsets, unit.start, side="right")) - 1)
                placed.append(
                    (number, starts[number] + local, unit, support.kind if support else "")
                )
        no_tap = self.window_reading([unit.resolved for _, _, unit, _ in placed])
        taps = np.zeros(count)
        words = []
        for (number, position, unit, support), probability in zip(placed, no_tap, strict=True):
            model_tap = 1 - probability
            counted = {CUE: model_tap * CUE_TAP_SHARE, GLOSS: 0.0}.get(support, model_tap)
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
