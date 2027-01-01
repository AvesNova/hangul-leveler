"""How hard a section is for the learner, and whether it meets the rewrite budget.

Every content unit and every own word of the book (its names and invented words,
learner/own_words.py) gets its expected tap, 1 - P(no tap), from the learner model at its repeat
count. Own words count in every sum below (the section's rate, the windows), but no word-by-word
list holds them (`Difficulty.words`): a name must stay, so its taps are a fixed cost of the section
and it is never a word to replace, keep or ease.

A tap here is a gloss opening: the learner model's reading outcome is three-way (lookup, check, no
tap; learner/ordered_readout.py), and the gloss is opened on a lookup or on a check ("just
checking": not totally sure), so an expected tap is P(lookup) + P(check) and every budget below
counts lookups plus checks. Its earlier uses are counted as the reader counts them, the
text before the section included (`SectionScorer.units_before`): those within one section's length
(the repeat count, `learner/repeat_curve.py`), and all meetings that were passed without an opening
or will have been when the reader gets there (the lasting count, `learner/lasting_count.py`).
Each unit is placed on the eojeol it starts in, so expected taps become a sequence
over the section's eojeol.

The budget (docs/SPEC.md, Rewriter, Budgets) has three levels:

  section   expected taps per 100 eojeol inside a band [low, high], default 2.6-4.6. There
            are about 0.95 content words per eojeol, and in English about half of running words
            are function words, so 3.5 per 100 eojeol is roughly 98% coverage of running words
            (the fiction literature: 95% minimum, 98% optimum). The owner's first rewritten
            sections: 4.6 per 100 read as "a touch too hard" with moments of flow, 7.3 as "too
            hard but passable" (2026-12-11).
  paragraph any 50 consecutive eojeol: at most 3.5 expected taps
  clause    any 8 consecutive eojeol: at most 1.2 expected taps (no clusters of unknown words)
  glosses   none: an inline English gloss (marks.py) is a problem

A finished section is placed in one of four levels (`Difficulty.level`): below, at, above or
far above the learner's level. It is published whatever its level; the level is a record of
where its difficulty lies.

Windows slide across paragraph breaks, so a dense spot is caught wherever it falls. All numbers
are starting values, to be tuned against the owner's taps.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from math import ceil
from typing import Protocol

import numpy as np

from leveler.learner.own_words import as_read, is_own
from leveler.learner.repeat_curve import (
    PlacedUnit,
    TextUnits,
    units_before,
)
from leveler.text import tags
from leveler.text.lexicon.table import Resolved

from .marks import GLOSS, GLOSS_TEXT, read_marks, support_at


class AnalysedUnit(Protocol):
    start: int  # character offset in its paragraph
    resolved: Resolved
    kind: str


AnalyseParagraphs = Callable[[list[str]], list[list[AnalysedUnit]]]
# (units before, units) -> the no-tap probability (gloss not opened: neither a lookup nor a
# check) of each of `units`, placed from the text's start, read after the units before it
# (StrengthLearner.forecast_reading)
ForecastReading = Callable[[Sequence[PlacedUnit], Sequence[PlacedUnit]], list[float]]
# a section's id -> the share of it, from its start, that the learner model knows was read
ReadShare = Callable[[str], Fraction]
NOT_READ = Fraction(0)


@dataclass(frozen=True)
class WindowCap:
    eojeol: int
    taps: float  # most expected taps allowed in any window of `eojeol` consecutive eojeol


@dataclass(frozen=True)
class Band:
    low: float  # expected taps per 100 eojeol
    high: float
    caps: tuple[WindowCap, ...]  # wide (paragraph) first, then narrow (clause)


BELOW_LEVEL = "below level"
AT_LEVEL = "at level"
ABOVE_LEVEL = "above level"
FAR_ABOVE_LEVEL = "far above level"


@dataclass(frozen=True)
class Budget:
    """`target` is what the rewriter is told; `accept` is looser and hidden from it. The passes
    steer by `accept`, not `target`, when they pick what to ease (an ease lists words only for a
    rate over `accept.high` or a stretch over its widest cap, planned.ease_points), so the
    rewriter aims at the target without being sent back for small misses. The section's level
    (`Difficulty.level`) is judged against `accept`, and `far_rate` and `far_stretch` mark the
    level far above it."""

    target: Band = Band(2.6, 4.6, (WindowCap(50, 3.5), WindowCap(8, 1.2)))
    accept: Band = Band(2.1, 5.6, (WindowCap(50, 4.5), WindowCap(8, 3.0)))
    far_rate: float = 7.0  # a section rate over this is far above level
    far_stretch: WindowCap = WindowCap(50, 9.0)  # any window over its taps is far above level
    # Set for the former editor's pass, which made a section harder (it brought back the
    # source's wording): the rewriter aims at this fraction of every band and cap, and only
    # the section's level is judged against the full budget.
    rewriter_aim: float = 0.85

    def for_rewriter(self) -> Budget:
        """The budget the rewriter writes and eases against: every band, cap and far mark
        scaled by `rewriter_aim`."""
        return replace(
            self,
            target=_scaled(self.target, self.rewriter_aim),
            accept=_scaled(self.accept, self.rewriter_aim),
            far_rate=round(self.far_rate * self.rewriter_aim, 2),
            far_stretch=WindowCap(
                self.far_stretch.eojeol, round(self.far_stretch.taps * self.rewriter_aim, 2)
            ),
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
    tap: float  # expected tap (gloss opening: lookup or check): 1 - P(no tap)
    support: str = ""  # gloss (marks.py) | empty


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
    paragraphs: tuple[int, ...] = ()  # where it is (from 0), for a dense spot or glosses


@dataclass
class Difficulty:
    paragraphs: list[str]
    paragraph_starts: list[int]  # eojeol index where each paragraph starts
    taps: np.ndarray  # expected taps (gloss openings) per eojeol of the section
    words: list[WordTap] = field(default_factory=list)  # the content words, without own words
    own_word_taps: float = 0.0  # the part of `taps` that is of the book's own words

    @property
    def eojeol(self) -> int:
        return len(self.taps)

    @property
    def expected_taps(self) -> float:
        """Expected gloss openings of the section: lookups plus checks."""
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

    def level(self, budget: Budget) -> str:
        """Where the section's difficulty lies: far above level (the section rate over
        `far_rate` or a `far_stretch` window over its taps), above level (the rate over
        `accept.high` or a window over an `accept` cap), below level (the rate under
        `accept.low`), else at level. Inline glosses are not part of it."""
        far = budget.far_stretch
        if self.rate > budget.far_rate or self.window_max(far.eojeol) > far.taps + 1e-9:
            return FAR_ABOVE_LEVEL
        accept = budget.accept
        if self.rate > accept.high or any(self.dense_spots(cap) for cap in accept.caps):
            return ABOVE_LEVEL
        if self.rate < accept.low:
            return BELOW_LEVEL
        return AT_LEVEL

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
        found += self.gloss_problems()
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

    def gloss_problems(self) -> list[Problem]:
        """Any inline English gloss: rewrites use none."""
        glossed = self.supported(GLOSS)
        if not glossed:
            return []
        words = ", ".join(f"{w.surface} (paragraph {w.paragraph + 1})" for w in glossed)
        return [
            Problem(
                "glosses",
                f"English in brackets after {words}; write Korean only: keep the word where "
                "the context makes it guessable, or use a common word",
                paragraphs=tuple(sorted({w.paragraph for w in glossed})),
            )
        ]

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

    def __init__(
        self,
        book: str,
        analyse: AnalyseParagraphs,
        forecast_reading: ForecastReading,
        read_share: ReadShare,
        chapter_analysis: Callable[[int], AnalyseParagraphs] | None = None,
        counting_analysis: Callable[[int], AnalyseParagraphs] | None = None,
    ):
        """`book`: the source book, whose own words the names in the text are.
        `read_share`: of a section by its id (`sections.Section.id`), as read in the book the
        reader reads; it must know every section scored (`Library.read_shares`).
        `chapter_analysis`: the analysis of a source chapter's text (its names and invented terms
        as listed by the end of that chapter, as the reader shows its rewrite); None: one analysis
        for every chapter.
        `counting_analysis`: the analysis of a source chapter for counting where words stand in
        the whole book (`for_counting`); None: `chapter_analysis`."""
        self.book = book
        self.analyse = analyse
        self.forecast_reading = forecast_reading
        self.read_share = read_share
        self.chapter_analysis = chapter_analysis
        self.counting_analysis = counting_analysis

    def for_chapter(self, chapter: int) -> SectionScorer:
        """This scorer for text of source chapter `chapter` (see `__init__`)."""
        if self.chapter_analysis is None:
            return self
        return SectionScorer(
            self.book,
            self.chapter_analysis(chapter),
            self.forecast_reading,
            self.read_share,
            self.chapter_analysis,
            self.counting_analysis,
        )

    def for_counting(self, chapter: int) -> SectionScorer:
        """This scorer for counting the words of source chapter `chapter` among those of the
        whole book. A term list is made a chapter at a time, so the book's later chapters have
        no accepted list yet; the count reads them with the list so far, knowingly: a name not
        yet listed is counted as a word there. Every other use of a chapter beyond the list
        fails (`for_chapter`)."""
        if self.counting_analysis is None:
            return self.for_chapter(chapter)
        return SectionScorer(
            self.book,
            self.counting_analysis(chapter),
            self.forecast_reading,
            self.read_share,
            self.chapter_analysis,
            self.counting_analysis,
        )

    def content_units(self, paragraphs: Sequence[str]) -> list[list[Resolved]]:
        """The content units of each paragraph, in order, without the book's own words."""
        return [
            [unit.resolved for unit in units if unit.kind == tags.KIND_CONTENT]
            for units in self.analyse(list(paragraphs))
        ]

    def text_units(self, paragraphs: Sequence[str], read: Fraction) -> TextUnits:
        """The content units and own words of a text (its paragraphs), placed on the eojeol each
        starts in, as the reader analyses it; `read`: the share of the text that was read. For a
        section read in another wording than `paragraphs` (the source of a retelling) the place is
        where that share of them ends."""
        paragraphs = list(paragraphs)
        starts, group_starts, count = _eojeol_starts(paragraphs)
        placed = []
        for number, units in enumerate(self.analyse(paragraphs)):
            for unit in units:
                as_forecast = as_read(unit.resolved, unit.kind, self.book)
                if as_forecast is not None:
                    local = _eojeol_of(group_starts[number], unit.start)
                    placed.append(PlacedUnit(as_forecast, starts[number] + local, read=False))
        return TextUnits(tuple(placed), count).with_read(range(ceil(read * count)))

    def units_before(self, sections: Sequence[tuple[str, Sequence[str]]]) -> tuple[PlacedUnit, ...]:
        """What a text is scored after: the units before it that its words' counts of
        earlier uses reach (`repeat_curve.units_before`). `sections`: the sections before it in
        reading order, each its id and its paragraphs. Only those needed are analysed."""
        return units_before(
            self.text_units(paragraphs, self.read_share(section_id))
            for section_id, paragraphs in reversed(sections)
        )

    def difficulty(
        self,
        paragraphs: Sequence[str],
        before: Sequence[PlacedUnit],
        read: Fraction = NOT_READ,
    ) -> Difficulty:
        """Difficulty of paragraphs that may hold inline glosses (marks.py). `before` are the
        units of the text before this one (`units_before`), so their uses of a word here
        are among its earlier uses. `read`: the share of these paragraphs that was read already
        (nothing of a text that is being written)."""
        paragraphs = list(paragraphs)
        marks = [read_marks(paragraph) for paragraph in paragraphs]
        analysed = self.analyse(paragraphs)
        starts, group_starts, count = _eojeol_starts(paragraphs)
        placed = []
        glossed = set()  # (paragraph, start) of the glosses already placed
        for number, units in enumerate(analysed):
            offsets = group_starts[number]
            for unit in units:
                support = support_at(marks[number], unit.start)
                as_forecast = as_read(unit.resolved, unit.kind, self.book)
                if as_forecast is None or (support and support.kind == GLOSS_TEXT):
                    continue
                if support and support.kind == GLOSS:
                    # a glossed word analysed as several units is one glossed word
                    if (number, support.start) in glossed:
                        continue
                    glossed.add((number, support.start))
                local = _eojeol_of(offsets, unit.start)
                placed.append(
                    (
                        number,
                        starts[number] + local,
                        unit.start,
                        as_forecast,
                        support.kind if support else "",
                    )
                )
        units = tuple(
            PlacedUnit(resolved, position, read=False) for _, position, _, resolved, _ in placed
        )
        own = TextUnits(units, count).with_read(range(ceil(read * count)))
        no_tap = self.forecast_reading(before, own.units)
        taps = np.zeros(count)
        words = []
        own_word_taps = 0.0
        for (number, position, start, resolved, support), probability in zip(
            placed, no_tap, strict=True
        ):
            tap = 1 - probability
            taps[position] += tap
            if is_own(resolved.word):
                own_word_taps += tap
                continue
            paragraph = paragraphs[number]
            end = max((m.end for m in resolved.unit.morphs), default=start)
            words.append(
                WordTap(
                    number,
                    position,
                    paragraph[start:end],
                    resolved.lemma,
                    tap,
                    support,
                )
            )
        return Difficulty(paragraphs, starts, taps, words, own_word_taps)


def _eojeol_starts(paragraphs: Sequence[str]) -> tuple[list[int], list[list[int]], int]:
    """The eojeol index each paragraph starts at, the character offset of each eojeol in
    each paragraph, and the text's length in eojeol."""
    starts = []
    group_starts = []
    count = 0
    for paragraph in paragraphs:
        starts.append(count)
        offsets = [index for index in range(len(paragraph)) if _starts_word(paragraph, index)]
        group_starts.append(offsets)
        count += len(offsets)
    return starts, group_starts, count


def _eojeol_of(offsets: Sequence[int], character: int) -> int:
    """The eojeol (index into `offsets`, their start characters) a character lies in."""
    return max(0, int(np.searchsorted(offsets, character, side="right")) - 1)


def _starts_word(text: str, index: int) -> bool:
    return not text[index].isspace() and (index == 0 or text[index - 1].isspace())
