"""A book chapter -> reading sections of about 500 eojeol, cut at the paragraph breaks that are
the best places to stop.

A section is the unit the rewriter writes and the reader scores (one scoring window: one
reader chapter in the rewritten book). Every paragraph break has a strength from 0 (mid-flow)
to 3 (scene change), rated by a model (`breaks.py`). `plan_breaks` picks the cuts that maximise

    sum of the chosen breaks' strengths - weight * sum over sections ((eojeol - target) / target)^2

with every section between `low` and `high` eojeol (a paragraph longer than `high`, or a
remainder shorter than `low`, may fall outside; if no split meets the bounds, only the penalty
counts). With weight 8, a section 250 eojeol off target costs 2, so the
planner moves a cut up to about that far to land on a break two levels stronger.

Sections already rewritten stay as they are: `chapter_sections` keeps a chapter's finished
sections as its first sections and plans only the rest.

Paragraphs are the chapter's scored reader blocks (`split_blocks`): headings, contents and
images are left out, so a section holds only prose the reader shows and scores.

Section ids are `ch03-s02-1a2b3c4d`: chapter, section (from 1) and a hash of the section's
text, so a resumed run notices when the book or the sections changed.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from leveler.books.blocks import split_blocks, split_chapters

PARAGRAPH_BREAK = "\n\n"


def eojeol(text: str) -> int:
    """Whitespace-separated words: the unit of reading length and of the tap-rate budget."""
    return len(text.split())


@dataclass(frozen=True)
class Section:
    chapter: int  # index among the book's chapters (as the reader numbers them)
    chapter_title: str
    number: int  # from 1
    count: int  # sections in this chapter
    paragraphs: tuple[str, ...]

    @property
    def text(self) -> str:
        return PARAGRAPH_BREAK.join(self.paragraphs)

    @property
    def eojeol(self) -> int:
        return eojeol(self.text)

    @property
    def id(self) -> str:
        digest = hashlib.sha1(self.text.encode("utf-8")).hexdigest()[:8]
        return f"ch{self.chapter:02d}-s{self.number:02d}-{digest}"

    @property
    def title(self) -> str:
        """The reader chapter title of this section in the rewritten book."""
        return f"{self.chapter_title} ({self.number}/{self.count})"


@dataclass(frozen=True)
class SectionSizes:
    """Section length bounds (eojeol) and how much evenness counts against strong breaks."""

    target: int = 500
    low: int = 300
    high: int = 700
    weight: float = 8.0


def plan_breaks(
    lengths: list[int], strengths: list[int], sizes: SectionSizes = SectionSizes()
) -> list[int]:
    """Indices where sections start (after the first) for paragraphs of `lengths` eojeol;
    strengths[i] rates the break before paragraph i (len(lengths) + 1 entries). A dynamic
    program over section ends: best[end] = max over start of best[start] + gain(start, end)."""
    count = len(lengths)
    running = [0]
    for length in lengths:
        running.append(running[-1] + length)

    def allowed(start: int, end: int) -> bool:
        size = running[end] - running[start]
        long_paragraph = end == start + 1 and size > sizes.high
        whole_short_rest = start == 0 and end == count and size < sizes.low
        return sizes.low <= size <= sizes.high or long_paragraph or whole_short_rest

    def solve(bounded: bool) -> tuple[list[float], list[int]]:
        best = [float("-inf")] * (count + 1)
        back = [0] * (count + 1)
        best[0] = 0.0
        for end in range(1, count + 1):
            for start in range(end):
                if best[start] == float("-inf") or (bounded and not allowed(start, end)):
                    continue
                size = running[end] - running[start]
                cut = strengths[end] if end < count else 0
                gain = cut - sizes.weight * ((size - sizes.target) / sizes.target) ** 2
                if best[start] + gain > best[end]:
                    best[end], back[end] = best[start] + gain, start
        return best, back

    best, back = solve(bounded=True)
    if best[count] == float("-inf"):  # no split meets the bounds: keep only the penalty
        best, back = solve(bounded=False)
    starts = []
    at = back[count]
    while at:
        starts.append(at)
        at = back[at]
    return sorted(starts)


def chapter_sections(
    chapter: int,
    title: str,
    paragraphs: list[str],
    strengths: list[int],
    finished: list[tuple[str, ...]] = (),
    sizes: SectionSizes = SectionSizes(),
) -> list[Section]:
    """The chapter's sections: the `finished` ones (their paragraphs, in order; they must be
    the chapter's first paragraphs) unchanged, then the rest as planned."""
    kept = [len(section) for section in finished]
    done = sum(kept)
    if [p for section in finished for p in section] != paragraphs[:done]:
        raise SystemExit(
            f"chapter {chapter}: the finished sections are not the start of its current text"
        )
    rest = plan_breaks([eojeol(p) for p in paragraphs[done:]], strengths[done:], sizes)
    finished_ends = [sum(kept[: number + 1]) for number in range(len(kept))]
    starts = [end for end in finished_ends if end < len(paragraphs)]
    starts += [done + start for start in rest]
    bounds = list(zip([0, *starts], [*starts, len(paragraphs)], strict=True))
    return [
        Section(chapter, title, number, len(bounds), tuple(paragraphs[start:end]))
        for number, (start, end) in enumerate(bounds, 1)
    ]


def book_chapters(book_path: Path) -> list[tuple[str, list[str]]]:
    """(title, scored paragraphs) of every chapter, as the reader splits the book."""
    source = book_path.read_text(encoding="utf-8")
    chapters = []
    for title, body in split_chapters(source, book_path.parent.name):
        blocks = split_blocks(body, title)
        chapters.append((title.strip(), [b.text for b in blocks if b.scored and not b.image]))
    return chapters
