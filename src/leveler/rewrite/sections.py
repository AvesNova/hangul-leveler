"""A book chapter -> reading sections of about `target` eojeol, cut at paragraph breaks.

A section is the unit the rewriter writes and the reader scores (one scoring window: one
reader chapter in the rewritten book). The chapter is split into n = round(eojeol / target)
sections of near-equal length (at least one): each cut is the paragraph break nearest to an
equal share of the chapter, so sections come out at roughly target +- target/2.

Paragraphs are the chapter's scored reader blocks (`split_blocks`): headings, contents and
images are left out, so a section holds only prose the reader shows and scores.

Section ids are `ch03-s02-1a2b3c4d`: chapter, section (from 1) and a hash of the section's
text, so a resumed run notices when the book or the section size changed.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from leveler.books.blocks import split_blocks, split_chapters

DEFAULT_SECTION_EOJEOL = 800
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


def section_breaks(lengths: list[int], target: int) -> list[int]:
    """Indices where sections start (after the first), for paragraphs of `lengths` eojeol: the
    paragraph break nearest to each multiple of total / n, n = round(total / target)."""
    total = sum(lengths)
    count = max(1, round(total / target))
    ends = []  # running eojeol count after each paragraph
    running = 0
    for length in lengths:
        running += length
        ends.append(running)
    breaks = []
    for share in range(1, count):
        ideal = total * share / count
        # a break after paragraph i starts the next section at i + 1
        nearest = min(range(len(lengths) - 1), key=lambda i: abs(ends[i] - ideal), default=None)
        if nearest is not None and (not breaks or nearest + 1 > breaks[-1]):
            breaks.append(nearest + 1)
    return breaks


def chapter_sections(
    chapter: int, title: str, paragraphs: list[str], target: int = DEFAULT_SECTION_EOJEOL
) -> list[Section]:
    breaks = section_breaks([eojeol(p) for p in paragraphs], target)
    bounds = list(zip([0, *breaks], [*breaks, len(paragraphs)], strict=True))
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
