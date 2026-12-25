"""Finding a book's chapters at intake, by rules of the code: nobody looks at the result.

The conversion (`epub.py`, or the headings of a Markdown file) gives the chapters the source
marks with headings. Two rules repair what headings miss, and each chapter records how it was
found (`FoundChapter.found_by`), so nothing is silent:

1. **Number paragraphs.** Some books mark a part's chapters only with a paragraph that is a
   bare number (`6`, `-1-`) under the part's heading. A heading chapter is a part when
   paragraphs of one number style count upwards by one through it, the first of them stands
   before any of the chapter's text (only images may come first), and the pieces between them
   are chapter-sized (median at least `SMALLEST_NUMBERED_PIECE` eojeol; numbered sub-sections of
   a story are a few dozen to a few hundred). There must be two numbers or more, or one that
   continues the count of the part before. Each number paragraph then becomes a chapter
   `<part title> – <n>`; the part's heading is dropped and the images under it open its first
   chapter. (Until 2026-12-25 a person ran a script per book for this, with the pattern typed.)
2. **Stretches too long to be a chapter.** A book whose chapters cannot be found is not
   refused: a chapter longer than `LONGEST_CHAPTER` eojeol (a whole book under one heading, a
   part with no numbers) is cut into pieces of about `CUT_TARGET` eojeol, at the author's scene
   break nearest each even cut point when one lies within half a piece of it, else at the
   paragraph boundary nearest the point. The pieces are named `<title> – <n>`. The sizes come
   from the nine novels stored on 2026-12-25: their longest chapter is 9,554 eojeol, their
   median chapters 1,700 to 6,100, and the shortest part that was no chapter 14,639.

An eojeol is one space-separated written word; images, headings and scene-break lines have none.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from statistics import median

from leveler.books.blocks import is_image_block
from leveler.rewrite.sections import SCENE_BREAK

FOUND_BY_HEADING = "heading"  # the source's own chapter heading
FOUND_BY_NUMBER = "number paragraph"  # a bare chapter number under a part's heading (rule 1)
FOUND_BY_SCENE_BREAK = "scene break"  # a too-long stretch cut at an author's scene break (rule 2)
FOUND_BY_PARAGRAPH = "paragraph boundary"  # ... cut between two paragraphs: no scene break near

SMALLEST_NUMBERED_PIECE = 500  # eojeol: the median piece between chapter numbers is at least this
LONGEST_CHAPTER = 12_000  # eojeol: a longer stretch is cut
CUT_TARGET = 4_000  # eojeol: about the size of the pieces a long stretch is cut into

# A bare number: digits with at most three symbols on either side (6, -1-, 12., <3>).
_NUMBER = re.compile(r"[^\w\s]{0,3}(\d{1,3})[^\w\s]{0,3}")
_HEADING = re.compile(r"#{1,6}\s")


@dataclass
class FoundChapter:
    """A chapter of a book being added: its title, its paragraphs (image blocks and scene-break
    lines among them, no heading) and how it was found (a `FOUND_BY_` value)."""

    title: str
    paragraphs: list[str] = field(default_factory=list)
    found_by: str = FOUND_BY_HEADING

    @property
    def eojeol(self) -> int:
        return sum(paragraph_eojeol(paragraph) for paragraph in self.paragraphs)


def is_scene_break(paragraph: str) -> bool:
    """A line of separator characters only, as the rewriter's section planner reads one."""
    return SCENE_BREAK.fullmatch(paragraph.strip()) is not None


def paragraph_eojeol(paragraph: str) -> int:
    """The eojeol of a paragraph of text; none for an image, a heading or a scene-break line."""
    if is_image_block(paragraph) or is_scene_break(paragraph) or _HEADING.match(paragraph):
        return 0
    return len(paragraph.split())


def find_chapters(chapters: list[FoundChapter]) -> list[FoundChapter]:
    """The chapters of a book from those its headings give: number paragraphs become chapters
    (rule 1), then stretches too long to be a chapter are cut (rule 2). See the module's note."""
    numbered: list[FoundChapter] = []
    last_number: tuple[str, int] | None = None  # the style and number the part before ended on
    for chapter in chapters:
        pieces, last_number = _numbered_chapters(chapter, last_number)
        numbered.extend(pieces)
    found: list[FoundChapter] = []
    for chapter in numbered:
        found.extend(_cut_when_too_long(chapter))
    return found


def _number_style(paragraph: str) -> tuple[str, int] | None:
    """The style of a bare-number paragraph (the paragraph with its digits replaced) and the
    number; None for any other paragraph."""
    match = _NUMBER.fullmatch(paragraph.strip())
    if match is None:
        return None
    start, end = match.span(1)
    text = paragraph.strip()
    return text[:start] + "N" + text[end:], int(match.group(1))


def _numbered_chapters(
    part: FoundChapter, before: tuple[str, int] | None
) -> tuple[list[FoundChapter], tuple[str, int] | None]:
    """The chapters of `part` when its number paragraphs mark chapters (rule 1), else the part
    as it is; and the style and number its numbering ended on (None when it has none)."""
    first_text = next(
        (index for index, paragraph in enumerate(part.paragraphs) if paragraph_eojeol(paragraph)),
        None,
    )
    if first_text is None:
        return [part], None
    opening = _number_style(part.paragraphs[first_text])
    if opening is None:
        return [part], None
    style, expected = opening
    places: list[int] = []  # the indices of the number paragraphs of the opening style, in count
    for index, paragraph in enumerate(part.paragraphs):
        if _number_style(paragraph) == (style, expected):
            places.append(index)
            expected += 1
    last = (style, expected - 1)
    continues = before == (style, opening[1] - 1)
    if len(places) < 2 and not continues:
        return [part], None
    bounds = [*places, len(part.paragraphs)]
    sizes = [
        sum(paragraph_eojeol(paragraph) for paragraph in part.paragraphs[start + 1 : end])
        for start, end in zip(bounds, bounds[1:], strict=False)
    ]
    if median(sizes) < SMALLEST_NUMBERED_PIECE:
        return [part], None
    chapters = []
    for number, (start, end) in enumerate(zip(bounds, bounds[1:], strict=False), opening[1]):
        paragraphs = part.paragraphs[start + 1 : end]
        if start == places[0]:
            paragraphs = part.paragraphs[:start] + paragraphs  # the images under the part heading
        chapters.append(FoundChapter(f"{part.title} – {number}", paragraphs, FOUND_BY_NUMBER))
    return chapters, last


def _cut_when_too_long(chapter: FoundChapter) -> list[FoundChapter]:
    """`chapter`, or its pieces when it is longer than `LONGEST_CHAPTER` (rule 2)."""
    total = chapter.eojeol
    if total <= LONGEST_CHAPTER or len(chapter.paragraphs) < 2:
        return [chapter]
    count = max(round(total / CUT_TARGET), 2)
    # the eojeol before each paragraph: a cut before paragraph i leaves `before[i]` in front
    before = [0]
    for paragraph in chapter.paragraphs:
        before.append(before[-1] + paragraph_eojeol(paragraph))
    scene_breaks = [
        index for index, paragraph in enumerate(chapter.paragraphs) if is_scene_break(paragraph)
    ]
    cuts: list[tuple[int, str]] = []  # (the paragraph index a piece starts at, how it was found)
    for piece in range(1, count):
        point = total * piece / count
        near = [index for index in scene_breaks if abs(before[index] - point) <= total / count / 2]
        if near:
            index = min(near, key=lambda index: abs(before[index] - point))
            cut = (index, FOUND_BY_SCENE_BREAK)
        else:
            index = min(range(1, len(chapter.paragraphs)), key=lambda i: abs(before[i] - point))
            cut = (index, FOUND_BY_PARAGRAPH)
        if not cuts or cut[0] > cuts[-1][0]:
            cuts.append(cut)
    pieces = []
    starts = [(0, chapter.found_by), *cuts]
    ends = [index for index, _ in cuts] + [len(chapter.paragraphs)]
    for number, ((start, found_by), end) in enumerate(zip(starts, ends, strict=True), 1):
        paragraphs = chapter.paragraphs[start:end]
        if paragraphs and is_scene_break(paragraphs[0]):
            paragraphs = paragraphs[1:]  # the chapter boundary stands for the marker
        if any(paragraph_eojeol(paragraph) for paragraph in paragraphs):
            pieces.append(FoundChapter(f"{chapter.title} – {number}", paragraphs, found_by))
        elif pieces:
            pieces[-1].paragraphs.extend(paragraphs)  # images at the very end stay with the text
    return pieces


def chapters_markdown(chapters: list[FoundChapter]) -> str:
    """The stored text of a book: a `# title` heading per chapter, then its paragraphs."""
    parts: list[str] = []
    for chapter in chapters:
        parts.append(f"# {chapter.title}")
        parts.extend(chapter.paragraphs)
    return "\n\n".join(parts) + "\n"
