"""A book chapter -> reading sections of 500-1,000 eojeol, cut at the author's scene breaks and,
inside a scene, at the paragraph breaks that are the best places to stop.

A section is the unit the rewriter writes (one reader chapter in the rewritten book); it is
scored after one section's length of the text before it (`learner/repeat_curve.py`). A
scene break (a paragraph of separators only, such as `☆ ☆ ☆` or `*`) always ends a section,
unless it would leave a stretch shorter than
`SHORT_SCENE` (an epigraph): that joins its neighbour. The marker itself is left out. Inside
each scene every paragraph break has a strength from 0 (mid-flow) to 3 (scene change), rated by
a model (`breaks.py`). A scene becomes about one section per `target` eojeol (`section_count`), and
`plan_breaks` picks, all at once, where those cuts go to maximise

    sum of the chosen breaks' strengths - weight * sum over sections ((eojeol - target) / target)^2

with every section between `low` and `high` eojeol (a paragraph longer than `high`, or a whole
scene shorter than `low`, may fall outside; if no split meets the bounds, only the penalty
counts). Fixing the number of sections first matters: otherwise every extra cut adds its
strength and the plan drifts to the smallest sections allowed. With weight 2 a section at either
end of 500-1,000 costs about 0.2, so a stronger break wins over evenness.

Sections already rewritten stay as they are: `chapter_sections` keeps a chapter's finished
sections as its first sections and plans only the rest.

Paragraphs are the chapter's scored reader blocks (`split_blocks`): headings, contents, images
and scene-break markers are left out, so a section holds only prose the reader shows and scores.

Section ids are `ch03-s02-1a2b3c4d`: chapter, section (from 1) and a hash of the section's
text, so a resumed run notices when the book or the sections changed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

from leveler.books.blocks import split_blocks, split_chapters
from leveler.books.rewritten import section_id
from leveler.errors import Refusal

PARAGRAPH_BREAK = "\n\n"
# A scene-break line: separator characters only (☆ ☆ ☆, * * *, ◇, ───), no quotes or letters.
SCENE_BREAK = re.compile(r"[\s*☆★◇◆○●□■~\-─━=#]+")
SHORT_SCENE = 150  # eojeol: a shorter stretch between scene breaks is no scene of its own
# One section's length: the size sections are cut to by default, and how far back in the text
# a word's uses count towards its repeat count (`learner/repeat_curve.py`).
SECTION_LENGTH_EOJEOL = 750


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
    # indices into paragraphs before which the source has a scene-break marker (never 0: a
    # section's start needs none); not part of the section's identity
    breaks: tuple[int, ...] = ()

    @property
    def text(self) -> str:
        return PARAGRAPH_BREAK.join(self.paragraphs)

    @property
    def eojeol(self) -> int:
        return eojeol(self.text)

    @property
    def id(self) -> str:
        return section_id(self.chapter, self.number, self.text)

    @property
    def title(self) -> str:
        """The reader chapter title of this section in the rewritten book: the chapter's index
        in the source book and the section's number in it, e.g. 1-3."""
        return f"{self.chapter}-{self.number}"


@dataclass(frozen=True)
class SectionSizes:
    """Section length bounds (eojeol) and how much evenness counts against strong breaks."""

    target: int = SECTION_LENGTH_EOJEOL
    low: int = 500
    high: int = 1000
    weight: float = 2.0


def section_count(total: int, sizes: SectionSizes) -> int:
    """How many sections a scene of `total` eojeol becomes: about one per `target`, within what
    the bounds allow (a 1,500-eojeol scene: 2; 2,000: 3; anything up to `high`: 1)."""
    fewest = max(1, -(-total // sizes.high))
    most = max(1, total // sizes.low)
    return min(max(round(total / sizes.target), fewest), max(most, fewest))


def plan_breaks(
    lengths: list[int], strengths: list[int], sizes: SectionSizes = SectionSizes()
) -> list[int]:
    """Indices where sections start (after the first) for paragraphs of `lengths` eojeol;
    strengths[i] rates the break before paragraph i (len(lengths) + 1 entries).

    The number of sections is fixed first (`section_count`), so a strong break can move a cut
    but never adds one. A dynamic program over (sections so far, section end):
    best[k][end] = max over start of best[k - 1][start] + gain(start, end)."""
    count = len(lengths)
    if count == 0:
        return []
    running = [0]
    for length in lengths:
        running.append(running[-1] + length)
    wanted = min(section_count(running[-1], sizes), count)

    def allowed(start: int, end: int) -> bool:
        size = running[end] - running[start]
        long_paragraph = end == start + 1 and size > sizes.high
        whole_short_rest = start == 0 and end == count and size < sizes.low  # a short scene
        return sizes.low <= size <= sizes.high or long_paragraph or whole_short_rest

    def solve(bounded: bool) -> list[list[int]]:
        minus_infinity = float("-inf")
        best = [[minus_infinity] * (count + 1) for _ in range(wanted + 1)]
        back = [[0] * (count + 1) for _ in range(wanted + 1)]
        best[0][0] = 0.0
        for sections in range(1, wanted + 1):
            for end in range(1, count + 1):
                for start in range(end):
                    previous = best[sections - 1][start]
                    if previous == minus_infinity or (bounded and not allowed(start, end)):
                        continue
                    size = running[end] - running[start]
                    cut = strengths[end] if end < count else 0
                    gain = cut - sizes.weight * ((size - sizes.target) / sizes.target) ** 2
                    if previous + gain > best[sections][end]:
                        best[sections][end], back[sections][end] = previous + gain, start
        return back if best[wanted][count] != minus_infinity else []

    back = solve(bounded=True) or solve(bounded=False)  # no split meets the bounds: penalty only
    starts = []
    at = back[wanted][count]
    for sections in range(wanted - 1, 0, -1):
        starts.append(at)
        at = back[sections][at]
    return sorted(starts)


def chapter_sections(
    chapter: int,
    title: str,
    paragraphs: list[str],
    strengths: list[int],
    finished: list[tuple[str, ...]] = (),
    sizes: SectionSizes = SectionSizes(),
    scene_starts: tuple[int, ...] = (),
    breaks: tuple[int, ...] = (),
) -> list[Section]:
    """The chapter's sections: the `finished` ones (their paragraphs, in order; they must be
    the chapter's first paragraphs) unchanged, then the rest planned scene by scene
    (`scene_starts`: paragraph indices where a new scene begins). `breaks`: every paragraph
    index with a scene-break marker before it, carried into the sections for display. A chapter
    with no text to read (a title page) has none."""
    if not paragraphs and not finished:
        return []
    kept = [len(section) for section in finished]
    done = sum(kept)
    if [p for section in finished for p in section] != paragraphs[:done]:
        raise Refusal(
            f"chapter {chapter}: the finished sections are not the start of its current text"
        )
    starts = [sum(kept[: number + 1]) for number in range(len(kept))]
    starts = [start for start in starts if start < len(paragraphs)]
    scene_bounds = [done, *(s for s in scene_starts if s > done), len(paragraphs)]
    for begin, end in pairwise(scene_bounds):
        if begin > done:
            starts.append(begin)
        lengths = [eojeol(p) for p in paragraphs[begin:end]]
        starts += [begin + cut for cut in plan_breaks(lengths, strengths[begin : end + 1], sizes)]
    bounds = list(zip([0, *starts], [*starts, len(paragraphs)], strict=True))
    return [
        Section(
            chapter,
            title,
            number,
            len(bounds),
            tuple(paragraphs[start:end]),
            tuple(position - start for position in breaks if start < position < end),
        )
        for number, (start, end) in enumerate(bounds, 1)
    ]


@dataclass(frozen=True)
class Chapter:
    title: str
    paragraphs: list[str]  # scored prose paragraphs, scene-break markers left out
    scene_starts: tuple[int, ...]  # indices into paragraphs where a new scene begins
    # every index with a scene-break marker before it, short scenes (an epigraph) included
    breaks: tuple[int, ...] = ()
    # each paragraph's reader block index: its position among the chapter's non-image blocks
    blocks: tuple[int, ...] = ()


def is_scene_break(text: str) -> bool:
    """Whether a paragraph is a scene-break marker, which belongs to no section."""
    return SCENE_BREAK.fullmatch(text.strip()) is not None


def book_chapters(book_path: Path) -> list[Chapter]:
    """Every chapter as the reader splits the book, with its scene breaks."""
    source = book_path.read_text(encoding="utf-8")
    chapters = []
    for title, body in split_chapters(source, book_path.parent.name):
        paragraphs: list[str] = []
        blocks: list[int] = []
        scene_starts: list[int] = []
        shown = (block for block in split_blocks(body, title) if not block.image)
        for index, block in enumerate(shown):
            if not block.scored:
                continue
            if is_scene_break(block.text):
                scene_starts.append(len(paragraphs))
                continue
            paragraphs.append(block.text)
            blocks.append(index)
        # a marker at the very start or end, or two in a row, starts no new scene
        starts = sorted({start for start in scene_starts if 0 < start < len(paragraphs)})
        chapters.append(
            Chapter(
                title.strip(),
                paragraphs,
                _without_short_scenes(paragraphs, starts),
                tuple(starts),
                tuple(blocks),
            )
        )
    return chapters


def _without_short_scenes(paragraphs: list[str], starts: list[int]) -> tuple[int, ...]:
    """Scene starts, leaving out any that would make a scene shorter than `SHORT_SCENE` eojeol
    (an epigraph before the first break, a closing line after the last): it joins its
    neighbour, where the planner may still cut at the rated break."""
    kept = list(starts)
    changed = True
    while changed:
        changed = False
        bounds = [0, *kept, len(paragraphs)]
        for index, (begin, end) in enumerate(pairwise(bounds)):
            if sum(eojeol(p) for p in paragraphs[begin:end]) < SHORT_SCENE and kept:
                # join the next scene, or the previous one for the last scene
                del kept[min(index, len(kept) - 1)]
                changed = True
                break
    return tuple(kept)


def cut_sections(
    path: Path, chapters: list[Chapter], chosen: list[int], finished: dict[str, dict], sizes
) -> list[Section]:
    """The sections of the chosen chapters of the book at `path`: the finished ones (records of
    a run) kept, the rest planned scene by scene at the stored break ratings (breaks.py)."""
    from .breaks import break_strengths

    sections = []
    for index in chosen:
        chapter = chapters[index]
        done = sorted(
            (record for record in finished.values() if record["chapter"] == index),
            key=lambda record: record["number"],
        )
        strengths = break_strengths(path.parent, index, chapter.paragraphs)
        sections += chapter_sections(
            index,
            chapter.title,
            chapter.paragraphs,
            strengths,
            [tuple(r["source"]) for r in done],
            sizes,
            chapter.scene_starts,
            chapter.breaks,
        )
    return sections
