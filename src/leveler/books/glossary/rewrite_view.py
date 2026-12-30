"""The glossary view of a rewritten book (`books/rewritten.py`).

A rewritten book has no glossary run of its own: it reads its source book's active run. Each
rewritten section (reader chapter i is section i of `rewrite.json`) reads the terms listed up
to the end of its source chapter, the chapter in its section id (`ch03-s02-...`), as the
rewriter's prompts list them: a term the book introduces later is ordinary text until then.
The decisions are the rewrite's own ambiguity pass's (`rewrite_ambiguity.py`, for the source
run in use), then the source run's, which reach the sentences a rewrite left unchanged.

What a tap on a term tells of it (`GlossaryRun.description`) is held back further: a section
shows what the list said at the last of its steps that ends at or before the end of the part of
the source the section retells (`RewriteSection.described_through`), so nothing written with
later text in view is shown, even text later in the same chapter. Which terms are names does
not depend on this.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

from leveler.books.annotation.steps import TITLE_BLOCK, Step, book_steps
from leveler.books.glossary.decisions import Decisions
from leveler.books.glossary.reader import GlossaryRun
from leveler.books.glossary.store import active_run, glossary_dir, run_files
from leveler.books.rewritten import REWRITE_FILE, rewrite_source, section_id
from leveler.rewrite.sections import PARAGRAPH_BREAK, book_chapters
from leveler.stored import read_jsonl
from leveler.text.names import normalise

# One step per chapter: a rewritten section is short, and its step number is its source's.
WHOLE_CHAPTER_CHARACTERS = 10**9
_SOURCE_CHAPTER = re.compile(r"^ch(\d+)-")
_SECTION_NUMBER = re.compile(r"^ch\d+-s(\d+)-")


def source_chapter(identifier: str) -> int:
    """The source chapter of a section id: 3 for `ch03-s02-1a2b3c4d`."""
    match = _SOURCE_CHAPTER.match(identifier)
    if match is None:
        raise ValueError(f"not a section id: {identifier!r}")
    return int(match.group(1))


def rewrite_ambiguity_path(book_path: Path) -> Path:
    """The rewrite's own ambiguity records: one per batch of a section, append-only."""
    return glossary_dir(book_path) / "ambiguity.jsonl"


def last_source_blocks(source_path: Path, section_ids: list[str]) -> dict[str, int | None]:
    """For each section id (in reading order), the reader block index, in its source chapter,
    of the last paragraph of the source part the section retells; None when that part is not
    found in the source book as it is now.

    Nothing is stored about a section's source part but its id, and the id is enough: it holds
    the source chapter, the section's number in it and a hash of its source text
    (`rewritten.section_id`), and a chapter's sections follow each other from its first
    paragraph (`rewrite/sections.py`). So section 1 starts at the chapter's first paragraph,
    each later one where the one before ended, and a section ends at the paragraph with which
    its text has its id. Nothing is guessed: after a section that is not found (the source book
    changed since, or a section before it is not in the list), the later ones of its chapter are
    not found either."""
    chapters = book_chapters(source_path)
    next_section: dict[int, tuple[int, int | None]] = {}  # chapter -> (number, first paragraph)
    last_blocks: dict[str, int | None] = {}
    for identifier in section_ids:
        chapter = source_chapter(identifier)
        number = int(_SECTION_NUMBER.match(identifier).group(1))
        expected, start = next_section.get(chapter, (1, 0))
        paragraphs = chapters[chapter].paragraphs if chapter < len(chapters) else []
        end = None
        if number == expected and start is not None:
            end = next(
                (
                    stop
                    for stop in range(start + 1, len(paragraphs) + 1)
                    if section_id(chapter, number, PARAGRAPH_BREAK.join(paragraphs[start:stop]))
                    == identifier
                ),
                None,
            )
        next_section[chapter] = (number + 1, end)
        last_blocks[identifier] = None if end is None else chapters[chapter].blocks[end - 1]
    return last_blocks


@dataclass(frozen=True)
class RewriteSection:
    id: str
    step: Step  # the section's text as one step, numbered as its source chapter's last step
    # The step of the source's list whose descriptions the section shows: the last one that
    # ends at or before the end of the source part the section retells. When that part is not
    # found in the source (`last_source_blocks`): the last step of the chapter before.
    described_through: int


def rewrite_sections(book_path: Path, source: GlossaryRun) -> list[RewriteSection]:
    """Every published section of the rewritten book `book_path`, in reading order."""
    sections = json.loads((book_path.parent / REWRITE_FILE).read_text(encoding="utf-8"))["sections"]
    markdown = normalise(book_path.read_text(encoding="utf-8"))
    last_blocks = last_source_blocks(
        rewrite_source(book_path), [section["id"] for section in sections]
    )
    found = []
    for step in book_steps(markdown, WHOLE_CHAPTER_CHARACTERS):
        if step.chapter >= len(sections):
            continue
        identifier = sections[step.chapter]["id"]
        chapter = source_chapter(identifier)
        number = source.last_step_through_chapter(chapter)
        last_block = last_blocks[identifier]
        described_through = (
            source.last_step_through_chapter(chapter - 1)
            if last_block is None
            else source.last_step_ended_by(chapter, last_block)
        )
        found.append(RewriteSection(identifier, replace(step, number=number), described_through))
    return found


def source_run_id(book_path: Path) -> str | None:
    """The id of the source book's active run that a rewritten book reads."""
    source = rewrite_source(book_path)
    return active_run(glossary_dir(source)) if source else None


def own_ambiguity_records(book_path: Path) -> list[dict]:
    """The rewrite's ambiguity records made with the source run now active."""
    run_id = source_run_id(book_path)
    return [
        record
        for record in read_jsonl(rewrite_ambiguity_path(book_path))
        if record["source_run"] == run_id
    ]


def glossary_files(book_path: Path) -> list[Path]:
    """The files the glossary view of the book `book_path` is made of (some may not exist): its
    run's (`run_files`), or, of a rewritten book, its source book's run and the rewrite's own
    text, sections and ambiguity records. The view may change only when one of them does."""
    source = rewrite_source(book_path)
    if source is None:
        return run_files(book_path)
    own = [book_path, book_path.parent / REWRITE_FILE, rewrite_ambiguity_path(book_path)]
    return [*run_files(source), *own]


def load_rewrite_glossary(book_path: Path) -> GlossaryRun | None:
    """The glossary view of the rewritten book `book_path` (see the module docstring), or None
    when its source book has no active run."""
    source_path = rewrite_source(book_path)
    source = GlossaryRun.load(source_path) if source_path else None
    if source is None:
        return None
    own = Decisions.from_records(own_ambiguity_records(book_path))
    view = GlossaryRun(
        source.terms,
        own.then(source.decisions),
        first_use=source.first_use,
        descriptions=source.descriptions,
        described_through_text={},
    )
    for section in rewrite_sections(book_path, source):
        for piece in section.step.pieces:
            if piece.block != TITLE_BLOCK:
                view.step_of_block[(section.step.chapter, piece.block)] = section.step.number
                view.step_of_text.setdefault(piece.text, section.step.number)
                # a paragraph that also stands in an earlier section keeps that section's step
                view.described_through_text.setdefault(piece.text, section.described_through)
    return view
