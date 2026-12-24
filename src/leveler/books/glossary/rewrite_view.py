"""The glossary view of a rewritten book (`books/rewritten.py`).

A rewritten book has no glossary run of its own: it reads its source book's active run. Each
rewritten section (reader chapter i is section i of `rewrite.json`) reads the terms listed up
to the end of its source chapter, the chapter in its section id (`ch03-s02-...`), as the
rewriter's prompts list them: a term the book introduces later is ordinary text until then.
The decisions are the rewrite's own ambiguity pass's (`rewrite_ambiguity.py`, for the source
run in use), then the source run's, which reach the sentences a rewrite left unchanged.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

from leveler.books.annotation.steps import TITLE_BLOCK, Step, book_steps
from leveler.books.glossary.decisions import Decisions
from leveler.books.glossary.reader import GlossaryRun
from leveler.books.glossary.store import active_run, glossary_dir
from leveler.books.rewritten import REWRITE_FILE, rewrite_source
from leveler.stored import read_jsonl
from leveler.text.names import normalise

# One step per chapter: a rewritten section is short, and its step number is its source's.
WHOLE_CHAPTER_CHARACTERS = 10**9
_SOURCE_CHAPTER = re.compile(r"^ch(\d+)-")


def source_chapter(section_id: str) -> int:
    """The source chapter of a section id: 3 for `ch03-s02-1a2b3c4d`."""
    match = _SOURCE_CHAPTER.match(section_id)
    if match is None:
        raise ValueError(f"not a section id: {section_id!r}")
    return int(match.group(1))


def rewrite_ambiguity_path(book_path: Path) -> Path:
    """The rewrite's own ambiguity records: one per batch of a section, append-only."""
    return glossary_dir(book_path) / "ambiguity.jsonl"


@dataclass(frozen=True)
class RewriteSection:
    id: str
    step: Step  # the section's text as one step, numbered as its source chapter's last step


def rewrite_sections(book_path: Path, source: GlossaryRun) -> list[RewriteSection]:
    """Every published section of the rewritten book `book_path`, in reading order."""
    sections = json.loads((book_path.parent / REWRITE_FILE).read_text(encoding="utf-8"))["sections"]
    markdown = normalise(book_path.read_text(encoding="utf-8"))
    found = []
    for step in book_steps(markdown, WHOLE_CHAPTER_CHARACTERS):
        if step.chapter >= len(sections):
            continue
        section_id = sections[step.chapter]["id"]
        number = source.last_step_through_chapter(source_chapter(section_id))
        found.append(RewriteSection(section_id, replace(step, number=number)))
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


def rewrite_stamp(book_path: Path) -> tuple[int | None, ...]:
    """Modification times of the rewritten book's own parts of its glossary view: its text, its
    sections and its ambiguity records (the source run's are in `run_stamp`)."""
    paths = (book_path, book_path.parent / REWRITE_FILE, rewrite_ambiguity_path(book_path))
    return tuple(path.stat().st_mtime_ns if path.exists() else None for path in paths)


def load_rewrite_glossary(book_path: Path) -> GlossaryRun | None:
    """The glossary view of the rewritten book `book_path` (see the module docstring), or None
    when its source book has no active run."""
    source_path = rewrite_source(book_path)
    source = GlossaryRun.load(source_path) if source_path else None
    if source is None:
        return None
    own = Decisions.from_records(own_ambiguity_records(book_path))
    view = GlossaryRun(source.terms, own.then(source.decisions), first_use=source.first_use)
    for section in rewrite_sections(book_path, source):
        for piece in section.step.pieces:
            if piece.block != TITLE_BLOCK:
                view.step_of_block[(section.step.chapter, piece.block)] = section.step.number
                view.step_of_text.setdefault(piece.text, section.step.number)
    return view
