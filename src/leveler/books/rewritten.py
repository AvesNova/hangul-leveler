"""A rewritten book: `books/<slug>-rewrite/book.md`, one chapter per rewritten section, and
`rewrite.json` naming the source book and the run that wrote it.

The reader analyses a rewritten book with its source book's names list (all of its terms: the
glossary's steps belong to the source text), so names stay names in the rewrite. Inline English
glosses (`가운(gown)`) are shown, never tappable, styled as the reader's settings say; the
glossed word itself stays tappable, but is no reading evidence (`learner/reading_evidence.py`).

Reader chapter i of a rewritten book is section i of its `rewrite.json`.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

REWRITE_FILE = "rewrite.json"
_RETOLD = "-rewrite"  # the end of a retold book's slug
# An inline English gloss: brackets of Latin letters right after a Hangul syllable, 가운(gown).
_ENGLISH_GLOSS = re.compile(r"(?<=[\uac00-\ud7a3])\([A-Za-z][A-Za-z '\-]*\)")


def english_gloss_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of the inline English glosses in `text`, brackets included. The reader
    offers no tappable unit inside them and can style them."""
    return [match.span() for match in _ENGLISH_GLOSS.finditer(text)]


def glossed_word_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of the words that carry an inline English gloss: from the start of the
    eojeol to the opening bracket (가운 in 가운(gown)을), one per gloss, in order."""
    spans = []
    for bracket, _ in english_gloss_spans(text):
        word_start = bracket
        while word_start > 0 and not text[word_start - 1].isspace():
            word_start -= 1
        spans.append((word_start, bracket))
    return spans


def rewritten_slug(source_slug: str) -> str:
    return f"{source_slug}{_RETOLD}"


def source_book(slug: str) -> str:
    """The source book of `slug`, a source book itself or its retelling (`rewritten_slug`)."""
    return slug.removesuffix(_RETOLD)


def section_id(chapter: int, number: int, text: str) -> str:
    """The id of section `number` (from 1) of source chapter `chapter` (the source book's
    chapter index as the reader numbers them), with `text`: `ch03-s02-1a2b3c4d`."""
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
    return f"ch{chapter:02d}-s{number:02d}-{digest}"


def rewrite_source(book_path: Path) -> Path | None:
    """The source book's `book.md` when `book_path` is a rewritten book, else None."""
    info = book_path.parent / REWRITE_FILE
    if not info.is_file():
        return None
    source = json.loads(info.read_text(encoding="utf-8"))["source_book"]
    return book_path.parent.parent / source / "book.md"


def run_directory(private_repo: Path, source_slug: str, named: str) -> Path:
    """The folder of the run that a `rewrite.json` names as `named`. The name was written as a path
    of the place and time of writing, so the run's folder under `private_repo` comes first: it is
    the same run in a copy of the data and wherever the server was started."""
    here = private_repo / "rewrites" / source_slug / Path(named).name
    return Path(named) if Path(named).is_absolute() and not here.is_dir() else here


@dataclass(frozen=True)
class ChapterEnding:
    """The last section of a source chapter."""

    source_chapter: int
    section_id: str


def chapter_ending(book_path: Path, number: int) -> ChapterEnding | None:
    """The source chapter that ends with section `number` of the rewritten book at `book_path`;
    None for any other section, and for a book that is not rewritten."""
    info = book_path.parent / REWRITE_FILE
    if not info.is_file():
        return None
    sections = json.loads(info.read_text(encoding="utf-8"))["sections"]
    if not 0 <= number < len(sections) or not sections[number]["ends_chapter"]:
        return None
    section = sections[number]["id"]
    return ChapterEnding(source_chapter_of(section), section)


def source_chapter_of(section: str) -> int:
    """The source chapter a section was cut from, read from its id (`ch03-s02-...` is 3)."""
    return int(re.match(r"ch(\d+)-", section).group(1))


def section_source_chapter(book_path: Path, chapter: int) -> int | None:
    """The source book's chapter index that section `chapter` of a rewritten book was cut from
    (read from its id, `ch03-s02-...` is 3), or None when the book is not rewritten."""
    info = book_path.parent / REWRITE_FILE
    if not info.is_file():
        return None
    sections = json.loads(info.read_text(encoding="utf-8"))["sections"]
    return source_chapter_of(sections[chapter]["id"])
