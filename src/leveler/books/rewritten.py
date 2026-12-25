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
from collections.abc import Mapping
from pathlib import Path

REWRITE_FILE = "rewrite.json"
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
    return f"{source_slug}-rewrite"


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


def section_quiz(book_path: Path, chapter: int) -> dict | None:
    """The held-out quiz of chapter `chapter` of a rewritten book: {"section": id,
    "questions": [{question, options, answer, paragraphs}]}, or None (not rewritten, no quiz)."""
    info = book_path.parent / REWRITE_FILE
    if not info.is_file():
        return None
    sections = json.loads(info.read_text(encoding="utf-8"))["sections"]
    if not 0 <= chapter < len(sections) or not sections[chapter].get("quiz"):
        return None
    return {"section": sections[chapter]["id"], "questions": sections[chapter]["quiz"]}


def section_source_chapter(book_path: Path, chapter: int) -> int | None:
    """The source book's chapter index that section `chapter` of a rewritten book was cut from
    (read from its id, `ch03-s02-...` is 3), or None when the book is not rewritten."""
    info = book_path.parent / REWRITE_FILE
    if not info.is_file():
        return None
    sections = json.loads(info.read_text(encoding="utf-8"))["sections"]
    return int(re.match(r"ch(\d+)-", sections[chapter]["id"]).group(1))


MEANINGS_DIR = "meanings"
# The two kinds of meanings in context stored per chapter (`rewrite/meanings.py` writes them).
WORD_MEANINGS = "words"
GRAMMAR_MEANINGS = "grammar"


def meanings_file(directory: Path, chapter: int, kind: str) -> Path:
    """Where a chapter's meanings in context of one kind (words, grammar) are stored."""
    return directory / f"{chapter:02d}.{kind}.json"


def chapter_meanings(book_path: Path, chapter: int, version: str, kind: str) -> dict[str, dict]:
    """word id -> the entry written for this chapter version (the unit's lemma and written form,
    its meaning; for grammar also the construction's form and group); empty when there are
    none, or they were written for another text of the chapter (`blocks.section_version`; the
    ids would not match)."""
    path = meanings_file(book_path.parent / MEANINGS_DIR, chapter, kind)
    if not path.is_file():
        return {}
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["chapter_version"] != version:
        return {}
    return record["meanings"]


def stored_lemmas(book_path: Path, chapter: int, kind: str) -> frozenset[str]:
    """The lemmas that have a stored entry of `kind` for the chapter, whichever text of the
    chapter the entries were written for (empty when there are none): which chapters can hold
    a stored meaning of a word at all, without analysing them."""
    path = meanings_file(book_path.parent / MEANINGS_DIR, chapter, kind)
    if not path.is_file():
        return frozenset()
    record = json.loads(path.read_text(encoding="utf-8"))
    return frozenset(entry["lemma"] for entry in record["meanings"].values())


def current_meanings(
    book_path: Path, chapter: int, version: str, kind: str, units: Mapping[str, tuple[str, str]]
) -> dict[str, dict]:
    """word id -> the stored entry (`chapter_meanings`) of each unit that is still the unit the
    entry was written for. `units`: word id -> (lemma, written form) of the chapter's units as
    they are analysed today. The meanings were written for the units of their day: one is used
    only where that unit is still there, with the same lemma and written form. The one rule for
    reading a stored meaning: the reader's popup and the back of a card both read through it."""
    return {
        word_id: entry
        for word_id, entry in chapter_meanings(book_path, chapter, version, kind).items()
        if units.get(word_id) == (entry["lemma"], entry["surface"])
    }
