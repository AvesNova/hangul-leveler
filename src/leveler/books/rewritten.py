"""A rewritten book: `books/<slug>-rewrite/book.md`, one chapter per rewritten section, and
`rewrite.json` naming the source book and the run that wrote it.

The reader analyses a rewritten book with its source book's names list (all of its terms: the
glossary's steps belong to the source text), so names stay names in the rewrite.
"""

from __future__ import annotations

import json
from pathlib import Path

REWRITE_FILE = "rewrite.json"


def rewritten_slug(source_slug: str) -> str:
    return f"{source_slug}-rewrite"


def rewrite_source(book_path: Path) -> Path | None:
    """The source book's `book.md` when `book_path` is a rewritten book, else None."""
    info = book_path.parent / REWRITE_FILE
    if not info.is_file():
        return None
    source = json.loads(info.read_text(encoding="utf-8"))["source_book"]
    return book_path.parent.parent / source / "book.md"
