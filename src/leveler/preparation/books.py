"""The owner's choices about a source book: how it is read, and whether it is wanted (prepared
for reading without being asked), kept as `books/<book>/preparation.json`:

    reading   "retold" (rewritten to the reader's level) or "as_written"
    wanted    whether the preparation runs for it

`leveler books add` writes it (the reading is an input with no default; a book added is
wanted); `leveler books wanted` changes the mark. Every source book has one.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from leveler.stored import write_whole

CHOICE_FILE = "preparation.json"
RETOLD = "retold"
AS_WRITTEN = "as_written"
READINGS = (RETOLD, AS_WRITTEN)


@dataclass(frozen=True)
class BookChoice:
    reading: str
    wanted: bool

    def __post_init__(self):
        if self.reading not in READINGS:
            raise ValueError(f"unknown reading {self.reading!r}; one of {', '.join(READINGS)}")
        if not isinstance(self.wanted, bool):
            raise ValueError(f"wanted must be true or false, not {self.wanted!r}")


def read_choice(book_directory: Path) -> BookChoice:
    """The choice of the source book in `book_directory`; raises when it has none."""
    path = book_directory / CHOICE_FILE
    if not path.is_file():
        raise ValueError(f"{book_directory} has no {CHOICE_FILE}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if set(data) != {"reading", "wanted"}:
        raise ValueError(f"{path}: expected reading and wanted, got {sorted(data)}")
    return BookChoice(data["reading"], data["wanted"])


def write_choice(book_directory: Path, choice: BookChoice) -> None:
    write_whole(book_directory / CHOICE_FILE, json.dumps(asdict(choice), indent=1) + "\n")


def wanted_books(private_repo: Path) -> list[str]:
    """The source books marked wanted, by slug."""
    books = private_repo / "books"
    return sorted(
        path.parent.name
        for path in books.glob(f"*/{CHOICE_FILE}")
        if read_choice(path.parent).wanted
    )


def chosen_books(
    private_repo: Path, books_at_once: int, last_shown: dict[str, datetime] | None = None
) -> list[str]:
    """The wanted source books prepared now: the `books_at_once` the reader was shown most
    recently (a wanted book never shown comes after them, by slug). `last_shown`: each book
    shown (a source book or its retold copy) -> when, last; by default read from the reader's
    event log (the server gives its own copy of it). The one rule of every check, the server's
    and the one a work process runs when it ends (preparation/work.py)."""
    from leveler.books.rewritten import rewritten_slug
    from leveler.rewrite.ahead import last_shown_times

    if last_shown is None:
        last_shown = last_shown_times(private_repo / "reader" / "events.jsonl")
    never = datetime.min.replace(tzinfo=UTC)

    def shown(book: str) -> datetime:
        times = [last_shown.get(b) for b in (book, rewritten_slug(book))]
        return max((t for t in times if t is not None), default=never)

    return sorted(wanted_books(private_repo), key=shown, reverse=True)[:books_at_once]
