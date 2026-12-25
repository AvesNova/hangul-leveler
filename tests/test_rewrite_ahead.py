"""The reader's place in a book, from the reader's event log (rewrite/ahead.py)."""

from datetime import UTC, datetime
from pathlib import Path

from leveler.rewrite.ahead import greatest_shown_chapter, last_shown_chapter
from test_reading_log import shown_event

BOOK = "story-rewrite"


def write_events(tmp_path: Path, shown: list[tuple[str, int, int]]) -> Path:
    """An event log with `shown` events (book, chapter, day of December 2026)."""
    path = tmp_path / "reader" / "events.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    events = [
        shown_event(book=book, chapter=chapter, time=datetime(2026, 12, day, tzinfo=UTC))
        for book, chapter, day in shown
    ]
    path.write_text("".join(e.model_dump_json(exclude_none=True) + "\n" for e in events))
    return path


def test_the_reader_is_where_the_latest_page_of_the_book_was_shown(tmp_path):
    path = write_events(tmp_path, [(BOOK, 4, 3), (BOOK, 2, 5), ("other-rewrite", 9, 6)])
    assert last_shown_chapter(path, BOOK) == 2  # the latest, not the furthest
    assert greatest_shown_chapter(path, BOOK) == 4
    assert last_shown_chapter(path, "never-shown") is None
    assert last_shown_chapter(tmp_path / "missing.jsonl", BOOK) is None
