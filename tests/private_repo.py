"""A temporary private-data directory in the format version the code expects."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from leveler.books.read_before import READ_BEFORE_FILE, BooksReadBefore
from leveler.data_format import DATA_FORMAT_VERSION, FORMAT_VERSION_FILE


def current_format_repo(directory: Path, version: int = DATA_FORMAT_VERSION) -> Path:
    """Create `directory` with its FORMAT_VERSION file and return it."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / FORMAT_VERSION_FILE).write_text(f"{version}\n", encoding="utf-8")
    return directory


def answer_read_before(private: Path, *books: str, read_before: bool = False) -> BooksReadBefore:
    """Store the reader's answer that they had (not) read each of `books` in the private data."""
    answers = BooksReadBefore(private / "reader" / READ_BEFORE_FILE)
    for book in books:
        answers.record(book, read_before, datetime(2026, 1, 1, tzinfo=UTC))
    return answers
