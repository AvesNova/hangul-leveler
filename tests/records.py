"""Per-word records for test books: a rewritten book's section is offered to the reader only once
its record exists (preparation/states.py `ready_prefix`)."""

from __future__ import annotations

from leveler.app.reader import Reader
from leveler.books.word_record import save_record
from leveler.rewrite.meanings import record_without_model


def write_code_records(reader: Reader, book: str, chapters: list[int] | None = None) -> None:
    """Give each of `chapters` (default: all) of `book` the record made without a model."""
    path = reader.books()[book]
    for chapter in range(len(reader.chapters(path))) if chapters is None else chapters:
        save_record(path, chapter, record_without_model(reader, book, chapter), remake=True)
