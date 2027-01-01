"""Whether the reader had read a book before they began it here, in any language: their own answer
to "Have you read <title> before?", asked once per book before its first page.

The strength model has a number for the own words (names, invented words) of books read before and
another for those of the other books (learner/own_words.py), so the answer must exist before
anything of a book is forecast. There is no default: whoever needs the answer of a book that has
none gets `NotAnswered`.

Stored in `reader/books_read_before.jsonl` of the private data, one line per book:

    {"time": "2027-01-01T20:00:00+09:00", "book": "<slug of the source book>", "read_before": false}

A retold book and its source are one book, named by the source. A book has one line; a second one
is an error, also when it says the same.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from leveler.books.rewritten import source_book
from leveler.errors import Refusal
from leveler.stored import FoldedLog

READ_BEFORE_FILE = "books_read_before.jsonl"


class NotAnswered(Refusal):
    """A book's answer is needed and the reader has not given it."""

    def __init__(self, book: str) -> None:
        self.book = source_book(book)
        super().__init__(
            f"the book {self.book} has no answer to whether the reader had read it before, which "
            "the forecast of its names needs: open the book in the reader and answer"
        )


class BooksReadBefore:
    """The answers in the file at `path`, as they are now."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._log = FoldedLog(path, dict, _take)

    def answer(self, book: str) -> bool | None:
        """The answer for `book`, a source book or its retelling; None without one."""
        return self._log.current().get(source_book(book))

    def __call__(self, book: str) -> bool:
        """The answer for `book`. Raises `NotAnswered` without one."""
        answer = self.answer(book)
        if answer is None:
            raise NotAnswered(book)
        return answer

    def record(self, book: str, read_before: bool, time: datetime) -> bool:
        """Store the answer for `book`, unless it has one, which stands. Returns the stored one."""
        with self._log.lock:
            stored = self.answer(book)
            if stored is not None:
                return stored
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._log.append(
                {
                    "time": time.isoformat(),
                    "book": source_book(book),
                    "read_before": read_before,
                }
            )
            return read_before


def _take(answers: dict[str, bool], line: dict) -> None:
    """Add one line of the file to `answers`. Raises ValueError for a line that cannot be."""
    if line.keys() != {"time", "book", "read_before"} or not isinstance(line["read_before"], bool):
        raise ValueError(f"not an answer about a book read before: {line}")
    if datetime.fromisoformat(line["time"]).tzinfo is None:
        raise ValueError(f"an answer without a time zone: {line}")
    book = line["book"]
    if not isinstance(book, str) or not book or book != source_book(book):
        raise ValueError(f"an answer must name a source book: {line}")
    if book in answers:
        raise ValueError(f"{book} has two answers")
    answers[book] = line["read_before"]
