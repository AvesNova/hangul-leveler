"""What the reader is asked at the end of a source chapter: "How was it?", then the chapter's
held-out comprehension quiz (made by the preparation: rewrite/chapter_quiz.py).

Both are asked when the reader turns past the last section of a chapter, and nothing is asked
between its other sections, so that reading itself is not interrupted. A chapter without a quiz is
rated only. Two append-only logs in the private repository, one line each:

`reader/chapter_ratings.jsonl` (`LoggedRating`): how easy the chapter was and how much the reader
enjoyed it, each from 1 to 5. A chapter is rated once: a second rating (another device that still
asked for it) is answered with the first, which stands.

`reader/chapter_quizzes.jsonl` (`LoggedAnswer`): an answer to a question. The reader gets the
questions without the key, and each answer is posted and graded here. A line has a client id (a
retried post is recorded once), the book, the source chapter, the quiz (its `id`), the question
number (from 0), its text, options and key, the choice (a letter, or null for "I don't know"),
whether it was right, the response time and, for a misclick fixed afterwards, the id of the
answer it replaces. The latest answer to a question counts.

A line of any other form raises. Until data format 20 each section had a quiz and a rating of its
own; their logs (`section_quizzes.jsonl`, `section_ratings.jsonl`) are closed and only say which
sections were asked that way (`rewrite/ahead.py`, `asked_by_section`).
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from threading import Lock

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from leveler.stored import append_jsonl, complete_lines

CHAPTER_QUIZZES_FILE = "chapter_quizzes.jsonl"
CHAPTER_RATINGS_FILE = "chapter_ratings.jsonl"


class QuizAnswer(BaseModel):
    id: str
    quiz: str  # the id of the quiz the page showed
    question: int
    choice: str | None  # A-E, or None: "I don't know"
    response_ms: int | None = None
    time: datetime
    replaces: str | None = None  # a misclick fix: the id of the answer it replaces


class ChapterRating(BaseModel):
    """The answers to "How was it?": 1 (very hard, not enjoyed at all) to 5 (very easy, loved)."""

    id: str
    ease: int = Field(ge=1, le=5)
    enjoyment: int = Field(ge=1, le=5)
    time: datetime


class _LoggedLine(BaseModel):
    """A line of one of the two logs: exactly its fields, numbers as whole numbers."""

    model_config = ConfigDict(extra="forbid", strict=True)

    id: str
    time: datetime
    book: str  # the book the reader reads
    source_chapter: int = Field(ge=0)  # the source book's chapter index


class LoggedRating(_LoggedLine):
    ease: int = Field(ge=1, le=5)
    enjoyment: int = Field(ge=1, le=5)


class LoggedAnswer(_LoggedLine):
    quiz: str
    question: int = Field(ge=0)
    text: str
    options: list[str]
    key: str
    choice: str | None
    correct: bool
    response_ms: int | None
    replaces: str | None


class _Log[Line: _LoggedLine]:
    """One of the two logs."""

    def __init__(self, path: Path, line: type[Line]):
        self.path, self.line = path, line
        self.lock = Lock()

    def lines(self) -> list[Line]:
        if not self.path.is_file():
            return []
        found = []
        for number, text in enumerate(complete_lines(self.path.read_bytes(), self.path), start=1):
            try:
                found.append(self.line.model_validate_json(text))
            except ValidationError as error:
                raise ValueError(f"{self.path}, line {number}: not a line of it: {error}") from None
        return found

    def record(self, line: Line, same: Callable[[Line], bool]) -> Line:
        """Append `line`, unless a line that is the `same` is logged; returns the one logged."""
        with self.lock:
            earlier = next(filter(same, self.lines()), None)
            if earlier is not None:
                return earlier
            self.path.parent.mkdir(parents=True, exist_ok=True)
            append_jsonl(self.path, line.model_dump(mode="json"))
        return line


class ChapterRatings:
    """How each chapter read, as the reader rated it at its end."""

    def __init__(self, directory: Path):
        self.log = _Log(directory / CHAPTER_RATINGS_FILE, LoggedRating)

    def rated(self, book: str, source_chapter: int) -> bool:
        """Whether the chapter has been rated."""
        return any(
            (line.book, line.source_chapter) == (book, source_chapter) for line in self.log.lines()
        )

    def record(self, book: str, source_chapter: int, rating: ChapterRating) -> LoggedRating:
        """Log the chapter's rating, unless it has one; returns the one that stands."""
        return self.log.record(
            LoggedRating(**rating.model_dump(), book=book, source_chapter=source_chapter),
            lambda line: (line.book, line.source_chapter) == (book, source_chapter),
        )


class ChapterQuizAnswers:
    """The reader's answers to the chapters' quizzes."""

    def __init__(self, directory: Path):
        self.log = _Log(directory / CHAPTER_QUIZZES_FILE, LoggedAnswer)

    def answers(self, book: str, quiz_id: str) -> dict[int, LoggedAnswer]:
        """Question number -> its latest answer, for one quiz."""
        return {
            line.question: line
            for line in self.log.lines()
            if (line.book, line.quiz) == (book, quiz_id)
        }

    def record(
        self, book: str, source_chapter: int, quiz: dict, answer: QuizAnswer
    ) -> LoggedAnswer:
        """Grade and log one answer to the stored `quiz` (once per id); returns its line."""
        question = quiz["questions"][answer.question]
        return self.log.record(
            LoggedAnswer(
                id=answer.id,
                time=answer.time,
                book=book,
                source_chapter=source_chapter,
                quiz=quiz["id"],
                question=answer.question,
                text=question["question"],
                options=question["options"],
                key=question["answer"],
                choice=answer.choice,
                correct=answer.choice == question["answer"],
                response_ms=answer.response_ms,
                replaces=answer.replaces,
            ),
            lambda line: line.id == answer.id,
        )


def shown_chapter_end(quiz: dict | None, answered: dict[int, LoggedAnswer], rated: bool) -> dict:
    """What the reader's page gets at a chapter's end: whether the chapter has been rated, and
    the questions of its stored `quiz` (none without one), with no key but of those answered."""
    return {
        "rated": rated,
        "quiz": None if quiz is None else quiz["id"],
        "questions": [
            {"question": question["question"], "options": question["options"]}
            for question in (quiz["questions"] if quiz else ())
        ],
        "answered": {
            number: {"choice": line.choice, "key": line.key, "id": line.id}
            for number, line in answered.items()
        },
    }
