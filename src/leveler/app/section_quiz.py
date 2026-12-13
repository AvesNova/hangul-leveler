"""The held-out comprehension quiz after each section of a rewritten book.

The questions come from the rewrite run (`rewrite.json`, written by `leveler rewrite run`).
The reader gets them without the key, and each answer is posted, graded here and appended to
the private log `reader/section_quizzes.jsonl`, one line per answer. A line has a client id (a
retried post is recorded once), the book, chapter and section, the question number (from 0),
its text, options and key, the choice (a letter, or null for "I don't know"), whether it was
right, the response time and, for a misclick fixed afterwards, the id of the answer it replaces.
The latest answer to a question counts.

Before the questions the reader is asked once how the section read (easy, ok or hard): one
rating per section, asked at its end so that reading itself is not interrupted. Ratings go to
`reader/section_ratings.jsonl` (id, time, book, chapter, section, rating); the latest counts.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Literal

from pydantic import BaseModel

LETTERS = "ABCDE"


class QuizAnswer(BaseModel):
    id: str
    question: int
    choice: str | None  # A-E, or None: "I don't know"
    response_ms: int | None = None
    time: datetime
    replaces: str | None = None  # a misclick fix: the id of the answer it replaces


class SectionRating(BaseModel):
    id: str
    rating: Literal["easy", "ok", "hard"]
    time: datetime


class SectionRatings:
    """How each section read, as the reader rated it at its end."""

    def __init__(self, log: Path):
        self.log = log
        self.lock = Lock()

    def _records(self) -> list[dict]:
        if not self.log.is_file():
            return []
        lines = self.log.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    def latest(self, book: str, section: str) -> str | None:
        """The section's latest rating, or None if it has none."""
        with self.lock:
            records = self._records()
        ratings = [r["rating"] for r in records if r["book"] == book and r["section"] == section]
        return ratings[-1] if ratings else None

    def record(self, book: str, chapter: int, section: str, rating: SectionRating) -> None:
        """Log one rating (once per id)."""
        record = {
            "id": rating.id,
            "time": rating.time.isoformat(),
            "book": book,
            "chapter": chapter,
            "section": section,
            "rating": rating.rating,
        }
        with self.lock:
            if any(r["id"] == rating.id for r in self._records()):
                return
            self.log.parent.mkdir(parents=True, exist_ok=True)
            with self.log.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")


class SectionQuizzes:
    def __init__(self, log: Path):
        self.log = log
        self.lock = Lock()

    def _records(self) -> list[dict]:
        if not self.log.is_file():
            return []
        lines = self.log.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    def answers(self, book: str, section: str) -> dict[int, dict]:
        """Question number -> its latest answer record, for one section."""
        with self.lock:
            records = self._records()
        latest: dict[int, dict] = {}
        for record in records:
            if record["book"] == book and record["section"] == section:
                latest[record["question"]] = record
        return latest

    def record(self, book: str, chapter: int, quiz: dict, answer: QuizAnswer) -> dict:
        """Grade and log one answer (once per id); returns the graded record."""
        question = quiz["questions"][answer.question]
        record = {
            "id": answer.id,
            "time": answer.time.isoformat(),
            "book": book,
            "chapter": chapter,
            "section": quiz["section"],
            "question": answer.question,
            "text": question["question"],
            "options": question["options"],
            "key": question["answer"],
            "choice": answer.choice,
            "correct": answer.choice == question["answer"],
            "response_ms": answer.response_ms,
            "replaces": answer.replaces,
        }
        with self.lock:
            earlier = next((r for r in self._records() if r["id"] == answer.id), None)
            if earlier is not None:
                return earlier
            self.log.parent.mkdir(parents=True, exist_ok=True)
            with self.log.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record


def shown_quiz(quiz: dict, answered: dict[int, dict], rating: str | None = None) -> dict:
    """The quiz as the reader gets it: no key, except for questions already answered; and the
    section's rating, if it has one."""
    return {
        "section": quiz["section"],
        "rating": rating,
        "questions": [
            {"question": q["question"], "options": q["options"][: len(LETTERS)]}
            for q in quiz["questions"]
        ],
        "answered": {
            number: {"choice": r["choice"], "key": r["key"], "id": r["id"]}
            for number, r in answered.items()
        },
    }
