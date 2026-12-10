"""The held-out comprehension quiz after each section of a rewritten book.

The questions come from the rewrite run (`rewrite.json`, written by `leveler rewrite run`).
The reader gets them without the key, and each answer is posted, graded here and appended to
the private log `reader/section_quizzes.jsonl`, one line per answer. A line has a client id (a
retried post is recorded once), the book, chapter and section, the question number (from 0),
its text, options and key, the choice (a letter, or null for "I don't know"), whether it was
right, the response time and, for a misclick fixed afterwards, the id of the answer it replaces.
The latest answer to a question counts.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from threading import Lock

from pydantic import BaseModel

LETTERS = "ABCDE"


class QuizAnswer(BaseModel):
    id: str
    question: int
    choice: str | None  # A-E, or None: "I don't know"
    response_ms: int | None = None
    time: datetime
    replaces: str | None = None  # a misclick fix: the id of the answer it replaces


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


def shown_quiz(quiz: dict, answered: dict[int, dict]) -> dict:
    """The quiz as the reader gets it: no key, except for questions already answered."""
    return {
        "section": quiz["section"],
        "questions": [
            {"question": q["question"], "options": q["options"][: len(LETTERS)]}
            for q in quiz["questions"]
        ],
        "answered": {
            number: {"choice": r["choice"], "key": r["key"], "id": r["id"]}
            for number, r in answered.items()
        },
    }
