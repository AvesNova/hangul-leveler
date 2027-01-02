"""The held-out comprehension quiz of a source chapter: made once, stored with the book, asked
when the reader reaches the chapter's end (app/chapter_end.py).

`make_chapter_quiz` runs the whole chain (questions.py): the writer writes `QUIZ_WRITTEN`
questions from the chapter's source text, the options of those whose answer stands out by length
are repaired once, and two filters keep what a model answers wrong without the text and right
with it. Of the questions kept the reader is asked at most `QUIZ_SHOWN` (`spread_over_chapter`).

    books/<source book>/chapter_quizzes/chNN.json
        id               the chapter and a digest of the questions the reader is asked
        chapter          the source chapter's index
        text_digest      of the chapter's paragraphs (`breaks.paragraphs_digest`)
        paragraphs       how many paragraphs the chapter has
        questions        the questions the reader is asked, in reading order; may be none
        written, written_before_option_repair, option_repair, names, filter
                         every question written, with the filters' answers, and what was dropped
        made, cost_usd, code_commit, prompt_version, roles
                         when, and what made it

The file is written whole when the chain is finished, so there is never half a quiz. A quiz of the
chapter's present text is never made again, whatever settings or prompts change.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from itertools import accumulate
from pathlib import Path

from leveler.stored import write_whole

from .breaks import paragraphs_digest
from .option_lengths import LETTERS
from .prompts import PROMPT_VERSION
from .questions import (
    FilteredQuiz,
    OptionRepair,
    Question,
    filter_quiz,
    repair_option_lengths,
    write_quiz,
)
from .roles import QUIZ_FILTER, QUIZ_WRITER, Calls
from .sections import eojeol

QUIZZES_DIR = "chapter_quizzes"
# Of 40 questions on a chapter the filters kept 13 to 20, of 20 only 5 to 10 (two chapters,
# 2027-01-02).
QUIZ_WRITTEN = 40
QUIZ_SHOWN = 10
# The roles the chain calls.
QUIZ_ROLES = (QUIZ_WRITER, QUIZ_FILTER)

QUESTION_FIELDS = {"question", "options", "answer", "paragraphs"}

_LABEL = re.compile(r"ch(\d+)-quiz")


class ChapterQuizFileError(ValueError):
    """A stored chapter quiz that does not parse, lacks a field or cannot be asked."""


@dataclass(frozen=True)
class ChapterQuiz:
    """What `make_chapter_quiz` returns, with what it cost."""

    shown: list[Question]  # what the reader is asked, in reading order
    filtered: FilteredQuiz  # every question written, after the option repair
    option_repair: OptionRepair
    names: list[str]  # the names as the quiz writer spelled them
    cost_usd: float


def quiz_label(chapter: int) -> str:
    """What the calls of the quiz of source `chapter` are logged and booked under."""
    return f"ch{chapter:02d}-quiz"


def chapter_of_label(label: str) -> int:
    """The source chapter of a `quiz_label`; raises ValueError for any other label."""
    match = _LABEL.fullmatch(label)
    if match is None:
        raise ValueError(f"not the label of a chapter quiz: {label!r}")
    return int(match.group(1))


def spread_over_chapter(
    questions: Sequence[Question], paragraphs: Sequence[str], count: int = QUIZ_SHOWN
) -> list[Question]:
    """At most `count` of `questions`, spread over the chapter and in reading order.

    A question lies where the first source paragraph it names begins, in eojeol from the
    chapter's start. While there are too many, one of the two questions that lie closest together
    goes: the one whose other neighbour is nearer. Questions that cannot be asked are left out
    (`askable_questions`)."""
    starts = [0, *accumulate(eojeol(paragraph) for paragraph in paragraphs)]
    placed = [
        (starts[min(question.paragraphs) - 1], question)
        for question in askable_questions(questions, paragraphs)
    ]
    placed.sort(key=lambda item: item[0])  # stable: as written where the places are the same
    while len(placed) > count:
        places = [-math.inf, *(place for place, _ in placed), math.inf]
        gaps = [after - before for before, after in zip(places, places[1:], strict=False)]
        # question i lies between gaps i and i + 1: its nearer neighbour first, then the other
        del placed[min(range(len(placed)), key=lambda i: sorted(gaps[i : i + 2]))]
    return [question for _, question in placed]


def askable_questions(questions: Sequence[Question], paragraphs: Sequence[str]) -> list[Question]:
    """Those of `questions` that can be asked (`question_fault`: not one without five options,
    say), without the paragraph numbers they name beyond the chapter."""
    within = [
        replace(q, paragraphs=tuple(n for n in q.paragraphs if 1 <= n <= len(paragraphs)))
        for q in questions
    ]
    return [q for q in within if question_fault(_stored(q), len(paragraphs)) is None]


def question_fault(question: dict, paragraphs: int) -> str | None:
    """Why `question` (as it is stored) cannot be asked about a chapter of `paragraphs`
    paragraphs, or None when it can."""

    def is_text(value) -> bool:
        return isinstance(value, str) and bool(value.strip())

    if not isinstance(question, dict) or set(question) != QUESTION_FIELDS:
        return f"its fields are not {sorted(QUESTION_FIELDS)}"
    if not is_text(question["question"]):
        return "it has no text"
    options, answer, named = question["options"], question["answer"], question["paragraphs"]
    if not isinstance(options, list) or len(options) != len(LETTERS):
        return f"it has not the options {LETTERS[0]} to {LETTERS[-1]}"
    if not all(map(is_text, options)):
        return "an option has no text"
    if answer not in tuple(LETTERS):
        return "its answer is not the letter of an option"
    if not isinstance(named, list) or not named:
        return "it names no paragraph"
    if not all(type(number) is int and 1 <= number <= paragraphs for number in named):
        return f"it names a paragraph outside the chapter's {paragraphs}"
    return None


def make_chapter_quiz(
    calls: Calls, chapter: int, paragraphs: Sequence[str], names: Sequence[str]
) -> ChapterQuiz:
    """The quiz of source `chapter` with these `paragraphs`. `names`: the book's names and
    invented terms up to the chapter, masked in the closed-book test. Its cost is what
    `calls.budget` spent meanwhile, so `calls` must make no other calls at the same time."""
    spent_before = calls.budget.spent
    label = quiz_label(chapter)
    written, writer_names = write_quiz(calls, label, paragraphs, QUIZ_WRITTEN)
    repair = repair_option_lengths(calls, label, paragraphs, written)
    spelled = list(dict.fromkeys([*writer_names, *repair.names]))
    filtered = filter_quiz(calls, label, paragraphs, repair.questions, [*names, *spelled])
    shown = spread_over_chapter(filtered.kept, paragraphs)
    return ChapterQuiz(shown, filtered, repair, spelled, calls.budget.spent - spent_before)


def _stored(question: Question) -> dict:
    """`question` as the file has it."""
    return {
        "question": question.question,
        "options": list(question.options),
        "answer": question.answer,
        "paragraphs": list(question.paragraphs),
    }


def chapter_quiz_path(book_directory: Path, chapter: int) -> Path:
    """Where the quiz of source `chapter` of the source book in `book_directory` is kept."""
    return book_directory / QUIZZES_DIR / f"ch{chapter:02d}.json"


def store_chapter_quiz(
    book_directory: Path,
    chapter: int,
    paragraphs: Sequence[str],
    quiz: ChapterQuiz,
    calls: Calls,
    code_commit: str,
) -> Path:
    """Write the finished quiz whole, with what made it: `calls`' roles and `code_commit`."""
    questions = [_stored(question) for question in quiz.shown]
    digest = hashlib.sha1(json.dumps(questions, ensure_ascii=False).encode("utf-8")).hexdigest()
    record = {
        "id": f"ch{chapter:02d}-{digest[:8]}",
        "chapter": chapter,
        "text_digest": paragraphs_digest(list(paragraphs)),
        "paragraphs": len(paragraphs),
        "questions": questions,
        "written": [f.to_json() for f in quiz.filtered.questions],
        "written_before_option_repair": [q.to_json() for q in quiz.option_repair.written],
        "option_repair": {
            "flagged": quiz.option_repair.flagged,
            "replaced": quiz.option_repair.replaced,
        },
        "names": quiz.names,
        "filter": {
            **quiz.filtered.counts(),
            # of those kept: left out of what is shown, as they cannot be asked
            "kept_not_askable": len(quiz.filtered.kept)
            - len(askable_questions(quiz.filtered.kept, paragraphs)),
            **quiz.option_repair.counts(),
            "masks": quiz.filtered.masks,
        },
        "made": datetime.now(UTC).isoformat(timespec="seconds"),
        "cost_usd": round(quiz.cost_usd, 4),
        "code_commit": code_commit,
        "prompt_version": PROMPT_VERSION,
        "roles": {role: asdict(calls.roles[role]) for role in QUIZ_ROLES},
    }
    path = chapter_quiz_path(book_directory, chapter)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_whole(path, json.dumps(record, ensure_ascii=False, indent=1) + "\n")
    return path


def load_chapter_quiz(book_directory: Path, chapter: int) -> dict | None:
    """The stored quiz of source `chapter` (`id`, `text_digest`, `questions` and the rest), None
    when there is none; raises `ChapterQuizFileError` for a file that is not one."""
    path = chapter_quiz_path(book_directory, chapter)
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["chapter"] != chapter:
            raise ValueError(f"it is of chapter {record['chapter']}")
        for name in ("id", "text_digest"):
            if not isinstance(record[name], str) or not record[name]:
                raise ValueError(f"its {name} is not a text")
        if type(record["paragraphs"]) is not int or not isinstance(record["questions"], list):
            raise ValueError("its paragraphs are no number, or its questions no list")
        for number, question in enumerate(record["questions"], start=1):
            fault = question_fault(question, record["paragraphs"])
            if fault is not None:
                raise ValueError(f"question {number}: {fault}")
    except (ValueError, KeyError, TypeError) as error:
        raise ChapterQuizFileError(f"{path} is malformed: {error!r}") from error
    return record


def has_chapter_quiz(book_directory: Path, chapter: int, paragraphs: Sequence[str]) -> bool:
    """Whether the quiz of the chapter's present text is stored."""
    stored = load_chapter_quiz(book_directory, chapter)
    return stored is not None and stored["text_digest"] == paragraphs_digest(list(paragraphs))
