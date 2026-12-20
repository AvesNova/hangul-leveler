"""Fact checks and the held-out quiz of a section: writing, filtering and answering them.

Fact checks (yes/no or A-D, in Korean) are written from the source and answered by the checker
from the rewrite alone; a wrong or not_stated answer is a lost fact, sent back to the rewriter. A
fact check the checker gets wrong on the *source* is dropped first: the question or the checker is
at fault there, not the rewrite.

The quiz (A-E) is held out: the rewriter never sees it. A question is kept only if a model
without the text guesses it wrong (closed book; otherwise it is answerable from general
knowledge or the options) and a model with the source answers it right (open book; otherwise
it is ambiguous or wrongly keyed). Before the filters, questions whose correct option stands
out by its length (option_lengths.py) go back to the quiz writer once, to even out their
options. The closed-book model sees the story's names replaced by
placeholders (masking.py), so it cannot answer from memory of the published novel. The quiz
is answered once by a model from the final rewrite and later by the owner after reading.

Answers are one word each, so grading is a string comparison in code.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .masking import mask_names
from .option_lengths import answer_stands_out, merge_repairs, repair_listing, standing_out
from .prompts import (
    ANSWER_BLIND_SYSTEM,
    ANSWER_FROM_TEXT_SYSTEM,
    ANSWERS_SCHEMA,
    FACTS_AUDIT_SCHEMA,
    FACTS_AUDIT_SYSTEM,
    FACTS_SCHEMA,
    FACTS_SYSTEM,
    QUIZ_OPTIONS_SCHEMA,
    QUIZ_OPTIONS_SYSTEM,
    QUIZ_SCHEMA,
    QUIZ_SYSTEM,
    numbered,
)
from .roles import (
    ANSWERER,
    CHECKER,
    FACT_AUDITOR,
    FACT_WRITER,
    QUIZ_FILTER,
    QUIZ_WRITER,
    Calls,
    ReplyCutOff,
)
from .sections import Section
from .together import run_together

EOJEOL_PER_FACT = 40  # dense while the loop is being checked; can be cut later
QUIZ_WRITTEN = 20
QUIZ_KEPT = 8
NOT_STATED = "not_stated"
OK = "ok"
NOT_JUDGED = "not_judged"  # the audit's reply gave no verdict for the fact
DETAIL = "detail"


@dataclass(frozen=True)
class Question:
    question: str
    options: tuple[str, ...]
    answer: str  # yes | no | a letter
    paragraphs: tuple[int, ...]  # source paragraphs (from 1) that state it
    # story | character | detail: fact checks only (the quiz has none). A detail never counts
    # against a text: it is answered and recorded but is not a lost fact.
    importance: str | None = None

    @property
    def counts_against_text(self) -> bool:
        return self.importance != DETAIL

    def to_json(self) -> dict:
        data = asdict(self)
        if self.importance is None:
            del data["importance"]
        return data

    @classmethod
    def from_json(cls, data: dict) -> Question:
        return cls(
            data["question"],
            tuple(data["options"]),
            data["answer"],
            tuple(data["paragraphs"]),
            data.get("importance"),
        )


def question_list(questions: list[Question]) -> str:
    lines = []
    for number, question in enumerate(questions, 1):
        lines.append(f"{number}. {question.question}")
        for letter, option in zip("ABCDE", question.options, strict=False):
            lines.append(f"   {letter}. {option}")
    return "\n".join(lines)


def _source_message(section: Section) -> str:
    return f"<section>\n{numbered(section.paragraphs)}\n</section>"


def write_facts(calls: Calls, section: Section) -> list[Question]:
    count = max(4, round(section.eojeol / EOJEOL_PER_FACT))
    reply = calls.json(
        FACT_WRITER,
        FACTS_SYSTEM.format(count=count),
        [{"role": "user", "content": _source_message(section)}],
        section.id,
        FACTS_SCHEMA,
    )
    return [
        Question.from_json({**fact, "options": fact["options"] if fact["kind"] == "choice" else []})
        for fact in reply["facts"]
    ]


def write_quiz(
    calls: Calls, section: Section, count: int = QUIZ_WRITTEN
) -> tuple[list[Question], list[str]]:
    """The questions, and the names as the writer spelled them in the questions."""
    reply = calls.json(
        QUIZ_WRITER,
        QUIZ_SYSTEM.format(count=count),
        [{"role": "user", "content": _source_message(section)}],
        section.id,
        QUIZ_SCHEMA,
    )
    questions = [Question.from_json(q) for q in reply["questions"] if q["options"]]
    return questions, list(reply["names"])


@dataclass(frozen=True)
class OptionRepair:
    """The quiz before and after the one repair of options that stand out by length."""

    written: list[Question]  # the quiz as the writer first wrote it
    questions: list[Question]  # the quiz with the repaired options put in
    flagged: list[int]  # numbers (from 1) of the questions sent for repair
    replaced: list[int]  # numbers of the questions whose repair was usable and put in
    names: list[str]  # the names as the writer spelled them in the repaired options

    def counts(self) -> dict:
        return {
            "answer_stands_out_before_repair": len(self.flagged),
            "option_repairs_replaced": len(self.replaced),
        }

    def to_json(self) -> dict:
        return {
            "written": [q.to_json() for q in self.written],
            "questions": [q.to_json() for q in self.questions],
            "flagged": self.flagged,
            "replaced": self.replaced,
            "names": self.names,
        }

    @classmethod
    def from_json(cls, data: dict) -> OptionRepair:
        return cls(
            [Question.from_json(q) for q in data["written"]],
            [Question.from_json(q) for q in data["questions"]],
            list(data["flagged"]),
            list(data["replaced"]),
            list(data["names"]),
        )


def repair_option_lengths(calls: Calls, section: Section, quiz: list[Question]) -> OptionRepair:
    """The quiz with the options rewritten of every question whose correct option stands out
    by length: one call to the quiz writer, made only when a question is flagged, and never
    repeated (a question still flagged afterwards is counted, in `FilteredQuiz.counts`). A
    reply cut off at the output limit repairs nothing: the quiz stays as written, since a
    flaw in the quiz must not stop the section from being written."""
    flagged = standing_out(quiz)
    if not flagged:
        return OptionRepair(quiz, quiz, [], [], [])
    listing = repair_listing(quiz, flagged)
    content = f"{_source_message(section)}\n\n<questions>\n{listing}\n</questions>"
    try:
        reply = calls.json(
            QUIZ_WRITER,
            QUIZ_OPTIONS_SYSTEM,
            [{"role": "user", "content": content}],
            section.id,
            QUIZ_OPTIONS_SCHEMA,
        )
    except ReplyCutOff:
        return OptionRepair(quiz, quiz, flagged, [], [])
    repaired, replaced = merge_repairs(quiz, flagged, reply.get("questions") or [])
    names = [name for name in reply.get("names") or [] if isinstance(name, str)]
    return OptionRepair(quiz, repaired, flagged, replaced, names)


def answer(
    calls: Calls,
    role: str,
    section_id: str,
    questions: list[Question],
    passage: list[str] | tuple[str, ...] | None,
) -> list[str]:
    """One answer per question; `passage` None answers blind (closed book)."""
    if not questions:
        return []
    listing = f"<questions>\n{question_list(questions)}\n</questions>"
    if passage is None:
        system, content = ANSWER_BLIND_SYSTEM, listing
    else:
        system = ANSWER_FROM_TEXT_SYSTEM
        content = f"<passage>\n{numbered(passage)}\n</passage>\n\n{listing}"
    reply = calls.json(
        role, system, [{"role": "user", "content": content}], section_id, ANSWERS_SCHEMA
    )
    by_number = {item["number"]: item["answer"] for item in reply["answers"]}
    return [by_number.get(number, NOT_STATED) for number in range(1, len(questions) + 1)]


@dataclass(frozen=True)
class Graded:
    question: Question
    answered: str

    @property
    def correct(self) -> bool:
        return self.answered == self.question.answer

    @property
    def lost(self) -> bool:
        """Answered wrong, and a fact that counts against a text (a wrong detail does not)."""
        return not self.correct and self.question.counts_against_text

    def to_json(self) -> dict:
        return {"question": self.question.to_json(), "answered": self.answered}

    @classmethod
    def from_json(cls, data: dict) -> Graded:
        return cls(Question.from_json(data["question"]), data["answered"])


def grade(questions: list[Question], answers: list[str]) -> list[Graded]:
    return [Graded(q, a) for q, a in zip(questions, answers, strict=True)]


def checkable_facts(calls: Calls, section: Section, facts: list[Question]) -> list[Graded]:
    """The checker's answers to the fact checks from the source (a fact is kept if correct and
    then audited)."""
    return grade(facts, answer(calls, CHECKER, section.id, facts, section.paragraphs))


@dataclass(frozen=True)
class FactAudit:
    verdict: str  # a verdict of FACTS_AUDIT_SCHEMA, or not_judged
    why: str

    @property
    def keeps_fact(self) -> bool:
        """A fact stays unless the audit found it faulty; one it did not judge stays."""
        return self.verdict in (OK, NOT_JUDGED)

    def to_json(self) -> dict:
        return {"verdict": self.verdict, "why": self.why}

    @classmethod
    def from_json(cls, data: dict) -> FactAudit:
        return cls(data["verdict"], data["why"])


def audit_listing(facts: list[Question]) -> str:
    lines = []
    for number, fact in enumerate(facts, 1):
        lines.append(f"{number}. {fact.question}")
        for letter, option in zip("ABCD", fact.options, strict=False):
            lines.append(f"   {letter}. {option}")
        lines.append(f"   marked answer: {fact.answer}")
    return "\n".join(lines)


def audit_facts(calls: Calls, section: Section, facts: list[Question]) -> list[FactAudit]:
    """One audit per fact, in order: the fact auditor reads the section and judges every fact
    check (names, who does what, direction of causes; `FACTS_AUDIT_SYSTEM`). No call is made
    for no facts. A fact with no verdict in the reply, or all of them when the reply is cut
    off at the output limit, is `not_judged`: a flaw in the audit must not stop the section."""
    if not facts:
        return []
    content = f"{_source_message(section)}\n\n<questions>\n{audit_listing(facts)}\n</questions>"
    try:
        reply = calls.json(
            FACT_AUDITOR,
            FACTS_AUDIT_SYSTEM,
            [{"role": "user", "content": content}],
            section.id,
            FACTS_AUDIT_SCHEMA,
        )
    except ReplyCutOff:
        return [FactAudit(NOT_JUDGED, "") for _ in facts]
    by_number = {
        item["fact"]: FactAudit(item["verdict"], item["why"]) for item in reply["verdicts"]
    }
    return [by_number.get(number, FactAudit(NOT_JUDGED, "")) for number in range(1, len(facts) + 1)]


def check_facts(
    calls: Calls, section_id: str, facts: list[Question], rewrite: list[str]
) -> list[Graded]:
    return grade(facts, answer(calls, CHECKER, section_id, facts, rewrite))


@dataclass
class QuizFilter:
    question: Question
    closed_book: str
    open_book: str

    @property
    def kept(self) -> bool:
        return self.closed_book != self.question.answer and self.open_book == self.question.answer

    @property
    def answer_longest(self) -> bool:
        """The right option is longer than every wrong one: a tell a guesser can use (logged,
        not filtered; in the first two sections it held for 26 of 40 questions, chance 8)."""
        lengths = [len(option) for option in self.question.options]
        right = "ABCDE".index(self.question.answer)
        return all(lengths[right] > length for i, length in enumerate(lengths) if i != right)

    def to_json(self) -> dict:
        return {
            **self.question.to_json(),
            "closed_book": self.closed_book,
            "open_book": self.open_book,
            "answer_longest": self.answer_longest,
            "answer_stands_out": answer_stands_out(self.question),
        }

    @classmethod
    def from_json(cls, data: dict) -> QuizFilter:
        """The inverse of `to_json`; the two derived flags in it are computed again."""
        return cls(Question.from_json(data), data["closed_book"], data["open_book"])


@dataclass
class FilteredQuiz:
    questions: list[QuizFilter]
    masks: dict[str, str]  # name -> placeholder in the closed-book test

    @property
    def kept(self) -> list[Question]:
        return [f.question for f in self.questions if f.kept]

    def to_json(self) -> dict:
        return {"questions": [f.to_json() for f in self.questions], "masks": self.masks}

    @classmethod
    def from_json(cls, data: dict) -> FilteredQuiz:
        return cls([QuizFilter.from_json(f) for f in data["questions"]], dict(data["masks"]))

    def counts(self) -> dict:
        """How many questions each filter dropped (a question can fail both)."""
        return {
            "written": len(self.questions),
            "dropped_closed_book": sum(f.closed_book == f.question.answer for f in self.questions),
            "dropped_open_book": sum(f.open_book != f.question.answer for f in self.questions),
            "kept": sum(f.kept for f in self.questions),
            "answer_longest": sum(f.answer_longest for f in self.questions),
            "answer_longest_kept": sum(f.answer_longest and f.kept for f in self.questions),
            "answer_stands_out": sum(answer_stands_out(f.question) for f in self.questions),
            "answer_stands_out_kept": sum(
                answer_stands_out(f.question) and f.kept for f in self.questions
            ),
        }


def closed_book_answers(
    calls: Calls, section_id: str, quiz: list[Question], names: list[str]
) -> tuple[list[str], dict[str, str]]:
    """Answers without the text, with every name masked; and the masks used."""
    masked, masks = mask_names(quiz, names)
    return answer(calls, QUIZ_FILTER, section_id, masked, None), masks


def filter_quiz(
    calls: Calls, section: Section, quiz: list[Question], names: list[str]
) -> FilteredQuiz:
    # the two askings read nothing of each other: they go out together
    (closed, masks), opened = run_together(
        [
            lambda: closed_book_answers(calls, section.id, quiz, names),
            lambda: answer(calls, QUIZ_FILTER, section.id, quiz, section.paragraphs),
        ]
    )
    filters = [QuizFilter(q, c, o) for q, c, o in zip(quiz, closed, opened, strict=True)]
    return FilteredQuiz(filters, masks)


def final_answers(
    calls: Calls, section_id: str, quiz: list[Question], rewrite: list[str]
) -> list[Graded]:
    return grade(quiz, answer(calls, ANSWERER, section_id, quiz, rewrite))
