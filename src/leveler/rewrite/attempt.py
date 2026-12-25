"""One version of a section's rewrite, checked: its difficulty against a budget and its fact
checks answered from it alone; and how replies with paragraphs become a version.

The difficulty is computed at once. The fact check is a model call that starts when the attempt
is made and is waited for only when something first reads `Attempt.facts`: an `ease` reads only
the difficulty and the plan check, so its rewriter call runs while the previous attempt's check
is still out. A check that failed raises its error at that first read (and at every later one)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from leveler.learner.repeat_curve import PlacedUnit

from .difficulty import Budget, Difficulty, Problem, SectionScorer
from .marks import CUE, GLOSS, published
from .questions import Graded, Question, check_facts
from .roles import Calls
from .together import Pending

# The attempt of a book read as written: the section's source paragraphs, published exactly
AS_WRITTEN_ATTEMPT = "as_written"


@dataclass
class Attempt:
    kind: str  # draft | ease | fix | natural | as_written (AS_WRITTEN_ATTEMPT)
    paragraphs: list[str]  # with support marks
    difficulty: Difficulty
    problems: list[Problem]
    pending_facts: Pending[list[Graded]]  # the checker's answers, still coming
    note: str = ""

    @property
    def facts(self) -> list[Graded]:
        """The graded facts of this attempt; waits for the check. The same list every time, so
        a fact asked again can be replaced in it."""
        return self.pending_facts.result()

    @property
    def failed_facts(self) -> int:
        return sum(g.lost for g in self.facts)

    @property
    def failed_details(self) -> int:
        return sum(not g.correct and not g.question.counts_against_text for g in self.facts)

    def summary(self, budget: Budget, source: Difficulty) -> dict:
        d = self.difficulty
        return {
            "kind": self.kind,
            "level": d.level(budget),
            "eojeol": d.eojeol,
            "length_ratio": round(d.eojeol / max(source.eojeol, 1), 3),
            "cues": [w.surface for w in d.supported(CUE)],
            "glosses": [w.surface for w in d.supported(GLOSS)],
            "expected_taps": round(d.expected_taps, 2),
            "rate": round(d.rate, 3),
            "window_max": {c.eojeol: round(d.window_max(c.eojeol), 3) for c in budget.target.caps},
            "problems": [p.message for p in self.problems],
            "failed_facts": self.failed_facts,
            "failed_details": self.failed_details,
            "fact_answers": [g.answered for g in self.facts],
            "note": self.note,
            "paragraphs": self.paragraphs,
        }


def checked_attempt(
    calls: Calls,
    scorer: SectionScorer,
    budget: Budget,
    section_id: str,
    facts: list[Question],
    paragraphs: list[str],
    units_before: Sequence[PlacedUnit],
    kind: str,
    note: str = "",
) -> Attempt:
    """Score `paragraphs` against `budget`, after `units_before` (the content units within
    one section's length before the section, `SectionScorer.units_before`), and have the
    checker answer the facts from them. The checker's call starts now and is not waited for:
    see the module docstring."""
    difficulty = scorer.difficulty(paragraphs, units_before)
    rewrite = [published(p) for p in paragraphs]
    return Attempt(
        kind,
        paragraphs,
        difficulty,
        difficulty.problems(budget),
        Pending(lambda: check_facts(calls, section_id, facts, rewrite)),
        note,
    )


def paragraphs_of(text: str) -> list[str]:
    """Paragraphs of a reply: blank-line separated, stripped, any [n] numbering removed."""
    parts = re.split(r"\n[ \t]*\n", text.strip())
    return [re.sub(r"^\[\d+\]\s*", "", p.strip()) for p in parts if p.strip()]


def apply_changes(paragraphs: list[str], changes: list[dict]) -> list[str]:
    """Replace numbered paragraphs (from 1); a text may split into several or be empty."""
    replaced = {
        c["paragraph"]: c["text"] for c in changes if 1 <= c["paragraph"] <= len(paragraphs)
    }
    result = []
    for number, paragraph in enumerate(paragraphs, 1):
        if number in replaced:
            result.extend(paragraphs_of(replaced[number]))
        else:
            result.append(paragraph)
    return result


def all_paragraphs(changes: list[dict]) -> list[str]:
    """A whole section given as changes (a draft): every text in paragraph-number order."""
    ordered = sorted(changes, key=lambda change: change["paragraph"])
    return [paragraph for change in ordered for paragraph in paragraphs_of(change["text"])]


def failed_fact_lines(facts: list[Graded]) -> list[str]:
    """The facts a reader of the rewrite got wrong, as the rewriter sees them in a fix
    request (none failed: no lines)."""
    failed = [graded for graded in facts if graded.lost]
    if not failed:
        return []
    lines = ["Facts of the source that a reader of your rewrite got wrong or could not find:"]
    for graded in failed:
        question = graded.question
        options = "".join(
            f" {letter}. {option}" for letter, option in zip("ABCD", question.options, strict=False)
        )
        source = ", ".join(f"[{p}]" for p in question.paragraphs)
        answered = "not stated" if graded.answered == "not_stated" else graded.answered
        lines.append(
            f"- {question.question}{options} Correct: {question.answer}; the reader "
            f"answered: {answered}. Source paragraphs {source}."
        )
    return lines
