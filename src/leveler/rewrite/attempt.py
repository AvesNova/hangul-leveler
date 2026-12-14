"""One version of a section's rewrite, checked: its difficulty against a budget and its fact
checks answered from it alone; and how replies with paragraphs become a version."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .difficulty import Budget, Difficulty, Problem, SectionScorer
from .marks import CUE, GLOSS, published
from .questions import Graded, Question, check_facts
from .roles import Calls

FAILED_FACT_WEIGHT = 5.0  # in the attempt ranking, one lost fact ~ 5 taps per 100 eojeol over
GLOSS_PROBLEM_WEIGHT = 1.0  # ... and a gloss problem ~ 1


@dataclass
class Attempt:
    kind: str  # draft | repair | edit | edit_mixed | natural
    paragraphs: list[str]  # with support marks
    difficulty: Difficulty
    problems: list[Problem]
    facts: list[Graded]
    note: str = ""

    @property
    def failed_facts(self) -> int:
        return sum(not g.correct for g in self.facts)

    @property
    def accepted(self) -> bool:
        return not self.problems and not self.failed_facts

    def badness(self, budget: Budget) -> float:
        rate = self.difficulty.rate
        outside = max(rate - budget.accept.high, budget.accept.low - rate, 0.0)
        dense = sum(p.spot.peak - p.spot.cap.taps for p in self.problems if p.spot)
        glosses = sum(p.kind == "glosses" for p in self.problems)
        return (
            FAILED_FACT_WEIGHT * self.failed_facts
            + outside
            + dense
            + GLOSS_PROBLEM_WEIGHT * glosses
        )

    def summary(self, budget: Budget, source: Difficulty) -> dict:
        d = self.difficulty
        return {
            "kind": self.kind,
            "accepted": self.accepted,
            "eojeol": d.eojeol,
            "length_ratio": round(d.eojeol / max(source.eojeol, 1), 3),
            "cues": [w.surface for w in d.supported(CUE)],
            "glosses": [w.surface for w in d.supported(GLOSS)],
            "expected_taps": round(d.expected_taps, 2),
            "rate": round(d.rate, 3),
            "window_max": {c.eojeol: round(d.window_max(c.eojeol), 3) for c in budget.target.caps},
            "problems": [p.message for p in self.problems],
            "failed_facts": self.failed_facts,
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
    kind: str,
    note: str = "",
) -> Attempt:
    """Score `paragraphs` against `budget` and have the checker answer the facts from them."""
    difficulty = scorer.difficulty(paragraphs)
    return Attempt(
        kind,
        paragraphs,
        difficulty,
        difficulty.problems(budget),
        check_facts(calls, section_id, facts, [published(p) for p in paragraphs]),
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
    """The facts a reader of the rewrite got wrong, as the rewriter sees them in a repair
    request (none failed: no lines)."""
    failed = [graded for graded in facts if not graded.correct]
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
