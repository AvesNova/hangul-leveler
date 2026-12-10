"""The rewrite loop for one section (docs/SPEC.md, Rewriter, The loop):

  1. fact checks from the source, kept if the checker answers them right from the source;
     a held-out quiz, kept if a model without the text gets it wrong and one with it right
  2. a draft of the whole section (the rewriter is free to restructure)
  3. checks: the section's difficulty against the budget (band, dense windows) and the fact
     checks answered from the draft alone
  4. repairs: the rewriter sees the numbered draft and every problem, and replaces only the
     paragraphs it needs to; the whole section is checked again. Up to `rounds` repairs.
  5. the best attempt is kept: accepted if it has no problem, else the one with the least
     (failed facts weigh most)
  6. an editor makes one pass for naturalness, told to keep the difficulty; the edit is checked
     like any attempt and kept only if it is no worse and its rate moved by at most
     EDIT_RATE_DRIFT. The quiz is answered from the final text by a model.

Steps 2-5 work against `budget.for_rewriter()`, a little below the budget, because the edit
tends to make the text harder; the edit and the section's acceptance use the full budget.

Each rewriter call is a fresh conversation that starts with the same context and source,
so the provider caches that prefix across the section's draft and repairs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

from .difficulty import Budget, Difficulty, Problem, SectionScorer
from .marks import CUE, GLOSS, published
from .prompts import (
    DRAFT_FORMAT,
    EDITOR_SYSTEM,
    READER,
    REPAIR_SCHEMA,
    REPAIR_TASK,
    REWRITER_SYSTEM,
    numbered,
)
from .questions import (
    QUIZ_KEPT,
    Graded,
    Question,
    QuizFilter,
    check_facts,
    checkable_facts,
    filter_quiz,
    final_answers,
    write_facts,
    write_quiz,
)
from .roles import EDITOR, REWRITER, Calls
from .sections import Section

HARD_WORD_TAP = 0.2  # words of the source listed for the rewriter: tap chance at least this
HARD_WORDS_SHOWN = 80
PARAGRAPH_GROWTH_EOJEOL = 6  # a paragraph is listed as grown if at least this many eojeol
PARAGRAPH_GROWTH_RATIO = 1.5  # and this many times longer
SPOTS_SHOWN = 15
WORDS_PER_SPOT = 6
EDIT_RATE_DRIFT = 1.5  # expected taps per 100 eojeol the editor's pass may move the rate
FAILED_FACT_WEIGHT = 5.0  # in the attempt ranking, one lost fact ~ 5 taps per 100 eojeol over


@dataclass(frozen=True)
class Context:
    book_title: str
    names: tuple[str, ...]  # names and invented terms that occur in the section
    previous_rewrite: tuple[str, ...] = ()  # the previous section's final paragraphs
    next_source: tuple[str, ...] = ()  # the first paragraphs of the next section's source


def rewriter_system(budget: Budget) -> str:
    wide, narrow = budget.target.caps
    return REWRITER_SYSTEM.format(
        reader=READER,
        low=budget.target.low,
        high=budget.target.high,
        wide_eojeol=wide.eojeol,
        wide_taps=wide.taps,
        narrow_eojeol=narrow.eojeol,
        narrow_taps=narrow.taps,
        english_glosses=budget.english_glosses,
    )


def hard_words(difficulty: Difficulty) -> str:
    """The source's words most likely to be tapped: dictionary form, as written, the tap chance
    at each use in the section (it falls with repeats) and their sum, hardest sum first."""
    by_lemma: dict[str, list] = {}
    for word in difficulty.words:
        by_lemma.setdefault(word.lemma, []).append(word)
    ranked = sorted(by_lemma.values(), key=lambda words: -sum(w.tap for w in words))
    lines = []
    for words in ranked:
        if max(w.tap for w in words) < HARD_WORD_TAP or len(lines) == HARD_WORDS_SHOWN:
            continue
        uses = " → ".join(f"{w.tap:.0%}" for w in words)
        total = f" (sum {sum(w.tap for w in words):.2f})" if len(words) > 1 else ""
        lines.append(f"- {words[0].lemma} ({words[0].surface}): {uses}{total}")
    return "\n".join(lines)


def length_report(source: Difficulty, rewrite: Difficulty) -> str:
    """Eojeol of the rewrite against the source, and the paragraphs that grew most when the
    paragraphs still pair up one to one. Information, not a rule."""
    line = (
        f"Length: {rewrite.eojeol} eojeol, {rewrite.eojeol / max(source.eojeol, 1):.2f} times "
        f"the source's {source.eojeol}."
    )
    if len(source.paragraphs) != len(rewrite.paragraphs):
        return line
    grown = []
    for number, (before, after) in enumerate(
        zip(source.paragraphs, rewrite.paragraphs, strict=True), 1
    ):
        old, new = len(before.split()), len(after.split())
        if new >= old + PARAGRAPH_GROWTH_EOJEOL and new >= PARAGRAPH_GROWTH_RATIO * old:
            grown.append(f"[{number}] {old} → {new}")
    if grown:
        line += (
            " Paragraphs that grew most (often a sign of words replaced by descriptions): "
            + ", ".join(grown)
        )
    return line


def context_message(section: Section, context: Context, source: Difficulty, budget: Budget) -> str:
    """What every rewriter call of the section starts with (cached)."""
    parts = [
        f"<book>{context.book_title}: {section.chapter_title}, section {section.number} of "
        f"{section.count}</book>"
    ]
    if context.names:
        parts.append(f"<names>\n{', '.join(context.names)}\n</names>")
    if context.previous_rewrite:
        previous = "\n\n".join(context.previous_rewrite)
        parts.append(
            "<previous_section_rewritten>\nThe section before this one, as already rewritten "
            f"for the reader (for continuity of voice and story):\n\n{previous}\n"
            "</previous_section_rewritten>"
        )
    parts.append(f"<source_section>\n{numbered(section.paragraphs)}\n</source_section>")
    if context.next_source:
        parts.append(
            "<next_section_start>\nHow the source continues after this section (do not "
            f"rewrite it):\n\n{chr(10).join(context.next_source)}\n</next_section_start>"
        )
    low_taps = budget.target.low * source.eojeol / 100
    high_taps = budget.target.high * source.eojeol / 100
    parts.append(
        f"<difficulty>\nThe source has {source.expected_taps:.0f} expected taps in "
        f"{source.eojeol} eojeol ({source.rate:.1f} per 100). For a rewrite of about this "
        f"length the target is {low_taps:.0f} to {high_taps:.0f}.\n\n"
        "The source's words this reader is most likely to tap (dictionary form, as written, "
        f"chance of a tap per occurrence):\n{hard_words(source)}\n</difficulty>"
    )
    return "\n\n".join(parts)


def _spot_line(problem: Problem) -> str:
    spot = problem.spot
    paragraphs = sorted({p + 1 for p in spot.paragraphs})
    where = (
        f"paragraph {paragraphs[0]}"
        if len(paragraphs) == 1
        else f"paragraphs {paragraphs[0]}-{paragraphs[-1]}"
    )
    words = ", ".join(f"{w.surface} ({w.tap:.0%})" for w in spot.words[:WORDS_PER_SPOT])
    return f"- {where}: {problem.message}; hardest words there: {words}"


def check_report(
    source: Difficulty, difficulty: Difficulty, problems: list[Problem], facts: list[Graded]
) -> str:
    """The check results, as the rewriter sees them in a repair request."""
    lines = [
        f"Difficulty: {difficulty.expected_taps:.1f} expected taps in {difficulty.eojeol} "
        f"eojeol, {difficulty.rate:.2f} per 100 ({len(difficulty.supported(CUE))} explained "
        f"words, {len(difficulty.supported(GLOSS))} English glosses).",
        length_report(source, difficulty),
    ]
    for problem in problems:
        if problem.kind == "too_hard":
            lines.append(f"Too hard overall: {problem.message}.")
            words = sorted(difficulty.words, key=lambda w: -w.tap)[:25]
            listed = ", ".join(
                f"{w.surface} ({w.tap:.0%}, paragraph {w.paragraph + 1})"
                for w in words
                if w.tap >= HARD_WORD_TAP
            )
            if listed:
                lines.append(f"The hardest words left: {listed}")
        elif problem.kind == "glosses":
            lines.append(f"Too many English glosses: {problem.message}.")
        elif problem.kind == "too_easy":
            lines.append(
                f"Easier than needed: {problem.message}. You may bring back some of the "
                "author's own wording where the context makes it guessable."
            )
    spots = [p for p in problems if p.kind == "dense"]
    if spots:
        lines.append("Dense spots (unknown words too close together):")
        lines += [_spot_line(p) for p in spots[:SPOTS_SHOWN]]
        if len(spots) > SPOTS_SHOWN:
            lines.append(f"- and {len(spots) - SPOTS_SHOWN} more")
    failed = [g for g in facts if not g.correct]
    if failed:
        lines.append(
            "Facts of the source that a reader of your rewrite got wrong or could not find:"
        )
        for graded in failed:
            question = graded.question
            options = "".join(
                f" {letter}. {option}"
                for letter, option in zip("ABCD", question.options, strict=False)
            )
            source = ", ".join(f"[{p}]" for p in question.paragraphs)
            answered = "not stated" if graded.answered == "not_stated" else graded.answered
            lines.append(
                f"- {question.question}{options} Correct: {question.answer}; the reader "
                f"answered: {answered}. Source paragraphs {source}."
            )
    return "\n".join(lines)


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


@dataclass
class Attempt:
    kind: str  # draft | repair | edit
    paragraphs: list[str]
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
        return FAILED_FACT_WEIGHT * self.failed_facts + outside + dense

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


@dataclass
class SectionResult:
    section: Section
    facts_written: list[Graded]  # the checker's answers from the source
    quiz_written: list[QuizFilter]
    source: Difficulty
    attempts: list[Attempt] = field(default_factory=list)
    chosen: int = 0
    quiz_answers: list[Graded] = field(default_factory=list)
    accepted: bool = False  # the final text, on the full budget, with no lost fact

    @property
    def final(self) -> Attempt:
        return self.attempts[self.chosen]


def rewrite_section(
    calls: Calls,
    scorer: SectionScorer,
    budget: Budget,
    section: Section,
    context: Context,
    rounds: int = 3,
) -> SectionResult:
    facts_written = checkable_facts(calls, section, write_facts(calls, section))
    facts = [g.question for g in facts_written if g.correct]
    quiz_written = filter_quiz(calls, section, write_quiz(calls, section))
    quiz: list[Question] = [f.question for f in quiz_written if f.kept][:QUIZ_KEPT]
    source = scorer.difficulty(section.paragraphs)
    result = SectionResult(section, facts_written, quiz_written, source)

    aimed = budget.for_rewriter()
    system = rewriter_system(aimed)
    stable = {
        "type": "text",
        "text": context_message(section, context, source, aimed),
        "cache_control": {"type": "ephemeral"},
    }
    draft = calls.text(
        REWRITER,
        system,
        [{"role": "user", "content": [stable, {"type": "text", "text": DRAFT_FORMAT}]}],
        section.id,
    )
    paragraphs, kind, note = paragraphs_of(draft.text), "draft", ""
    for round_number in range(rounds + 1):
        difficulty = scorer.difficulty(paragraphs)
        attempt = Attempt(
            kind,
            paragraphs,
            difficulty,
            difficulty.problems(aimed),
            check_facts(calls, section.id, facts, [published(p) for p in paragraphs]),
            note,
        )
        result.attempts.append(attempt)
        if attempt.accepted or round_number == rounds:
            break
        request = (
            f"<your_rewrite>\n{numbered(paragraphs)}\n</your_rewrite>\n\n"
            f"<check_results>\n"
            f"{check_report(source, difficulty, attempt.problems, attempt.facts)}\n"
            f"</check_results>\n\n{REPAIR_TASK}"
        )
        reply = calls.json(
            REWRITER,
            system,
            [{"role": "user", "content": [stable, {"type": "text", "text": request}]}],
            section.id,
            REPAIR_SCHEMA,
        )
        paragraphs = apply_changes(paragraphs, reply["changes"])
        kind, note = "repair", reply["note"]
    result.chosen = min(
        range(len(result.attempts)), key=lambda i: result.attempts[i].badness(aimed)
    )
    edited = edit_pass(calls, scorer, budget, section, source, result.final, facts)
    if edited is not None:
        result.attempts.append(edited)
        if edit_kept(result.final, edited, budget):
            result.chosen = len(result.attempts) - 1
    final = result.final
    result.accepted = not final.failed_facts and not final.difficulty.problems(budget)
    result.quiz_answers = final_answers(
        calls, section.id, quiz, [published(p) for p in result.final.paragraphs]
    )
    return result


def edit_pass(
    calls: Calls,
    scorer: SectionScorer,
    budget: Budget,
    section: Section,
    source: Difficulty,
    chosen: Attempt,
    facts: list[Question],
) -> Attempt | None:
    """The editor's one pass for naturalness over the chosen attempt, checked like any attempt;
    None when the editor changed nothing."""
    request = (
        f"<source_section>\n{numbered(section.paragraphs)}\n</source_section>\n\n"
        f"<rewrite>\n{numbered(chosen.paragraphs)}\n</rewrite>\n\n"
        "<likely_taps>\nWords this reader is likely to tap (dictionary form, as written, chance "
        f"of a tap at each use).\n\nIn the source:\n{hard_words(source)}\n\n"
        f"In the rewrite:\n{hard_words(chosen.difficulty)}\n</likely_taps>"
    )
    reply = calls.json(
        EDITOR,
        EDITOR_SYSTEM.format(reader=READER),
        [{"role": "user", "content": request}],
        section.id,
        REPAIR_SCHEMA,
    )
    paragraphs = apply_changes(chosen.paragraphs, reply["changes"])
    if paragraphs == chosen.paragraphs:
        return None
    difficulty = scorer.difficulty(paragraphs)
    return Attempt(
        "edit",
        paragraphs,
        difficulty,
        difficulty.problems(budget),
        check_facts(calls, section.id, facts, [published(p) for p in paragraphs]),
        reply["note"],
    )


def edit_kept(before: Attempt, edited: Attempt, budget: Budget) -> bool:
    """The edit replaces the attempt it edited if, judged on the full budget, it is no worse on
    any check and left the difficulty about where it was."""
    before = replace(before, problems=before.difficulty.problems(budget))  # on the full budget
    return (
        edited.failed_facts <= before.failed_facts
        and len(edited.problems) <= len(before.problems)
        and edited.badness(budget) <= before.badness(budget)
        and abs(edited.difficulty.rate - before.difficulty.rate) <= EDIT_RATE_DRIFT
    )
