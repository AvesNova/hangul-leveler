"""The rewrite loop for one section (docs/SPEC.md, Rewriter, The loop):

  1. fact checks from the source, kept if the checker answers them right from the source;
     a held-out quiz, kept if a model without the text (names masked) gets it wrong and one
     with it right
  2. a draft of the whole section (the rewriter is free to restructure)
  3. checks: the section's difficulty against the budget (band, dense windows, no glosses) and
     the fact checks answered from the draft alone
  4. repairs: the rewriter sees the numbered draft and every problem, and replaces only the
     paragraphs it needs to; the whole section is checked again. Up to `rounds` repairs.
  5. the best attempt is kept: accepted if it has no problem, else the one with the least
     (failed facts weigh most)
  6. an editor makes one pass for naturalness, kept whole, paragraph by paragraph or not at
     all (editing.py); in the plan arm, the editor that works without the source. The quiz
     is answered from the final text by a model.

Steps 2-5 work against `budget.for_rewriter()`, a little below the budget, because the edit
tends to make the text harder; the edit and the section's acceptance use the full budget.

Caching: every rewriter call is a fresh conversation built from three cached blocks, from the
most to the least shared: the system prompt and the book with its names (the same for every
section of a chapter, cached for an hour, since a section takes several minutes), the section
(context, source, difficulty; cached for five minutes, its calls start a minute or two apart),
then the attempt's own request. Every rewriter call uses the same reply schema, which is part
of the prefix.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .attempt import (
    Attempt,
    all_paragraphs,
    apply_changes,
    checked_attempt,
    failed_fact_lines,
)
from .difficulty import Budget, Difficulty, Problem, SectionScorer
from .editing import EditResult, RetellingEditor, edit_pass
from .marks import CUE, published
from .plan import INTRODUCED, KEPT
from .planned import (
    PlanArm,
    PlanCheck,
    check_plan,
    plan_block,
    plan_check_report,
    plan_record,
    plan_system,
)
from .prompts import (
    CHANGES_SCHEMA,
    DRAFT_FORMAT,
    PLAN_CHANGES_SCHEMA,
    PLAN_DRAFT_FORMAT,
    PLAN_REPAIR_TASK,
    PROPOSALS_SCHEMA,
    READER,
    REPAIR_TASK,
    REWRITER_SYSTEM,
    numbered,
)
from .proposals import propose_and_choose
from .questions import (
    QUIZ_KEPT,
    FilteredQuiz,
    Graded,
    checkable_facts,
    filter_quiz,
    final_answers,
    write_facts,
    write_quiz,
)
from .roles import REWRITER, Calls
from .sections import Section

# Cache lifetimes of the rewriter's blocks (see the module docstring).
CHAPTER_CACHE = {"type": "ephemeral", "ttl": "1h"}
SECTION_CACHE = {"type": "ephemeral"}
SYSTEM_CACHE_TTL = "1h"

HARD_WORD_TAP = 0.2  # words of the source listed for the rewriter: tap chance at least this
HARD_WORDS_SHOWN = 80
PARAGRAPH_GROWTH_EOJEOL = 6  # a paragraph is listed as grown if at least this many eojeol
PARAGRAPH_GROWTH_RATIO = 1.5  # and this many times longer
SPOTS_SHOWN = 15
WORDS_PER_SPOT = 6
# One repair about halves what a retelling is over the budget by, which left most sections
# outside the band (comparison of 2026-12-13); two are allowed.
PLAN_REPAIRS = 2


@dataclass(frozen=True)
class Context:
    book_title: str
    names: tuple[str, ...]  # names and invented terms of the book up to this chapter
    previous_rewrite: tuple[str, ...] = ()  # the previous section's final paragraphs
    next_source: tuple[str, ...] = ()  # the first paragraphs of the next section's source
    # the whole chapter's source, for a rewriter that retells (the plan arm); empty: not shown
    chapter_source: tuple[str, ...] = ()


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


def book_message(context: Context) -> str:
    """What every rewriter call of a chapter starts with: the book, its names and, for the
    plan arm, the chapter's source."""
    parts = [f"<book>{context.book_title}</book>"]
    if context.names:
        parts.append(f"<names>\n{', '.join(context.names)}\n</names>")
    if context.chapter_source:
        chapter = "\n\n".join(context.chapter_source)
        parts.append(
            "<chapter_source>\nThe whole chapter in the source, so that you know where the "
            "story is going. You retell only the section you are given below, and reveal "
            f"nothing from later in the chapter before the source does.\n\n{chapter}\n"
            "</chapter_source>"
        )
    return "\n\n".join(parts)


def section_message(
    section: Section,
    context: Context,
    source: Difficulty,
    budget: Budget,
    vocabulary_plan: str | None = None,
) -> str:
    """What every rewriter call of the section continues with: context, source, and either the
    source's hard words with their tap chances or, in the plan arm, the vocabulary plan."""
    parts = [
        f"<section>{section.chapter_title}: section {section.number} of {section.count}</section>"
    ]
    if context.previous_rewrite:
        previous = "\n\n".join(context.previous_rewrite)
        parts.append(
            "<previous_section_rewritten>\nThe section before this one, as already rewritten "
            f"for the reader (for continuity of voice and story):\n\n{previous}\n"
            "</previous_section_rewritten>"
        )
    source_text = numbered(section.paragraphs, section.breaks)
    parts.append(f"<source_section>\n{source_text}\n</source_section>")
    if context.next_source:
        parts.append(
            "<next_section_start>\nHow the source continues after this section (do not "
            f"rewrite it):\n\n{chr(10).join(context.next_source)}\n</next_section_start>"
        )
    if vocabulary_plan is not None:
        parts.append(vocabulary_plan)
        return "\n\n".join(parts)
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


def rewriter_messages(book: str, section: str, request: str) -> list[dict]:
    """One rewriter call's messages: the chapter and section blocks cached, then the request."""
    content = [
        {"type": "text", "text": book, "cache_control": CHAPTER_CACHE},
        {"type": "text", "text": section, "cache_control": SECTION_CACHE},
        {"type": "text", "text": request},
    ]
    return [{"role": "user", "content": content}]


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
        "words).",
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
            lines.append(f"English glosses: {problem.message}.")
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
    lines += failed_fact_lines(facts)
    return "\n".join(lines)


@dataclass
class SectionResult:
    section: Section
    facts_written: list[Graded]  # the checker's answers from the source
    quiz_written: FilteredQuiz
    quiz_names: list[str]  # the names as the quiz writer spelled them
    source: Difficulty
    attempts: list[Attempt] = field(default_factory=list)
    chosen: int = 0
    edit: EditResult | None = None
    quiz_answers: list[Graded] = field(default_factory=list)
    accepted: bool = False  # the final text, on the full budget, with no lost fact
    plan: dict | None = None  # the plan arm's record (planned.plan_record)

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
    planned: PlanArm | None = None,
) -> SectionResult:
    """`planned`: the plan arm (planned.py): the rewriter follows the section's vocabulary plan
    and gets at most `PLAN_REPAIRS` repairs, for what the plan's own check finds."""
    facts_written = checkable_facts(calls, section, write_facts(calls, section))
    facts = [g.question for g in facts_written if g.correct]
    questions, quiz_names = write_quiz(calls, section)
    quiz_written = filter_quiz(calls, section, questions, [*context.names, *quiz_names])
    quiz = quiz_written.kept[:QUIZ_KEPT]
    source = scorer.difficulty(section.paragraphs)
    result = SectionResult(section, facts_written, quiz_written, quiz_names, source)

    aimed = budget.for_rewriter()
    book = book_message(context)
    if planned:
        system = plan_system(planned.reader, aimed)
        vocabulary_plan = plan_block(planned.plan, source)
        schema, draft_format, repair_task = PLAN_CHANGES_SCHEMA, PLAN_DRAFT_FORMAT, PLAN_REPAIR_TASK
        rounds = min(rounds, PLAN_REPAIRS)
        if planned.versions > 1:
            schema = PROPOSALS_SCHEMA
    else:
        system, vocabulary_plan = rewriter_system(aimed), None
        schema, draft_format, repair_task = CHANGES_SCHEMA, DRAFT_FORMAT, REPAIR_TASK
    section_text = section_message(section, context, source, aimed, vocabulary_plan)

    def rewriter_call(request: str) -> dict:
        return calls.json(
            REWRITER,
            system,
            rewriter_messages(book, section_text, request),
            section.id,
            schema,
            system_cache_ttl=SYSTEM_CACHE_TTL,
        )

    def plan_check(paragraphs: list[str]) -> PlanCheck:
        return check_plan(scorer, planned.plan, source, paragraphs, aimed)

    plan_checks: list[PlanCheck] = []
    kept_words_of_draft: list[dict] = []
    reply: dict = {}
    choices: list[dict] | None = None
    if planned and planned.versions > 1:
        result.attempts, plan_checks, choices = propose_and_choose(
            rewriter_call,
            lambda paragraphs, kind, note: checked_attempt(
                calls, scorer, aimed, section.id, facts, paragraphs, kind, note
            ),
            plan_check,
            scorer,
            planned.plan,
            source,
            aimed,
            planned.versions,
            rounds,
            planned.word_sheet,
        )
    else:
        reply = rewriter_call(draft_format)
        kept_words_of_draft = reply.get("kept_words", [])
        paragraphs, kind = all_paragraphs(reply["changes"]), "draft"
        for round_number in range(rounds + 1):
            attempt = checked_attempt(
                calls, scorer, aimed, section.id, facts, paragraphs, kind, reply["note"]
            )
            result.attempts.append(attempt)
            if planned:
                plan_checks.append(plan_check(paragraphs))
                finished = not plan_checks[-1].needs_repair(attempt.failed_facts)
                report = plan_check_report(plan_checks[-1], source, aimed, attempt.facts)
            else:
                finished = attempt.accepted
                report = check_report(source, attempt.difficulty, attempt.problems, attempt.facts)
            if finished or round_number == rounds:
                break
            request = (
                f"<your_rewrite>\n{numbered(paragraphs)}\n</your_rewrite>\n\n"
                f"<check_results>\n{report}\n</check_results>\n\n{repair_task}"
            )
            reply = rewriter_call(request)
            paragraphs, kind = apply_changes(paragraphs, reply["changes"]), "repair"
    if planned:
        # the repairs answer the plan's check, which the budget's ranking does not see: the
        # latest one stands that lost no fact the draft had
        draft = result.attempts[0]
        result.chosen = max(
            index
            for index, attempt in enumerate(result.attempts)
            if attempt.failed_facts <= draft.failed_facts
        )
    else:
        result.chosen = min(
            range(len(result.attempts)), key=lambda i: result.attempts[i].badness(aimed)
        )
    kept_words = reply.get("kept_words", []) if result.chosen else kept_words_of_draft
    retelling_editor = None
    if planned:
        keep = tuple(w.lemma for w in planned.plan.words if w.group in (KEPT, INTRODUCED))
        retelling_editor = RetellingEditor(planned.reader, context.names, keep)
    result.edit = edit_pass(calls, scorer, budget, section, result.final, facts, retelling_editor)
    result.attempts += result.edit.attempts
    if result.edit.chosen is not None:
        result.chosen = result.attempts.index(result.edit.chosen)
    final = result.final
    result.accepted = not final.failed_facts and not final.difficulty.problems(budget)
    if planned:
        result.plan = plan_record(
            planned.plan, plan_check(final.paragraphs), kept_words, plan_checks
        )
        if choices is not None:
            result.plan["choices"] = choices
    result.quiz_answers = final_answers(
        calls, section.id, quiz, [published(p) for p in final.paragraphs]
    )
    return result
