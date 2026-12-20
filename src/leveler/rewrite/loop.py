"""The rewrite loop for one section (docs/SPEC.md, Rewriter, The loop):

  1. fact checks from the source, kept if the checker answers them right from the source and
     an audit (questions.audit_facts) finds them sound;
     a held-out quiz, its options evened out once where the answer stands out by length,
     kept if a model without the text (names masked) gets it wrong and one with it right.
     The two chains read nothing of each other and run at the same time (`prepare_section`);
     inside the quiz chain the closed-book and the open-book answers do too; the preparation
     needs only the source section, so the writer of the section before may make it ahead and
     store it (prepared.py), and `rewrite_section` then starts at the draft
  2. the retelling (retelling.py): the rewriter follows the section's vocabulary plan
     (planned.py) through the arm's passes, each checked against the plan and the fact checks
  3. the quiz is answered from the final text by a model

The passes work against `budget.for_rewriter()`, a little below the budget, because the later
passes tend to make the text harder; the section's level uses the full budget. Every score
of the section (the source's, the plan's check, each attempt's, its level) is taken after
one section's length of the text before it (`units_before`, `SectionScorer.units_before`),
as the reader scores it.

Caching: every rewriter call is a fresh conversation built from three cached blocks, from the
most to the least shared: the system prompt and the book with its names (the same for every
section of a chapter, cached for an hour, since a section takes several minutes), the section
(context, source, difficulty; cached for five minutes, its calls start a minute or two apart),
then the attempt's own request. Every rewriter call uses the same reply schema, which is part
of the prefix.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from leveler.learner.repeat_curve import PlacedUnit

from .attempt import Attempt
from .difficulty import Budget, Difficulty, SectionScorer
from .marks import published
from .planned import (
    PlanArm,
    plan_block,
    plan_record,
    plan_system,
)
from .prepared import Preparation
from .prompts import PLAN_CHANGES_SCHEMA, numbered
from .questions import (
    FactAudit,
    FilteredQuiz,
    Graded,
    OptionRepair,
    audit_facts,
    checkable_facts,
    filter_quiz,
    final_answers,
    repair_option_lengths,
    write_facts,
    write_quiz,
)
from .retelling import Workshop, retell
from .roles import REWRITER, Calls
from .sections import Section
from .style import pronoun_rate
from .together import run_together

# Cache lifetimes of the rewriter's blocks (see the module docstring).
CHAPTER_CACHE = {"type": "ephemeral", "ttl": "1h"}
SECTION_CACHE = {"type": "ephemeral"}
SYSTEM_CACHE_TTL = "1h"


@dataclass(frozen=True)
class Context:
    book_title: str
    names: tuple[str, ...]  # names and invented terms of the book up to this chapter
    previous_rewrite: tuple[str, ...] = ()  # the previous section's final paragraphs
    next_source: tuple[str, ...] = ()  # the first paragraphs of the next section's source
    # the whole chapter's source, so the rewriter knows where the story goes; empty: not shown
    chapter_source: tuple[str, ...] = ()


def book_message(context: Context) -> str:
    """What every rewriter call of a chapter starts with: the book, its names and the
    chapter's source."""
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
    vocabulary_plan: str,
) -> str:
    """What every rewriter call of the section continues with: context, source and the
    section's vocabulary plan (planned.plan_block)."""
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
    parts.append(vocabulary_plan)
    return "\n\n".join(parts)


def rewriter_messages(book: str, section: str, request: str) -> list[dict]:
    """One rewriter call's messages: the chapter and section blocks cached, then the request."""
    content = [
        {"type": "text", "text": book, "cache_control": CHAPTER_CACHE},
        {"type": "text", "text": section, "cache_control": SECTION_CACHE},
        {"type": "text", "text": request},
    ]
    return [{"role": "user", "content": content}]


@dataclass
class SectionResult:
    section: Section
    facts_written: list[Graded]  # the checker's answers from the source
    # per fact written: its audit, None for a fact the checker got wrong on the source
    fact_audits: list[FactAudit | None]
    quiz_written: FilteredQuiz  # the quiz after the option repair, as the filters saw it
    quiz_names: list[str]  # the names as the quiz writer spelled them
    quiz_option_repair: OptionRepair  # the quiz as first written, and what was repaired
    source: Difficulty
    attempts: list[Attempt] = field(default_factory=list)
    chosen: int = 0
    quiz_answers: list[Graded] = field(default_factory=list)
    level: str = ""  # where the final text's difficulty lies on the full budget (difficulty.py)
    plan: dict = field(default_factory=dict)  # the retelling's record (planned.plan_record)
    # what a stored preparation cost when it was made: it counts for this section as if the
    # section had prepared itself, but was not spent by this run's calls
    prepared_cost: float = 0.0

    @property
    def final(self) -> Attempt:
        return self.attempts[self.chosen]


def prepare_section(calls: Calls, section: Section, context: Context) -> Preparation:
    """The fact chain and the quiz chain of a section, made at the same time.

    What each call needs: the fact writer, the section; the checker on the facts, the facts; the
    audit, the facts the checker got right; the quiz writer, the section; the option repair, the
    quiz; the closed-book and open-book answers, the repaired quiz and its names. Nothing in the
    quiz chain reads the fact chain, so they are independent (and `rewrite_section` reads the quiz
    only after the retelling). Its cost is what `calls.budget` spent meanwhile, so `calls` must
    make no other calls at the same time."""
    spent_before = calls.budget.spent

    def fact_chain() -> tuple[list[Graded], list[FactAudit | None], list]:
        facts_written = checkable_facts(calls, section, write_facts(calls, section))
        checked = [g.question for g in facts_written if g.correct]
        audits = iter(audit_facts(calls, section, checked))
        fact_audits = [next(audits) if g.correct else None for g in facts_written]
        facts = [
            g.question
            for g, audit in zip(facts_written, fact_audits, strict=True)
            if audit is not None and audit.keeps_fact
        ]
        return facts_written, fact_audits, facts

    def quiz_chain() -> tuple[list[str], OptionRepair, FilteredQuiz]:
        questions, quiz_names = write_quiz(calls, section)
        option_repair = repair_option_lengths(calls, section, questions)
        quiz_names = list(dict.fromkeys([*quiz_names, *option_repair.names]))
        quiz_written = filter_quiz(
            calls, section, option_repair.questions, [*context.names, *quiz_names]
        )
        return quiz_names, option_repair, quiz_written

    (facts_written, fact_audits, _), (quiz_names, option_repair, quiz_written) = run_together(
        [fact_chain, quiz_chain]
    )
    return Preparation(
        facts_written,
        fact_audits,
        quiz_names,
        option_repair,
        quiz_written,
        calls.budget.spent - spent_before,
    )


def rewrite_section(
    calls: Calls,
    scorer: SectionScorer,
    budget: Budget,
    section: Section,
    context: Context,
    planned: PlanArm,
    units_before: tuple[PlacedUnit, ...],
    preparation: Preparation | None = None,
) -> SectionResult:
    """The section retold (retelling.py): the rewriter follows the section's vocabulary plan
    through the arm's passes. `units_before`: the content units within one section's length
    before the section (`SectionScorer.units_before`). `preparation`: the section's stored
    preparation (prepared.py), made by another set of calls; without it the section prepares
    itself. Either way its cost counts against the section's cost limit and is in its record."""
    spent_before = calls.budget.spent
    prepared_cost = 0.0
    if preparation is None:
        preparation = prepare_section(calls, section, context)
    else:
        prepared_cost = preparation.cost_usd
        spent_before -= prepared_cost  # as if this run's calls had spent it
    facts, quiz = preparation.facts, preparation.quiz
    source = scorer.difficulty(section.paragraphs, units_before)
    result = SectionResult(
        section,
        preparation.facts_written,
        preparation.fact_audits,
        preparation.quiz_written,
        preparation.quiz_names,
        preparation.option_repair,
        source,
        prepared_cost=prepared_cost,
    )

    aimed = budget.for_rewriter()
    book = book_message(context)
    system = plan_system(planned.reader, aimed, planned.brief)
    section_text = section_message(section, context, plan_block(planned.plan, source))

    def rewriter_call(request: str) -> dict:
        """One rewriter call: a fresh conversation of the chapter, the section and `request`."""
        messages = rewriter_messages(book, section_text, request)
        reply = calls.text(
            REWRITER,
            system,
            messages,
            section.id,
            PLAN_CHANGES_SCHEMA,
            system_cache_ttl=SYSTEM_CACHE_TTL,
        )
        return json.loads(reply.text)

    shop = Workshop(
        calls,
        scorer,
        aimed,
        section,
        context.names,
        facts,
        source,
        planned,
        units_before,
        rewriter_call,
        spent_before,
    )
    telling = retell(shop)
    result.attempts, result.chosen = telling.attempts, telling.standing
    result.plan = plan_record(
        planned.plan,
        telling.checks[telling.standing],
        telling.kept_words_standing(),
        telling.checks,
        units_before,
    )
    result.plan["passes"] = list(planned.passes)
    result.plan["pronouns_per_100_eojeol"] = [
        round(pronoun_rate(attempt.paragraphs), 2) for attempt in telling.attempts
    ]
    result.plan["choices"] = telling.choices
    final = result.final
    result.level = final.difficulty.level(budget)
    result.quiz_answers = final_answers(
        calls, section.id, quiz, [published(p) for p in final.paragraphs]
    )
    return result
