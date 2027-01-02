"""The rewrite loop for one section (docs/SPEC.md, Rewriter, The loop):

  1. fact checks from the source, kept if the checker answers them right from the source and
     an audit (questions.audit_facts) finds them sound (`prepare_section`). They need only the
     source section, so they may be made ahead and stored (prepared.py), and `rewrite_section`
     then starts at the draft
  2. the retelling (retelling.py): the rewriter follows the section's vocabulary plan
     (planned.py) through the arm's passes, each checked against the plan and the fact checks

The passes work against `budget.for_rewriter()`, a little below the budget, because the later
passes tend to make the text harder; the section's level uses the full budget. Every score
of the section (the source's, the plan's check, each attempt's, its level) is taken after
the text before it (`units_before`, `SectionScorer.units_before`),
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
    Graded,
    audit_facts,
    checkable_facts,
    write_facts,
)
from .retelling import Workshop, retell
from .roles import REWRITER, Calls
from .sections import Section
from .style import pronoun_rate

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
    source: Difficulty
    attempts: list[Attempt] = field(default_factory=list)
    chosen: int = 0
    level: str = ""  # where the final text's difficulty lies on the full budget (difficulty.py)
    plan: dict = field(default_factory=dict)  # the retelling's record (planned.plan_record)
    # what a stored preparation cost when it was made: it counts for this section as if the
    # section had prepared itself, but was not spent by this run's calls
    prepared_cost: float = 0.0

    @property
    def final(self) -> Attempt:
        return self.attempts[self.chosen]


def prepare_section(calls: Calls, section: Section) -> Preparation:
    """The fact checks of a section: written, answered by the checker from the source, and those
    it got right audited. Its cost is what `calls.budget` spent meanwhile, so `calls` must make no
    other calls at the same time."""
    spent_before = calls.budget.spent
    facts_written = checkable_facts(calls, section, write_facts(calls, section))
    checked = [g.question for g in facts_written if g.correct]
    audits = iter(audit_facts(calls, section, checked))
    fact_audits = [next(audits) if g.correct else None for g in facts_written]
    return Preparation(facts_written, fact_audits, calls.budget.spent - spent_before)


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
        preparation = prepare_section(calls, section)
    else:
        prepared_cost = preparation.cost_usd
        spent_before -= prepared_cost  # as if this run's calls had spent it
    source = scorer.difficulty(section.paragraphs, units_before)
    result = SectionResult(
        section,
        preparation.facts_written,
        preparation.fact_audits,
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
        preparation.facts,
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
    result.level = result.final.difficulty.level(budget)
    return result
