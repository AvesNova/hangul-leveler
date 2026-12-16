"""The rewrite loop for one section (docs/SPEC.md, Rewriter, The loop):

  1. fact checks from the source, kept if the checker answers them right from the source;
     a held-out quiz, its options evened out once where the answer stands out by length,
     kept if a model without the text (names masked) gets it wrong and one with it right
  2. the retelling (retelling.py): the rewriter follows the section's vocabulary plan
     (planned.py) through the arm's passes, each checked against the plan and the fact checks
  3. the quiz is answered from the final text by a model

The passes work against `budget.for_rewriter()`, a little below the budget, because the later
passes tend to make the text harder; the section's acceptance uses the full budget. Every score
of the section (the source's, the plan's check, each attempt's, acceptance) is taken after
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
from .prompts import numbered
from .providers import assistant_turn
from .questions import (
    QUIZ_KEPT,
    FilteredQuiz,
    Graded,
    OptionRepair,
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
    # paragraphs of a retelling in the voice wanted, shown as an example; empty: not shown
    voice_example: tuple[str, ...] = ()


def book_message(context: Context) -> str:
    """What every rewriter call of a chapter starts with: the book, its names and the
    chapter's source."""
    parts = [f"<book>{context.book_title}</book>"]
    if context.names:
        parts.append(f"<names>\n{', '.join(context.names)}\n</names>")
    if context.voice_example:
        example = "\n\n".join(context.voice_example)
        parts.append(
            "<voice_example>\nAn earlier part of this book as already retold for this reader, "
            "by a writer whose Korean reads as a novel written in Korean. Write in this voice: "
            f"its plainness, its sentence rhythm, how it names people.\n\n{example}\n"
            "</voice_example>"
        )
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


def thread_turn(request: str, cached: bool) -> dict:
    """A later request of the rewriter's conversation. `cached`: as the newest turn, it marks
    how far the conversation is cached for the next one; an earlier turn carries no mark (a
    request may have four, and the system, chapter and section hold three). Moving the mark
    changes nothing the conversation's earlier reasoning is bound to."""
    block = {"type": "text", "text": request}
    if cached:
        block["cache_control"] = SECTION_CACHE
    return {"role": "user", "content": [block]}


@dataclass
class SectionResult:
    section: Section
    facts_written: list[Graded]  # the checker's answers from the source
    quiz_written: FilteredQuiz  # the quiz after the option repair, as the filters saw it
    quiz_names: list[str]  # the names as the quiz writer spelled them
    quiz_option_repair: OptionRepair  # the quiz as first written, and what was repaired
    source: Difficulty
    attempts: list[Attempt] = field(default_factory=list)
    chosen: int = 0
    quiz_answers: list[Graded] = field(default_factory=list)
    accepted: bool = False  # the final text, on the full budget, with no lost fact
    plan: dict = field(default_factory=dict)  # the retelling's record (planned.plan_record)

    @property
    def final(self) -> Attempt:
        return self.attempts[self.chosen]


def rewrite_section(
    calls: Calls,
    scorer: SectionScorer,
    budget: Budget,
    section: Section,
    context: Context,
    planned: PlanArm,
    units_before: tuple[PlacedUnit, ...],
) -> SectionResult:
    """The section retold (retelling.py): the rewriter follows the section's vocabulary plan
    through the arm's passes. `units_before`: the content units within one section's length
    before the section (`SectionScorer.units_before`)."""
    facts_written = checkable_facts(calls, section, write_facts(calls, section))
    facts = [g.question for g in facts_written if g.correct]
    questions, quiz_names = write_quiz(calls, section)
    option_repair = repair_option_lengths(calls, section, questions)
    quiz_names = list(dict.fromkeys([*quiz_names, *option_repair.names]))
    quiz_written = filter_quiz(
        calls, section, option_repair.questions, [*context.names, *quiz_names]
    )
    quiz = quiz_written.kept[:QUIZ_KEPT]
    source = scorer.difficulty(section.paragraphs, units_before)
    result = SectionResult(section, facts_written, quiz_written, quiz_names, option_repair, source)

    aimed = budget.for_rewriter()
    book = book_message(context)
    system = plan_system(planned.reader, aimed, planned.brief)
    section_text = section_message(section, context, plan_block(planned.plan, source))

    # with `repair-thread`: the section's rewriter conversation so far, only ever added to
    thread: list[dict] = []
    threaded = "repair-thread" in planned.brief

    def rewriter_call(request: str, schema: dict | None, with_source: bool = True):
        """One rewriter call. `schema` None: the reply is prose and its text is returned.
        `with_source` False: the request alone, without the chapter and the section. In a
        thread, every call after the first is the next turn of one conversation, which
        began with the chapter and the section."""
        if thread:
            messages = [*thread, thread_turn(request, cached=True)]
        elif with_source or threaded:
            messages = rewriter_messages(book, section_text, request)
        else:
            messages = [{"role": "user", "content": request}]
        reply = calls.text(
            REWRITER, system, messages, section.id, schema, system_cache_ttl=SYSTEM_CACHE_TTL
        )
        if threaded:
            earlier = thread or messages
            asked = [] if not thread else [thread_turn(request, cached=False)]
            thread[:] = [*earlier, *asked, assistant_turn(reply)]
        return json.loads(reply.text) if schema else reply.text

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
    result.accepted = not final.failed_facts and not final.difficulty.problems(budget)
    result.quiz_answers = final_answers(
        calls, section.id, quiz, [published(p) for p in final.paragraphs]
    )
    return result
