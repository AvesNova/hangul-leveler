"""A retelling as a list of passes over one section.

Each pass is a function `(workshop, telling)`: it reads the text as it stands, asks a model for
something, and leaves the telling with a new standing text or as it was. A recipe is the passes
in order, each named:

  draft      the whole section retold once
  ease       one job, the difficulty: the hard words outside the keep list and the less-known
             words of hard stretches, told another way (planned.ease_points). Not made when
             there is no such word; one whose text came out harder is recorded as an
             attempt and does not stand
  fix        one job, what is wrong: the facts a reader got wrong twice (the checker is asked
             the failed ones again; a fact right the second time counts as kept), the
             keep words that went missing and the spoken paragraphs that lost their
             quotation marks (planned.paragraphs_that_lost_quotes). The rewriter may answer
             that nothing needs changing. The hard words a fix brings in are needed for a
             fact: no later `ease` asks for them to go
  natural    every paragraph written again as Korean prose by a model (the editor's role)
             that sees the retelling only: not the source, not the reader's level. A new
             paragraph is taken when it costs the reader no more than `NATURAL_MARGIN`
             expected taps above the old one (the code referee, referee.py)

To try an idea, write its pass and add it to `PASSES`; a run's recipe is recorded in its
config (`--passes`).

Cost: the list of passes bounds the model calls of a section, and no pass starts once the
section has cost the arm's `cost_limit` (`retell`).

Concurrency: the fact check of an attempt starts when the attempt is made and is waited for
where its result is first read (`fix`, `natural`, the section's record); `ease` reads none, so
its rewriter call runs while the previous check is out.

Which text stands: `natural` puts back a paragraph that lost a fact, so its result always
stands and it and `ease` can be alternated: one pass lowers the difficulty, the next mends the
prose within the margin. An `ease` that lowered the rate and a `fix` always stand: a fact an
`ease` lost is the next `fix`'s job, so no gain in difficulty is thrown away for it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from leveler.learner.repeat_curve import PlacedUnit

from .attempt import AS_WRITTEN_ATTEMPT, Attempt, all_paragraphs, apply_changes, checked_attempt
from .difficulty import Budget, Difficulty, SectionScorer
from .marks import published
from .plan import KEEP_GROUPS
from .planned import (
    PlanArm,
    PlanCheck,
    check_plan,
    ease_points,
    ease_report,
    fix_report,
)
from .prompts import (
    EASE_TASK,
    FIX_TASK,
    NATURAL_REFEREE,
    NATURAL_SCHEMA,
    NATURAL_SYSTEM,
    PLAN_DRAFT_FORMAT,
    numbered,
)
from .questions import Graded, Question, check_facts
from .referee import KEEP_MISSING_COST, ScoredVersions, lost_since, scored_versions, versions_in
from .roles import EDITOR, Calls
from .sections import Section

# The recipe since 2026-12-20: a draft, up to ten `ease` passes, a `fix`, the naturalness pass,
# then up to two more `ease` and a `fix` for what that pass left, the naturalness pass again and
# a last `fix`. An `ease` is skipped when it has no word to list, so the passes cost nothing
# once the text is at its aim. Why ten: after five eases a Haiku rewriter's rate on one section
# was anywhere from 3.5 to 5.6 expected taps per 100 eojeol (15 runs); the eases after the fifth
# took the slow runs (4.5 to 5.6) to 3.4 to 4.0, where the quick ones already were. Fewer
# sections ended with a 50-eojeol stretch over its cap (1 of 9 against 4 of 6), for about $0.03
# more where the extra eases ran (private repo, notes/recipe-redesign-2026-12-20).
DEFAULT_PASSES = (
    "draft",
    *("ease",) * 10,
    "fix",
    *("natural", "ease", "ease", "fix"),
    *("natural", "fix"),
)
# The recipe of a book read as written (preparation/books.py): its source text stands, so the
# reader reads the book itself, prepared section by section like a retold one.
AS_WRITTEN_PASSES = ("as_written",)
# Expected taps a paragraph written again for naturalness may cost above the one it replaces
# (a guess: 40 paragraphs at the whole margin are 2 taps, 0.4 per 100 eojeol of a section).
NATURAL_MARGIN = 0.05


@dataclass
class Workshop:
    """What every pass of one section works with."""

    calls: Calls
    scorer: SectionScorer
    aimed: Budget  # what the rewriter aims at, a little below the section's budget
    section: Section
    names: tuple[str, ...]
    facts: list[Question]
    source: Difficulty
    arm: PlanArm
    # the content units within one section's length before the section:
    # every score of the section is taken after them (SectionScorer.text_units)
    units_before: tuple[PlacedUnit, ...]
    # one rewriter call: the request, after the cached book and section; returns the reply
    rewriter: Callable[[str], dict]
    spent_before: float  # what the run had spent when the section began, in US dollars

    def has(self, switch: str) -> bool:
        return switch in self.arm.brief

    def keep_lemmas(self) -> list[str]:
        return [word.lemma for word in self.arm.plan.words if word.group in KEEP_GROUPS]

    def attempt(self, paragraphs: list[str], kind: str, note: str) -> Attempt:
        """`paragraphs` scored on what the rewriter aims at, its facts answered by a model."""
        return checked_attempt(
            self.calls,
            self.scorer,
            self.aimed,
            self.section.id,
            self.facts,
            paragraphs,
            self.units_before,
            kind,
            note,
        )

    def check(self, paragraphs: list[str]) -> PlanCheck:
        return check_plan(
            self.scorer,
            self.arm.plan,
            self.source,
            self.section.paragraphs,
            paragraphs,
            self.units_before,
            self.aimed,
        )

    def scored(self, texts: list[list[str]]) -> ScoredVersions:
        return scored_versions(self.scorer, self.arm.plan, self.source, texts, self.units_before)


@dataclass
class Telling:
    """The section's retelling so far: every attempt with its plan check, and which one stands."""

    attempts: list[Attempt] = field(default_factory=list)
    checks: list[PlanCheck] = field(default_factory=list)
    standing: int = 0  # the attempt that is the retelling
    working: int = 0  # the attempt the next rewriter pass starts from
    # the rewriter's own list of unknown words it left in, by the attempt it came with
    kept_words: dict[int, list[dict]] = field(default_factory=dict)
    choices: list[dict] = field(default_factory=list)  # every choice of the code referee
    # the hard words a `fix` brought in to mend a fact (lemmas): no `ease` asks for them to
    # go again, or the two passes would undo each other's work
    needed: set[str] = field(default_factory=set)

    def add(self, shop: Workshop, attempt: Attempt) -> int:
        self.attempts.append(attempt)
        self.checks.append(shop.check(attempt.paragraphs))
        return len(self.attempts) - 1

    def kept_words_standing(self) -> list[dict]:
        """The rewriter's latest list of kept words at or before the standing attempt."""
        earlier = [index for index in self.kept_words if index <= self.standing]
        return self.kept_words[max(earlier)] if earlier else []


def _whole_text(shop: Workshop, telling: Telling, request: str, kind: str) -> int:
    """One rewriter reply holding the whole section, added as an attempt; its index."""
    reply = shop.rewriter(request)
    paragraphs = all_paragraphs(reply["changes"])
    index = telling.add(shop, shop.attempt(paragraphs, kind, reply["note"]))
    telling.kept_words[index] = reply.get("kept_words", [])
    return index


def as_written(shop: Workshop, telling: Telling) -> None:
    """The section's source text stands, with no rewriter call (its facts checked on it)."""
    attempt = shop.attempt(list(shop.section.paragraphs), AS_WRITTEN_ATTEMPT, "as written")
    telling.standing = telling.working = telling.add(shop, attempt)


def draft(shop: Workshop, telling: Telling) -> None:
    telling.standing = telling.working = _whole_text(shop, telling, PLAN_DRAFT_FORMAT, "draft")


def ease(shop: Workshop, telling: Telling) -> None:
    before, check = telling.attempts[telling.working], telling.checks[telling.working]
    points = ease_points(check, shop.aimed, telling.needed)
    if not points:
        return
    reply = shop.rewriter(
        f"<your_rewrite>\n{numbered(before.paragraphs)}\n</your_rewrite>\n\n"
        + f"<words_to_tell_without>\n{ease_report(points)}\n</words_to_tell_without>\n\n"
        + EASE_TASK
    )
    paragraphs = apply_changes(before.paragraphs, reply["changes"])
    index = telling.add(shop, shop.attempt(paragraphs, "ease", reply["note"]))
    if telling.attempts[index].difficulty.rate > before.difficulty.rate:
        # a text that came out harder does not stand: the next `ease` starts again from the
        # one before it (in 20 of 28 such second tries of 2026-12-20 it then came out easier)
        return
    telling.standing = telling.working = index


def fix(shop: Workshop, telling: Telling) -> None:
    before, check = telling.attempts[telling.working], telling.checks[telling.working]
    wrong = _wrong_twice(shop, telling, telling.working)
    if not wrong and not check.dropped and not check.paragraphs_without_quotes:
        return
    reply = shop.rewriter(
        f"<your_rewrite>\n{numbered(before.paragraphs)}\n</your_rewrite>\n\n"
        + f"<check_results>\n{fix_report(check, shop.source, wrong)}\n</check_results>\n\n"
        + FIX_TASK
    )
    paragraphs = apply_changes(before.paragraphs, reply["changes"])
    if paragraphs == before.paragraphs:
        telling.choices.append({"kind": "fix", "changed": False, "note": reply["note"]})
        return
    index = telling.add(shop, shop.attempt(paragraphs, "fix", reply["note"]))
    had = {word.lemma for word in before.difficulty.words}
    telling.needed |= {word.lemma for word in telling.checks[index].hard} - had
    telling.standing = telling.working = index
    # the mended text's own check is one asking too: a fact it fails is asked again, so that
    # the text is not left faulted on one answer
    _wrong_twice(shop, telling, index)


def _wrong_twice(shop: Workshop, telling: Telling, index: int) -> list[Graded]:
    """The facts a reader of attempt `index` got wrong in its check and again when the checker
    is asked those facts alone (a wrong detail is not asked again). A fact right the second
    time becomes right in the attempt (both answers are recorded in the telling's choices).

    Assumption that could be wrong: a wrong answer followed by a right one is the checker's
    slip, not the text's fault. If the checker misses a real fault with chance m on each
    asking, a real fault is now caught with chance (1 - m)^2 where it was 1 - m."""
    attempt = telling.attempts[index]
    failed = [number for number, graded in enumerate(attempt.facts) if graded.lost]
    if not failed:
        return []
    again = check_facts(
        shop.calls,
        shop.section.id,
        [attempt.facts[number].question for number in failed],
        [published(paragraph) for paragraph in attempt.paragraphs],
    )
    telling.choices.append(
        {
            "kind": "facts_asked_again",
            "attempt": index,
            "facts": [
                {
                    "question": second.question.question,
                    "correct": second.question.answer,
                    "first": attempt.facts[number].answered,
                    "second": second.answered,
                }
                for number, second in zip(failed, again, strict=True)
            ],
        }
    )
    for number, second in zip(failed, again, strict=True):
        if second.correct:
            attempt.facts[number] = second
    return [second for second in again if second.lost]


def natural(shop: Workshop, telling: Telling) -> None:
    before = telling.attempts[telling.standing]
    paragraphs = before.paragraphs
    keep = shop.keep_lemmas()
    parts = [f"<names>\n{', '.join(shop.names)}\n</names>"] if shop.names else []
    if keep:
        parts.append(f"<words_to_keep>\n{', '.join(keep)}\n</words_to_keep>")
    parts.append(f"<text>\n{numbered(paragraphs)}\n</text>")
    reply = shop.calls.json(
        EDITOR,
        _natural_system(shop),
        [{"role": "user", "content": "\n\n".join(parts)}],
        shop.section.id,
        NATURAL_SCHEMA,
    )
    proposed = versions_in(reply, len(paragraphs))
    if shop.has("no-referee"):
        # the model's paragraphs are the text: code neither chooses among them and the old
        # ones nor puts an old one back
        rewritten = [proposed.get(index, [old])[0] for index, old in enumerate(paragraphs)]
        if rewritten != paragraphs:
            index = telling.add(shop, shop.attempt(rewritten, "natural", reply["note"]))
            telling.standing = telling.working = index
        return
    scored = shop.scored([[old, *proposed.get(index, [])] for index, old in enumerate(paragraphs)])
    chosen = [
        _natural_choice(costs, missing)
        for costs, missing in zip(scored.costs, scored.missing, strict=True)
    ]
    telling.choices.append({"kind": "natural", "paragraphs": scored.record(chosen)})
    rewritten = [texts[index] for texts, index in zip(scored.texts, chosen, strict=True)]
    if rewritten == paragraphs:
        return
    index = telling.add(shop, shop.attempt(rewritten, "natural", reply["note"]))
    lost = lost_since(before, telling.attempts[index])
    restored = [
        old if number in lost else new
        for number, (old, new) in enumerate(zip(paragraphs, rewritten, strict=True))
    ]
    if restored != rewritten:
        note = "paragraphs that lost a fact put back"
        index = telling.add(shop, shop.attempt(restored, "natural", note))
    telling.standing = telling.working = index


def _natural_system(shop: Workshop) -> str:
    if shop.has("no-referee"):
        return NATURAL_SYSTEM.replace(NATURAL_REFEREE, "")
    return NATURAL_SYSTEM


def _natural_choice(costs: list[float], missing: list[int]) -> int:
    """The new version (index 1 on) with the fewest expected taps, when that is within the
    margin of the old paragraph's (index 0) and it lacks no keep word the old one has; else
    the old paragraph. Taps are compared without the charge for missing keep words: a new
    version that brings a keep word back must not spend that charge on unknown words."""
    taps = [cost - KEEP_MISSING_COST * lacks for cost, lacks in zip(costs, missing, strict=True)]
    allowed = [index for index in range(1, len(taps)) if missing[index] <= missing[0]]
    if not allowed:
        return 0
    best = min(allowed, key=taps.__getitem__)
    return best if taps[best] <= taps[0] + NATURAL_MARGIN else 0


PASSES: dict[str, Callable[[Workshop, Telling], None]] = {
    "natural": natural,
    "as_written": as_written,
    "draft": draft,
    "ease": ease,
    "fix": fix,
}


def check_pass(name: str) -> None:
    """Raise ValueError unless `name` is a pass of `PASSES`."""
    if name not in PASSES:
        raise ValueError(f"unknown pass {name!r}; passes: {', '.join(PASSES)}")


def retell(shop: Workshop) -> Telling:
    """Run the arm's passes in order over the section. Once the section has cost the arm's
    `cost_limit`, no further pass starts and the text that stands is the retelling: a
    section that does not settle is published as it is, not paid for without end.

    The fact check of an attempt runs while the next pass works (see `attempt.py`), so the cost
    limit is read before each pass without the checks still out: a section can end a few cents
    over the limit. Before this function returns, every check has finished and any error of one
    is raised (also when a pass fails: no check outlives the section)."""
    telling = Telling()
    try:
        for name in shop.arm.passes:
            check_pass(name)
            if not telling.attempts and name not in ("draft", "as_written"):
                raise ValueError(f"a recipe starts with a draft or as written, not {name!r}")
            spent = shop.calls.budget.spent - shop.spent_before
            if telling.attempts and spent >= shop.arm.cost_limit:
                telling.choices.append(
                    {
                        "kind": "stopped_at_cost_limit",
                        "before_pass": name,
                        "spent_usd": round(spent, 4),
                        "limit_usd": shop.arm.cost_limit,
                    }
                )
                break
            PASSES[name](shop, telling)
    finally:
        for attempt in telling.attempts:
            attempt.pending_facts.wait()
    for attempt in telling.attempts:
        attempt.pending_facts.result()  # raises the error of a check that failed
    return telling
