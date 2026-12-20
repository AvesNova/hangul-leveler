"""A retelling as a list of passes over one section.

Each pass is a function `(workshop, telling)`: it reads the text as it stands, asks a model for
something, and leaves the telling with a new standing text or as it was. A recipe is the passes
in order, each named:

  draft      the whole section retold once
  repair     the paragraphs the check faults, rewritten: too hard, a lost fact and a missing
             keep word in one request
  ease       one job, the difficulty: the hard words outside the keep list and the less-known
             words of crowded places, told another way (planned.ease_points). Not made when
             the last pass was an `ease` that gained less than `EASE_STALL`; one whose text
             came out harder is recorded as an attempt and does not stand
  best-draft `DRAFTS` drafts, each a conversation of its own; the one with the fewest lost
             facts, then the lowest rate, is the text the next pass starts from
  redraft    the whole section told again from the source by a rewriter that sees its last
             text and the words of it that are too hard (not made when nothing is)
  polish     `natural` without the referee for the paragraphs changed since the text was
             last written for naturalness, the rest given as context
  fix        one job, what is wrong: the facts a reader got wrong twice (the checker is asked
             the failed ones again; a fact right the second time counts as kept) and the
             keep words that went missing. The rewriter may answer that nothing needs
             changing. The hard words a fix brings in are needed for a fact: no later `ease`
             asks for them to go
  natural    every paragraph written again as Korean prose by a model (the editor's role)
             that sees the retelling only: not the source, not the reader's level. A new
             paragraph is taken when it costs the reader no more than `NATURAL_MARGIN`
             expected taps above the old one (the code referee, referee.py)

To try an idea, write its pass and add it to `PASSES`; a run's recipe is recorded in its
config (`--passes`).

Which text stands: a `repair` stands when it lost no fact the first attempt had (the latest
such one; a repair that lost one is still what the next repair starts from). `natural` puts
back a paragraph that lost a fact, so its result always stands and it and `repair` can be
alternated: one pass lowers the difficulty, the next mends the prose within the margin.
An `ease` that lowered the rate and a `fix` always stand: a fact an `ease` lost is the next
`fix`'s job, so no gain in difficulty is thrown away for it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from leveler.learner.repeat_curve import PlacedUnit

from .attempt import Attempt, all_paragraphs, apply_changes, checked_attempt
from .difficulty import Budget, Difficulty, SectionScorer
from .marks import published
from .plan import INTRODUCED, KEPT
from .planned import (
    PlanArm,
    PlanCheck,
    check_plan,
    ease_points,
    ease_report,
    fix_report,
    plan_check_report,
)
from .prompts import (
    AVOID_WORDS,
    EASE_TASK,
    FIX_TASK,
    NATURAL_REFEREE,
    NATURAL_SCHEMA,
    NATURAL_SYSTEM,
    PLAN_DRAFT_FORMAT,
    PLAN_REPAIR_TASK,
    POLISH_TASK,
    REDRAFT_TASK,
    numbered,
)
from .questions import Graded, Question, check_facts
from .referee import KEEP_MISSING_COST, ScoredVersions, lost_since, scored_versions, versions_in
from .roles import EDITOR, Calls
from .sections import Section

# The recipe since 2026-12-20: a draft, up to five `ease` passes, a `fix`, the naturalness
# pass, then up to two more `ease` and a `fix` for what that pass left, the naturalness pass
# again and a last `fix`. An `ease` is skipped when it has no word to list or the one before
# it gained almost nothing (EASE_STALL), so the passes above three cost nothing where three
# are enough. On two unread sections, three runs each, with a Haiku rewriter (private repo,
# notes/recipe-redesign-2026-12-20): 3.48 and 3.51 expected taps per 100 eojeol, against 3.49
# and 4.53 with three and one `ease` (the harder section's eases were still gaining about one
# tap per 100 when they ran out), and 4.57 and 5.89 for the recipe before both (draft, repair,
# repair, natural, repair, natural); same cost. `repair` stays while the experiments that
# started from it are being compared.
DEFAULT_PASSES = (
    "draft",
    *("ease", "ease", "ease", "ease", "ease", "fix"),
    *("natural", "ease", "ease", "fix"),
    *("natural", "fix"),
)
# Expected taps a paragraph written again for naturalness may cost above the one it replaces
# (a guess: 40 paragraphs at the whole margin are 2 taps, 0.4 per 100 eojeol of a section).
NATURAL_MARGIN = 0.05
# An `ease` that lowered the rate by less than this (expected taps per 100 eojeol) is not
# followed by another. A guess: a Haiku rewriter's repairs stopped gaining after the third
# (series of 2026-12-15), and 0.15 is about one expected tap in a section of 800 eojeol.
EASE_STALL = 0.15
DRAFTS = 3  # of a `best-draft` pass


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

    def has(self, switch: str) -> bool:
        return switch in self.arm.brief

    def keep_lemmas(self) -> list[str]:
        return [word.lemma for word in self.arm.plan.words if word.group in (KEPT, INTRODUCED)]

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
            self.scorer, self.arm.plan, self.source, paragraphs, self.units_before, self.aimed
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
    # by how much the last attempt lowered the rate, when it was an `ease`; else None
    last_ease_gain: float | None = None
    # the hard words a `fix` brought in to mend a fact (lemmas): no `ease` asks for them to
    # go again, or the two passes would undo each other's work
    needed: set[str] = field(default_factory=set)

    def add(self, shop: Workshop, attempt: Attempt) -> int:
        self.attempts.append(attempt)
        self.checks.append(shop.check(attempt.paragraphs))
        self.last_ease_gain = None
        return len(self.attempts) - 1

    def needs_repair(self) -> bool:
        return self.checks[self.working].needs_repair(self.attempts[self.working].failed_facts)

    def kept_words_standing(self) -> list[dict]:
        """The rewriter's latest list of kept words at or before the standing attempt."""
        earlier = [index for index in self.kept_words if index <= self.standing]
        return self.kept_words[max(earlier)] if earlier else []


def _words_not_to_use(shop: Workshop, telling: Telling) -> str:
    """The block of a rewriter request naming the words not to use (empty: no block): the
    arm's, from earlier sections, and with the brief's avoid-list the unknown words that the
    section's versions so far brought in. Keep words are never among them."""
    words = list(shop.arm.avoid)
    if shop.has("avoid-list"):
        words += [lemma for check in telling.checks for lemma in check.new_hard]
    keep = set(shop.keep_lemmas())
    words = [word for word in dict.fromkeys(words) if word not in keep]
    if not words:
        return ""
    return f"<words_not_to_use>\n{AVOID_WORDS}{', '.join(words)}\n</words_not_to_use>\n\n"


def _whole_text(shop: Workshop, telling: Telling, request: str, kind: str) -> int:
    """One rewriter reply holding the whole section, added as an attempt; its index."""
    reply = shop.rewriter(request)
    paragraphs = all_paragraphs(reply["changes"])
    index = telling.add(shop, shop.attempt(paragraphs, kind, reply["note"]))
    telling.kept_words[index] = reply.get("kept_words", [])
    return index


def draft(shop: Workshop, telling: Telling) -> None:
    request = _words_not_to_use(shop, telling) + PLAN_DRAFT_FORMAT
    telling.standing = telling.working = _whole_text(shop, telling, request, "draft")


def best_draft(shop: Workshop, telling: Telling) -> None:
    request = _words_not_to_use(shop, telling) + PLAN_DRAFT_FORMAT
    drafts = [_whole_text(shop, telling, request, "draft") for _ in range(DRAFTS)]
    best = min(
        drafts,
        key=lambda index: (
            telling.attempts[index].failed_facts,
            telling.attempts[index].difficulty.rate,
        ),
    )
    telling.choices.append({"kind": "best-draft", "drafts": drafts, "chosen": best})
    telling.standing = telling.working = best


def redraft(shop: Workshop, telling: Telling) -> None:
    before, check = telling.attempts[telling.working], telling.checks[telling.working]
    points = ease_points(check, shop.aimed, telling.needed, not shop.has("stretches-only"))
    if not points:
        return
    request = (
        f"<your_rewrite>\n{numbered(before.paragraphs)}\n</your_rewrite>\n\n"
        + f"<words_to_tell_without>\n{ease_report(points)}\n</words_to_tell_without>\n\n"
        + _words_not_to_use(shop, telling)
        + REDRAFT_TASK
    )
    telling.standing = telling.working = _whole_text(shop, telling, request, "redraft")


def repair(shop: Workshop, telling: Telling) -> None:
    if not telling.needs_repair():
        return
    before, check = telling.attempts[telling.working], telling.checks[telling.working]
    report = plan_check_report(check, shop.source, shop.aimed, before.facts)
    reply = shop.rewriter(
        f"<your_rewrite>\n{numbered(before.paragraphs)}\n</your_rewrite>\n\n"
        + f"<check_results>\n{report}\n</check_results>\n\n"
        + PLAN_REPAIR_TASK
    )
    paragraphs = apply_changes(before.paragraphs, reply["changes"])
    index = telling.add(shop, shop.attempt(paragraphs, "repair", reply["note"]))
    telling.kept_words[index] = reply.get("kept_words", [])
    telling.working = index
    # the repairs answer the plan's check, which the budget's ranking does not see: the
    # latest one stands that lost no fact the first attempt had
    if telling.attempts[index].failed_facts <= telling.attempts[0].failed_facts:
        telling.standing = index


def ease(shop: Workshop, telling: Telling) -> None:
    before, check = telling.attempts[telling.working], telling.checks[telling.working]
    points = ease_points(check, shop.aimed, telling.needed, not shop.has("stretches-only"))
    stalled = telling.last_ease_gain is not None and telling.last_ease_gain < EASE_STALL
    if not points or stalled:
        return
    reply = shop.rewriter(
        f"<your_rewrite>\n{numbered(before.paragraphs)}\n</your_rewrite>\n\n"
        + f"<words_to_tell_without>\n{ease_report(points)}\n</words_to_tell_without>\n\n"
        + _words_not_to_use(shop, telling)
        + EASE_TASK
    )
    paragraphs = apply_changes(before.paragraphs, reply["changes"])
    index = telling.add(shop, shop.attempt(paragraphs, "ease", reply["note"]))
    gain = before.difficulty.rate - telling.attempts[index].difficulty.rate
    if gain < 0:
        # a text that came out harder does not stand: the next pass starts from the one
        # before it, and another `ease` may be tried (one run in 36 of 2026-12-20 did this)
        return
    telling.last_ease_gain = gain
    telling.standing = telling.working = index


def fix(shop: Workshop, telling: Telling) -> None:
    before, check = telling.attempts[telling.working], telling.checks[telling.working]
    wrong = _wrong_twice(shop, telling, telling.working)
    if not wrong and not check.dropped:
        return
    reply = shop.rewriter(
        f"<your_rewrite>\n{numbered(before.paragraphs)}\n</your_rewrite>\n\n"
        + f"<check_results>\n{fix_report(check, shop.source, wrong)}\n</check_results>\n\n"
        + _words_not_to_use(shop, telling)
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
    is asked those facts alone. A fact right the second time becomes right in the attempt
    (both answers are recorded in the telling's choices).

    Assumption that could be wrong: a wrong answer followed by a right one is the checker's
    slip, not the text's fault. If the checker misses a real fault with chance m on each
    asking, a real fault is now caught with chance (1 - m)^2 where it was 1 - m."""
    attempt = telling.attempts[index]
    failed = [number for number, graded in enumerate(attempt.facts) if not graded.correct]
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
    return [second for second in again if not second.correct]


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


def polish(shop: Workshop, telling: Telling) -> None:
    before = telling.attempts[telling.working]
    paragraphs = before.paragraphs
    finished = [a.paragraphs for a in telling.attempts if a.kind in ("natural", "polish")]
    if not finished:
        return
    if len(finished[-1]) == len(paragraphs):
        changed = [
            index
            for index, (old, new) in enumerate(zip(finished[-1], paragraphs, strict=True))
            if old != new
        ]
    else:  # a paragraph was split or dropped since: no paragraph can be told apart
        changed = list(range(len(paragraphs)))
    if not changed:
        return
    keep = shop.keep_lemmas()
    parts = [f"<names>\n{', '.join(shop.names)}\n</names>"] if shop.names else []
    if keep:
        parts.append(f"<words_to_keep>\n{', '.join(keep)}\n</words_to_keep>")
    parts.append(f"<text>\n{numbered(paragraphs)}\n</text>")
    parts.append(POLISH_TASK.format(numbers=", ".join(f"[{index + 1}]" for index in changed)))
    reply = shop.calls.json(
        EDITOR,
        NATURAL_SYSTEM.replace(NATURAL_REFEREE, ""),
        [{"role": "user", "content": "\n\n".join(parts)}],
        shop.section.id,
        NATURAL_SCHEMA,
    )
    proposed = versions_in(reply, len(paragraphs))
    rewritten = [
        proposed[index][0] if index in changed and index in proposed else old
        for index, old in enumerate(paragraphs)
    ]
    if rewritten != paragraphs:
        index = telling.add(shop, shop.attempt(rewritten, "polish", reply["note"]))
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
    "draft": draft,
    "repair": repair,
    "ease": ease,
    "fix": fix,
    "best-draft": best_draft,
    "redraft": redraft,
    "polish": polish,
}


def check_pass(name: str) -> None:
    """Raise ValueError unless `name` is a pass of `PASSES`."""
    if name not in PASSES:
        raise ValueError(f"unknown pass {name!r}; passes: {', '.join(PASSES)}")


def retell(shop: Workshop) -> Telling:
    """Run the arm's passes in order over the section."""
    telling = Telling()
    for name in shop.arm.passes:
        check_pass(name)
        if not telling.attempts and name not in ("draft", "best-draft"):
            raise ValueError(f"a recipe starts with a draft, not {name!r}")
        PASSES[name](shop, telling)
    return telling
