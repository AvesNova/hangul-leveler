"""A retelling as a list of passes over one section.

Each pass is a function `(workshop, telling, versions)`: it reads the text as it stands, asks
a model for something, and leaves the telling with a new standing text or as it was. A recipe
is the passes in order, each named `pass` or `pass:N` (N versions of a paragraph for the
reader's model to choose from; proposals.py):

  draft      the whole section retold once               draft:N   N versions a paragraph
  repair     the paragraphs the check faults, rewritten  repair:N  N new versions of each
  sheet:N    every paragraph told again, given how the reader's model rates every word of
             the versions written so far
  edit       the editor's pass for naturalness, kept whole, in part or not at all
  natural    every paragraph written again as Korean prose by a model (the editor's role)
             that sees the retelling only: not the source, not the reader's level. A new
             paragraph is taken when it costs the reader no more than `NATURAL_MARGIN`
             expected taps above the old one (natural:N: the cheapest of N that does)

To try an idea, write its pass and add it to `PASSES`; a run's recipe is recorded in its
config (`--passes`).

Which text stands: a `repair` stands when it lost no fact the first attempt had (the latest
such one; a repair that lost one is still what the next repair starts from). The passes with
versions never put a worse paragraph in a better one's place, and put back a paragraph whose
new version lost a fact, so their result always stands. `natural` puts back a paragraph that
lost a fact too, so it and `repair` can be alternated: one pass lowers the difficulty, the
next mends the prose within the margin.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from .attempt import Attempt, all_paragraphs, apply_changes, checked_attempt, paragraphs_of
from .cycle import rated_lines, sentences
from .difficulty import Budget, Difficulty, SectionScorer
from .editing import EditResult, RetellingEditor, edit_pass
from .plan import INTRODUCED, KEPT
from .planned import PlanArm, PlanCheck, check_plan, plan_check_report
from .prompts import (
    NATURAL_READER,
    NATURAL_REFEREE,
    NATURAL_SOURCE,
    NATURAL_SYSTEM,
    PLAN_CHANGES_SCHEMA,
    PLAN_DRAFT_PROSE_FORMAT,
    PROPOSALS_DRAFT_FORMAT,
    PROPOSALS_SCHEMA,
    RATED_RETELLING_NOTE,
    RATED_SOURCE_NOTE,
    THREAD_EDITOR_NOTE,
    numbered,
    writer_texts,
)
from .proposals import (
    KEEP_MISSING_COST,
    ScoredVersions,
    lost_since,
    paragraphs_to_redo,
    repair_request,
    scored_versions,
    sheet_request,
    versions_in,
)
from .questions import Question
from .roles import EDITOR, Calls
from .sections import Section
from .style import style_lines

# One repair about halves what a retelling is over the budget by, which left most sections
# outside the band (comparison of 2026-12-13); two are made before the naturalness pass.
# The recipe chosen on 2026-12-15 (seven runs of it, and every change tried against it, in the
# private repo's notes/series-2026-12-15/report.md): a draft, up to two repairs, the
# naturalness pass, a repair of what that pass left out of range, the naturalness pass again.
DEFAULT_PASSES = ("draft", "repair", "repair", "natural", "repair", "natural")
# Expected taps a paragraph written again for naturalness may cost above the one it replaces
# (a guess: 40 paragraphs at the whole margin are 2 taps, 0.4 per 100 eojeol of a section).
NATURAL_MARGIN = 0.05


@dataclass
class Workshop:
    """What every pass of one section works with."""

    calls: Calls
    scorer: SectionScorer
    budget: Budget  # the section's; the editor's pass is judged on it
    aimed: Budget  # what the rewriter aims at, a little below (Budget.for_rewriter)
    section: Section
    names: tuple[str, ...]
    facts: list[Question]
    source: Difficulty
    arm: PlanArm
    # one rewriter call: the request (after the cached book and section, unless `with_source`
    # is False) and the reply schema (None: prose, returned as text)
    rewriter: Callable[..., dict | str]

    def has(self, switch: str) -> bool:
        return switch in self.arm.brief

    def keep_lemmas(self) -> list[str]:
        return [word.lemma for word in self.arm.plan.words if word.group in (KEPT, INTRODUCED)]

    def rated(self, paragraphs: list[str] | tuple[str, ...], note: str) -> str:
        """`paragraphs` one sentence to a line with each line's rating, for a request; empty
        when the arm does not show ratings."""
        if not self.has("line-ratings"):
            return ""
        lines = [sentences(paragraph) for paragraph in paragraphs]
        view = rated_lines(self.scorer, lines, frozenset(self.keep_lemmas()), numbers=False)
        return f"{note}\n\n<rated_lines>\n{view}\n</rated_lines>\n\n"

    def attempt(self, paragraphs: list[str], kind: str, note: str) -> Attempt:
        """`paragraphs` scored on what the rewriter aims at, its facts answered by a model."""
        return checked_attempt(
            self.calls, self.scorer, self.aimed, self.section.id, self.facts, paragraphs, kind, note
        )

    def check(self, paragraphs: list[str]) -> PlanCheck:
        return check_plan(self.scorer, self.arm.plan, self.source, paragraphs, self.aimed)

    def scored(self, texts: list[list[str]]) -> ScoredVersions:
        return scored_versions(self.scorer, self.arm.plan, self.source, texts)


@dataclass
class Telling:
    """The section's retelling so far: every attempt with its plan check, and which one stands."""

    attempts: list[Attempt] = field(default_factory=list)
    checks: list[PlanCheck] = field(default_factory=list)
    standing: int = 0  # the attempt that is the retelling
    working: int = 0  # the attempt the next rewriter pass starts from
    # the rewriter's own list of unknown words it left in, by the attempt it came with
    kept_words: dict[int, list[dict]] = field(default_factory=dict)
    scored: ScoredVersions | None = None  # the versions of the last choice
    choices: list[dict] = field(default_factory=list)  # every choice among versions
    edit: EditResult | None = None

    def add(self, shop: Workshop, attempt: Attempt) -> int:
        self.attempts.append(attempt)
        self.checks.append(shop.check(attempt.paragraphs))
        return len(self.attempts) - 1

    def needs_repair(self, shop: Workshop) -> bool:
        attempt = self.attempts[self.working]
        return self.checks[self.working].needs_repair(attempt.failed_facts) or bool(
            style_lines(shop.arm.checks, attempt.paragraphs)
        )

    def kept_words_standing(self) -> list[dict]:
        """The rewriter's latest list of kept words at or before the standing attempt."""
        earlier = [index for index in self.kept_words if index <= self.standing]
        return self.kept_words[max(earlier)] if earlier else []


def draft(shop: Workshop, telling: Telling, versions: int) -> None:
    ratings = shop.rated(shop.section.paragraphs, RATED_SOURCE_NOTE)
    if versions == 1 and shop.has("prose"):
        text = shop.rewriter(ratings + PLAN_DRAFT_PROSE_FORMAT, None)
        index = telling.add(shop, shop.attempt(paragraphs_of(text), "draft", ""))
    elif versions == 1:
        reply = shop.rewriter(ratings + writer_texts(shop.arm.brief).draft, PLAN_CHANGES_SCHEMA)
        paragraphs = all_paragraphs(reply["changes"])
        index = telling.add(shop, shop.attempt(paragraphs, "draft", reply["note"]))
        telling.kept_words[index] = reply.get("kept_words", [])
    else:
        count = len(shop.source.paragraphs)
        reply = shop.rewriter(PROPOSALS_DRAFT_FORMAT.format(versions=versions), PROPOSALS_SCHEMA)
        proposed = versions_in(reply, count)
        missing = [number + 1 for number in range(count) if number not in proposed]
        if missing:
            raise ValueError(f"the draft has no version of paragraphs {missing}")
        paragraphs = _choose(shop, telling, "draft", [proposed[n] for n in range(count)])
        index = telling.add(shop, shop.attempt(paragraphs, "draft", reply["note"]))
    telling.standing = telling.working = index


def repair(shop: Workshop, telling: Telling, versions: int) -> None:
    if not telling.needs_repair(shop):
        return
    if versions > 1:
        _new_versions(shop, telling, versions, whole_section=False)
        return
    before, check = telling.attempts[telling.working], telling.checks[telling.working]
    report = "\n".join(
        [
            plan_check_report(check, shop.source, shop.aimed, before.facts),
            *style_lines(shop.arm.checks, before.paragraphs),
        ]
    )
    edited = shop.has("repair-thread") and before.kind == "natural"
    reply = shop.rewriter(
        (THREAD_EDITOR_NOTE if edited else "")
        + f"<your_rewrite>\n{numbered(before.paragraphs)}\n</your_rewrite>\n\n"
        + shop.rated(before.paragraphs, RATED_RETELLING_NOTE)
        + f"<check_results>\n{report}\n</check_results>\n\n"
        + writer_texts(shop.arm.brief).repair,
        PLAN_CHANGES_SCHEMA,
        with_source=not shop.has("repair-without-source"),
    )
    paragraphs = apply_changes(before.paragraphs, reply["changes"])
    index = telling.add(shop, shop.attempt(paragraphs, "repair", reply["note"]))
    telling.kept_words[index] = reply.get("kept_words", [])
    telling.working = index
    # the repairs answer the plan's check, which the budget's ranking does not see: the
    # latest one stands that lost no fact the first attempt had
    if telling.attempts[index].failed_facts <= telling.attempts[0].failed_facts:
        telling.standing = index


def sheet(shop: Workshop, telling: Telling, versions: int) -> None:
    if telling.needs_repair(shop):
        _new_versions(shop, telling, versions, whole_section=True)


def edit(shop: Workshop, telling: Telling, versions: int) -> None:
    keep = tuple(w.lemma for w in shop.arm.plan.words if w.group in (KEPT, INTRODUCED))
    editor = RetellingEditor(shop.arm.reader, shop.names, keep)
    result = edit_pass(
        shop.calls,
        shop.scorer,
        shop.budget,
        shop.section,
        telling.attempts[telling.standing],
        shop.facts,
        editor,
    )
    telling.edit = result
    for attempt in result.attempts:
        index = telling.add(shop, attempt)
        if attempt is result.chosen:
            telling.standing = telling.working = index


def natural(shop: Workshop, telling: Telling, versions: int) -> None:
    before = telling.attempts[telling.standing]
    paragraphs = before.paragraphs
    keep = shop.keep_lemmas()
    parts = [f"<names>\n{', '.join(shop.names)}\n</names>"] if shop.names else []
    if keep:
        parts.append(f"<words_to_keep>\n{', '.join(keep)}\n</words_to_keep>")
    if shop.has("natural-sees-source"):
        source = numbered(shop.section.paragraphs, shop.section.breaks)
        parts.append(f"<source_section>\n{source}\n</source_section>")
    parts.append(f"<text>\n{numbered(paragraphs)}\n</text>")
    wanted = "one version" if versions == 1 else f"{versions} versions, built differently"
    reply = shop.calls.json(
        EDITOR,
        _natural_system(shop, wanted),
        [{"role": "user", "content": "\n\n".join(parts)}],
        shop.section.id,
        PROPOSALS_SCHEMA,
    )
    proposed = versions_in(reply, len(paragraphs))
    if shop.has("no-referee"):
        # the model's paragraphs are the text: code neither chooses among them and the old
        # ones nor puts an old one back
        rewritten = [proposed.get(index, [old])[0] for index, old in enumerate(paragraphs)]
        if rewritten != paragraphs:
            index = telling.add(shop, shop.attempt(rewritten, "natural", reply["note"]))
            telling.standing = telling.working = index
            telling.scored = None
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
    telling.scored = None  # the versions of an earlier choice are not this text's


def _natural_system(shop: Workshop, wanted: str) -> str:
    system = NATURAL_SYSTEM.format(versions=wanted)
    if shop.has("no-referee"):
        system = system.replace(NATURAL_REFEREE, "")
    if shop.has("natural-sees-reader"):
        system += NATURAL_READER.format(reader=shop.arm.reader)
    if shop.has("natural-sees-source"):
        system += NATURAL_SOURCE
    return system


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


PASSES: dict[str, Callable[[Workshop, Telling, int], None]] = {
    "natural": natural,
    "draft": draft,
    "repair": repair,
    "sheet": sheet,
    "edit": edit,
}


def parsed_pass(spec: str) -> tuple[str, int]:
    """`name` or `name:N` -> the pass's name and its number of versions (1 when not given)."""
    name, _, versions = spec.partition(":")
    if name not in PASSES or (versions and not versions.isdigit()) or versions == "0":
        raise ValueError(f"unknown pass {spec!r}; passes: {', '.join(PASSES)}, each as name:N")
    return name, int(versions or 1)


def retell(shop: Workshop) -> Telling:
    """Run the arm's passes in order over the section."""
    telling = Telling()
    for spec in shop.arm.passes:
        name, versions = parsed_pass(spec)
        if not telling.attempts and name != "draft":
            raise ValueError(f"a recipe starts with a draft, not {spec!r}")
        PASSES[name](shop, telling, versions)
    return telling


def _choose(shop: Workshop, telling: Telling, kind: str, texts: list[list[str]]) -> list[str]:
    """Score the candidate versions of every paragraph, record the choice, return the text."""
    telling.scored = shop.scored(texts)
    chosen = telling.scored.cheapest()
    telling.choices.append({"kind": kind, "paragraphs": telling.scored.record(chosen)})
    return [versions[index] for versions, index in zip(texts, chosen, strict=True)]


def _new_versions(shop: Workshop, telling: Telling, versions: int, whole_section: bool) -> None:
    """New versions of the paragraphs the check faults (`whole_section`: of every paragraph,
    given the word sheet), chosen among together with the standing ones."""
    before, check = telling.attempts[telling.working], telling.checks[telling.working]
    paragraphs = before.paragraphs
    count = len(paragraphs)
    scored = telling.scored or shop.scored([[paragraph] for paragraph in paragraphs])
    redo, must_change = paragraphs_to_redo(check, before, count)
    if whole_section:
        redo = list(range(count))
        request = sheet_request(
            paragraphs, scored, check, before, shop.source, shop.aimed, versions
        )
    elif redo:
        request = repair_request(
            paragraphs, scored, check, before, shop.source, shop.aimed, redo, versions
        )
    else:
        return
    reply = shop.rewriter(request, PROPOSALS_SCHEMA)
    proposed = versions_in(reply, count)
    candidates = [
        ([] if index in must_change and index in proposed else [standing])
        + (proposed.get(index, []) if index in redo else [])
        for index, standing in enumerate(paragraphs)
    ]
    kind = "sheet" if whole_section else "repair"
    repaired = _choose(shop, telling, kind, candidates)
    if repaired == paragraphs:
        return
    index = telling.add(shop, shop.attempt(repaired, "repair", reply["note"]))
    lost = lost_since(before, telling.attempts[index])
    restored = [
        old if number in lost else new
        for number, (old, new) in enumerate(zip(paragraphs, repaired, strict=True))
    ]
    if restored != repaired:
        note = "paragraphs that lost a fact put back"
        index = telling.add(shop, shop.attempt(restored, "repair", note))
        # the next request lists the words of the text that stands
        telling.scored = shop.scored([[paragraph] for paragraph in restored])
    telling.standing = telling.working = index
