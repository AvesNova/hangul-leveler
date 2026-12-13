"""The plan arm of the rewrite loop: the rewriter gets the section's vocabulary plan (plan.py)
in place of a list of hard words with tap chances, and is checked against it.

  the request  the keep list, the replace list by source paragraph, and about how many replace
               words may stay; no number per word
  the check    one pass of code over the draft: keep words that went missing, substitutes the
               reader probably does not know (a word new to the section with a first-meeting
               tap chance of `RISKY_TAP` or more), and the section's rate against the budget
  the repair   at most one, listing only those points and any lost fact
  the record   per planned word what happened to it and why, for the learner model later: a
               word kept because the rewriter found no substitute is on the page for another
               reason than one the plan introduced

The check scores the text as the plan did: the kept words' appearances in earlier planned
sections count as met (`SectionPlan.met_before`). The attempts' own difficulty stays the
reader's forecast for the section alone, so both arms of a comparison are judged alike.
"""

from __future__ import annotations

from dataclasses import dataclass

from .attempt import failed_fact_lines
from .difficulty import Budget, Difficulty, SectionScorer, WordTap
from .plan import FREE, INTRODUCED, KEPT, REPLACE, PlannedWord, SectionPlan
from .prompts import PLAN_REWRITER_SYSTEM
from .questions import Graded

RISKY_TAP = 0.3  # a substitute with at least this first-meeting tap chance is sent back
WORDS_LISTED = 40  # per kind of point in a repair request


@dataclass(frozen=True)
class PlanArm:
    plan: SectionPlan
    reader: str  # the reader's description with their level (level.py)


def plan_system(reader: str, budget: Budget) -> str:
    return PLAN_REWRITER_SYSTEM.format(
        reader=reader, low=budget.target.low, high=budget.target.high
    )


def plan_block(plan: SectionPlan, source: Difficulty) -> str:
    """The plan as the rewriter sees it. Words are given in dictionary form with the form
    written in the source; replace words under each source paragraph they are in."""
    groups = {word.lemma: word.group for word in plan.words}
    keep = [word for word in plan.words if word.group in (KEPT, INTRODUCED)]
    by_paragraph: dict[int, dict[str, str]] = {}
    for word in source.words:
        if groups.get(word.lemma) == REPLACE:
            by_paragraph.setdefault(word.paragraph, {}).setdefault(word.lemma, word.surface)
    lines = [
        "<vocabulary_plan>",
        f"Keep ({len(keep)} words; each stays, as the source uses it): "
        + ", ".join(_named(word.lemma, word.surface) for word in keep),
        "",
        "Replace, by source paragraph (dictionary form; in brackets as written):",
    ]
    for paragraph in sorted(by_paragraph):
        words = ", ".join(
            _named(lemma, surface) for lemma, surface in by_paragraph[paragraph].items()
        )
        lines.append(f"[{paragraph + 1}] {words}")
    replace_count = len(plan.group(REPLACE))
    lines += [
        "",
        f"Of the {replace_count} replace words, the budget lets about {plan.room_to_stay()} stay.",
        "</vocabulary_plan>",
    ]
    return "\n".join(lines)


def _named(lemma: str, surface: str) -> str:
    return lemma if lemma == surface else f"{lemma} ({surface})"


@dataclass
class PlanCheck:
    difficulty: Difficulty  # of the rewrite, scored as the plan scores (met_before)
    dropped: list[PlannedWord]  # keep words not in the rewrite
    risky: list[WordTap]  # first use of each substitute the reader probably does not know
    remaining: list[WordTap]  # first use of each replace word still there, costliest first
    over: bool  # the rate is above what is accepted

    def needs_repair(self, failed_facts: int) -> bool:
        return bool(self.dropped or self.risky or self.over or failed_facts)


def check_plan(
    scorer: SectionScorer,
    plan: SectionPlan,
    source: Difficulty,
    paragraphs: list[str],
    budget: Budget,
) -> PlanCheck:
    difficulty = scorer.difficulty(paragraphs, plan.met_before)
    groups = {word.lemma: word.group for word in plan.words}
    known_before = {word.lemma for word in source.words} | {u.lemma for u in plan.met_before}
    first: dict[str, WordTap] = {}
    for word in difficulty.words:
        first.setdefault(word.lemma, word)
    costs: dict[str, float] = {}
    for word in difficulty.words:
        costs[word.lemma] = costs.get(word.lemma, 0.0) + word.tap
    return PlanCheck(
        difficulty,
        [w for w in plan.words if w.group in (KEPT, INTRODUCED) and w.lemma not in first],
        [w for w in first.values() if w.lemma not in known_before and w.model_tap >= RISKY_TAP],
        sorted(
            (w for w in first.values() if groups.get(w.lemma) == REPLACE),
            key=lambda w: -costs[w.lemma],
        ),
        difficulty.rate > budget.accept.high,
    )


def _listed(words: list[WordTap]) -> str:
    shown = ", ".join(f"{w.surface} (paragraph {w.paragraph + 1})" for w in words[:WORDS_LISTED])
    more = len(words) - WORDS_LISTED
    return shown + (f", and {more} more" if more > 0 else "")


def plan_check_report(
    check: PlanCheck, source: Difficulty, budget: Budget, facts: list[Graded]
) -> str:
    """The check's points, as the rewriter sees them in the one repair request."""
    difficulty = check.difficulty
    lines = [
        f"Difficulty: {difficulty.expected_taps:.1f} expected taps in {difficulty.eojeol} "
        f"eojeol, {difficulty.rate:.2f} per 100; the target is {budget.target.low:g}-"
        f"{budget.target.high:g}."
    ]
    if check.dropped:
        first_paragraph: dict[str, int] = {}
        for word in source.words:
            first_paragraph.setdefault(word.lemma, word.paragraph + 1)
        dropped = ", ".join(
            f"{_named(w.lemma, w.surface)} (source paragraph {first_paragraph.get(w.lemma, '?')})"
            for w in check.dropped
        )
        lines.append(
            f"Words of the keep list missing from your rewrite; bring each back as the source "
            f"uses it: {dropped}"
        )
    if check.risky:
        lines.append(
            "Substitutes you chose that this reader probably does not know; use a plainer "
            f"word, or the source's own: {_listed(check.risky)}"
        )
    if check.over:
        lines.append(
            "Too hard overall: too many replace words are still in the text. Replace more of "
            f"them, starting with the first listed: {_listed(check.remaining)}"
        )
    return "\n".join(lines + failed_fact_lines(facts))


def plan_record(
    plan: SectionPlan, check: PlanCheck, kept_words: list[dict], draft_checks: list[PlanCheck]
) -> dict:
    """The plan and what became of each of its words in the final text. `kept_words` is the
    rewriter's last list of replace words it kept, with its reasons."""
    reasons = {item["word"]: item["reason"] for item in kept_words}
    uses: dict[str, int] = {}
    for word in check.difficulty.words:
        uses[word.lemma] = uses.get(word.lemma, 0) + 1
    words = []
    for word in plan.words:
        if word.group == FREE:
            continue
        in_rewrite = uses.get(word.lemma, 0)
        reason = reasons.get(word.lemma, reasons.get(word.surface))
        if word.group in (KEPT, INTRODUCED):
            action = "kept as told" if in_rewrite else "dropped"
        elif not in_rewrite:
            action = "replaced"
        elif reason is not None:
            action = "kept for lack of a substitute"
        else:
            action = "kept unnamed"
        words.append(
            {
                "lemma": word.lemma,
                "surface": word.surface,
                "group": word.group,
                "tap_chance": round(word.tap_chance, 3),
                "keep_value": round(word.keep_value, 1),
                "source_uses": word.in_section,
                "rewrite_uses": in_rewrite,
                "action": action,
                "reason": reason if word.group == REPLACE and in_rewrite else None,
            }
        )
    return {
        "budget_taps": round(plan.budget_taps, 2),
        "taps": {name: round(plan.taps(name), 2) for name in (FREE, KEPT, INTRODUCED, REPLACE)},
        "room_to_stay": plan.room_to_stay(),
        "met_before": len(plan.met_before),
        # the plan's own scoring (kept words of earlier sections met) of each rewriter attempt
        "attempt_checks": [_check_summary(draft_check) for draft_check in draft_checks],
        "final_check": _check_summary(check),
        "words": words,
        "kept_words_named": kept_words,
    }


def _check_summary(check: PlanCheck) -> dict:
    return {
        "rate": round(check.difficulty.rate, 3),
        "expected_taps": round(check.difficulty.expected_taps, 2),
        "over": check.over,
        "dropped": [word.lemma for word in check.dropped],
        "risky": [
            {"lemma": w.lemma, "surface": w.surface, "tap": round(w.model_tap, 3)}
            for w in check.risky
        ],
        "replace_words_remaining": len(check.remaining),
    }
