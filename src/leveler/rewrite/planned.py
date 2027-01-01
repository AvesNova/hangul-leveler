"""The plan arm of the rewrite loop: the rewriter retells the section for the reader, given
the section's vocabulary plan (plan.py).

  the request  the words to keep (an instruction) and the other words of the source the reader
               probably does not know (information, not a list of edits); no number per word
  the check    one pass of code over the retelling, whatever each word's origin: keep words
               that went missing, spoken paragraphs that lost their quotation marks, and the
               section's rate against the budget
  ease, fix    (retelling.py; the default recipe, retelling.DEFAULT_PASSES) one job each:
               `ease` is sent only the words to tell without (`ease_points`), `fix` only what
               is wrong (lost facts, missing keep words, lost quotation marks)
  the record   per planned word what happened to it and why, for the learner model later: a
               word left in because the rewriter found no other way is on the page for another
               reason than one the plan introduced

The check, the attempts' own difficulty and the reader all score the section after the
text before it (`units_before`, `SectionScorer.units_before`).
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass

from leveler.learner.repeat_curve import PlacedUnit

from .attempt import failed_fact_lines
from .difficulty import Budget, Difficulty, SectionScorer, WordTap
from .plan import BOOK, FREE, INTRODUCED, KEEP_GROUPS, KEPT, REPLACE, PlannedWord, SectionPlan
from .prompts import GUESSABLE_KEEPS, PLAN_REWRITER_SYSTEM, TRANSLATED_SOURCE
from .questions import Graded

OPENING_QUOTE = "\u201c"
CLOSING_QUOTE = "\u201d"
STRAIGHT_QUOTE = '"'

HARD_TAP = 0.3  # a word outside the keep list counts as hard from this tap chance
WORDS_LISTED = 40  # per kind of point in an ease request
# In a crowded place every word outside the keep list is listed from this tap chance; so is
# every such word of the section once it is over the target with no hard word left.
LESS_KNOWN_TAP = 0.15


# No pass of a section starts once the section has cost this much, in US dollars, its facts and
# quiz included: the text that stands then is the retelling. 30 sections of the recipe of
# 2026-12-20 cost 0.07 to 0.16 and one pass at most about 0.03, so the limit is not met while
# the recipe behaves, and a section ends at most one pass above it.
SECTION_COST_LIMIT = 0.30


@dataclass(frozen=True)
class PlanArm:
    plan: SectionPlan
    reader: str  # the reader's description with their level (level.py)
    # the retelling's passes in order, by name (retelling.PASSES); the default recipe is
    # retelling.DEFAULT_PASSES
    passes: tuple[str, ...]
    brief: tuple[str, ...] = ()  # changes to the instructions, by name (prompts.BRIEF_PARTS)
    cost_limit: float = SECTION_COST_LIMIT  # US dollars; no pass starts at or above it


def plan_system(reader: str, budget: Budget, brief: tuple[str, ...] = ()) -> str:
    system = PLAN_REWRITER_SYSTEM.format(
        reader=reader, low=budget.target.low, high=budget.target.high
    )
    added = {
        "translated-source": TRANSLATED_SOURCE,
        "guessable-keeps": GUESSABLE_KEEPS,
    }
    return system + "".join(text for part, text in added.items() if part in brief)


def plan_block(plan: SectionPlan, source: Difficulty) -> str:
    """The plan as the rewriter sees it: the words to keep and the other words of the source
    the reader probably does not know, in dictionary form (with the form written in the source),
    in the order they first appear."""
    groups = {word.lemma: word.group for word in plan.words}
    listed: dict[str, dict[str, str]] = {KEPT: {}, INTRODUCED: {}, BOOK: {}, REPLACE: {}}
    for word in source.words:
        if groups.get(word.lemma) in listed:
            listed[groups[word.lemma]].setdefault(word.lemma, word.surface)
    keep = {**listed[KEPT], **listed[INTRODUCED], **listed[BOOK]}
    return "\n".join(
        [
            "<vocabulary_plan>",
            f"Words to keep ({len(keep)}): "
            + ", ".join(_named(lemma, surface) for lemma, surface in keep.items()),
            "",
            f"Words the reader probably does not know ({len(listed[REPLACE])}): "
            + ", ".join(_named(lemma, surface) for lemma, surface in listed[REPLACE].items()),
            "</vocabulary_plan>",
        ]
    )


def _named(lemma: str, surface: str) -> str:
    return lemma if lemma == surface else f"{lemma} ({surface})"


@dataclass
class PlanCheck:
    difficulty: Difficulty  # of the rewrite, scored after the text before it
    dropped: list[PlannedWord]  # keep words not in the rewrite
    # first use of each word outside the keep list with a tap chance of `HARD_TAP` or more,
    # wherever it came from (the source or the rewriter), costliest first
    hard: list[WordTap]
    new_hard: list[str]  # the lemmas among them that are not in the source section
    over: bool  # the rate is above what is accepted
    # paragraphs (from 0) spoken in the source whose quotation marks the rewrite has lost; None
    # when the rewrite split or joined paragraphs, so the two cannot be compared one by one
    paragraphs_without_quotes: list[int] | None
    keep: frozenset[str] = frozenset()  # the lemmas of the plan's keep words


def _quote_balance(paragraph: str) -> int:
    return paragraph.count(OPENING_QUOTE) - paragraph.count(CLOSING_QUOTE)


def _has_double_quote(paragraph: str) -> bool:
    return any(mark in paragraph for mark in (OPENING_QUOTE, CLOSING_QUOTE, STRAIGHT_QUOTE))


def paragraphs_that_lost_quotes(
    source_paragraphs: Sequence[str], paragraphs: Sequence[str]
) -> list[int]:
    """The indices (from 0) of the paragraphs whose speech lost its quotation marks: the source
    paragraph has a double quotation mark and the retelling's paragraph has none, or leaves
    a different number of speeches open (opening marks minus closing marks) than the source
    does. A speech that runs on into the next paragraph is open in the source too and must
    stay open. A straight quote counts only as 'has a mark'; single quotes are not checked.
    Raises ValueError when the two have different numbers of paragraphs."""
    if len(source_paragraphs) != len(paragraphs):
        raise ValueError(
            f"the source has {len(source_paragraphs)} paragraphs and the retelling "
            f"{len(paragraphs)}: quotation marks cannot be compared paragraph by paragraph"
        )
    return [
        index
        for index, (source_paragraph, paragraph) in enumerate(
            zip(source_paragraphs, paragraphs, strict=True)
        )
        if _has_double_quote(source_paragraph)
        and (
            not _has_double_quote(paragraph)
            or _quote_balance(paragraph) != _quote_balance(source_paragraph)
        )
    ]


def check_plan(
    scorer: SectionScorer,
    plan: SectionPlan,
    source: Difficulty,
    source_paragraphs: Sequence[str],
    paragraphs: list[str],
    units_before: Sequence[PlacedUnit],
    budget: Budget,
) -> PlanCheck:
    """The plan's check of `paragraphs`, the retelling of `source_paragraphs`, scored after
    `units_before` (the content units of the text before the section,
    `SectionScorer.units_before`)."""
    difficulty = scorer.difficulty(paragraphs, units_before)
    keep = {word.lemma for word in plan.words if word.group in KEEP_GROUPS}
    in_source = {word.lemma for word in source.words}
    first: dict[str, WordTap] = {}
    costs: dict[str, float] = {}
    for word in difficulty.words:
        first.setdefault(word.lemma, word)
        costs[word.lemma] = costs.get(word.lemma, 0.0) + word.tap
    hard = sorted(
        (w for w in first.values() if w.lemma not in keep and w.tap >= HARD_TAP),
        key=lambda w: -costs[w.lemma],
    )
    return PlanCheck(
        difficulty,
        [w for w in plan.words if w.group in KEEP_GROUPS and w.lemma not in first],
        hard,
        [w.lemma for w in hard if w.lemma not in in_source],
        difficulty.rate > budget.accept.high,
        paragraphs_that_lost_quotes(source_paragraphs, paragraphs)
        if len(paragraphs) == len(source_paragraphs)
        else None,
        frozenset(keep),
    )


def dropped_line(check: PlanCheck, source: Difficulty) -> str:
    """The keep words missing from the rewrite, with the source paragraph each is used in."""
    first_paragraph: dict[str, int] = {}
    for word in source.words:
        first_paragraph.setdefault(word.lemma, word.paragraph + 1)
    dropped = ", ".join(
        f"{_named(w.lemma, w.surface)} (source paragraph {first_paragraph.get(w.lemma, '?')})"
        for w in check.dropped
    )
    return (
        "Words of the keep list missing from your rewrite; bring each back as the source "
        f"uses it: {dropped}"
    )


def lost_quotes_line(check: PlanCheck) -> str:
    """The spoken paragraphs that lost their quotation marks, numbered as in <your_rewrite>."""
    numbers = ", ".join(str(index + 1) for index in check.paragraphs_without_quotes)
    subject = (
        f"Paragraph {numbers} is spoken aloud in the source and has"
        if len(check.paragraphs_without_quotes) == 1
        else f"Paragraphs {numbers} are spoken aloud in the source and have"
    )
    return (
        f"{subject} lost the quotation marks in your rewrite; put the marks \u201c \u201d back "
        "around exactly what is spoken, as in the same paragraph of the source, and change no "
        "other word."
    )


def ease_points(
    check: PlanCheck, budget: Budget, needed: Collection[str] = ()
) -> dict[int, list[WordTap]]:
    """The words an `ease` pass should tell without, per paragraph of the retelling (from 0),
    in reading order; all are outside the keep list, and none is among `needed` (lemmas a
    `fix` had to bring in for a fact).

    Over the target (`budget.target.high`): the first use of every hard word (`HARD_TAP`),
    costliest first, at most `WORDS_LISTED`; with no hard word left, of every less-known word
    (`LESS_KNOWN_TAP`). At any rate: the less-known words of each stretch over the widest
    window cap that is accepted (`budget.accept.caps[0]`, 50 eojeol: several sentences). A
    stretch whose words are all keep words adds nothing: no word of it may go.

    The places over the narrow cap (8 eojeol: two or three hard words in one clause) are not
    listed. At the target rate random order of a section's words gives about one of them, and
    listing them removed none: 7 in six texts with and without, the same rate, and no
    preference of the model judges (private repo, notes/recipe-redesign-2026-12-20)."""
    difficulty = check.difficulty
    listed: list[WordTap] = []
    if difficulty.rate > budget.target.high:
        hard = [word for word in check.hard if word.lemma not in needed]
        listed += (hard or _first_uses(check, LESS_KNOWN_TAP))[:WORDS_LISTED]
    for widest in budget.accept.caps[:1]:  # a budget without window caps has no stretch
        for stretch in difficulty.dense_spots(widest):
            listed += [
                word
                for word in stretch.words
                if word.lemma not in check.keep and word.tap >= LESS_KNOWN_TAP
            ]
    points: dict[int, list[WordTap]] = {}
    listed = [word for word in listed if word.lemma not in needed]
    for word in sorted(set(listed), key=lambda word: word.eojeol):
        points.setdefault(word.paragraph, []).append(word)
    return points


def _first_uses(check: PlanCheck, least_tap: float) -> list[WordTap]:
    """First use of each word outside the keep list with a tap chance of `least_tap` or more,
    costliest (over all its uses) first."""
    first: dict[str, WordTap] = {}
    costs: dict[str, float] = {}
    for word in check.difficulty.words:
        first.setdefault(word.lemma, word)
        costs[word.lemma] = costs.get(word.lemma, 0.0) + word.tap
    chosen = [w for w in first.values() if w.lemma not in check.keep and w.tap >= least_tap]
    return sorted(chosen, key=lambda word: -costs[word.lemma])


def ease_report(points: dict[int, list[WordTap]]) -> str:
    """The points as the rewriter sees them in an `ease` request: nothing but the words, by
    paragraph of the retelling."""
    return "\n".join(
        f"[{paragraph + 1}] " + ", ".join(dict.fromkeys(word.surface for word in words))
        for paragraph, words in points.items()
    )


def fix_report(check: PlanCheck, source: Difficulty, facts: list[Graded]) -> str:
    """What is wrong with a retelling, as the rewriter sees it in a `fix` request: the lost
    facts (`facts`: those a reader got wrong), the keep words that went missing and the spoken
    paragraphs that lost their quotation marks."""
    lines = failed_fact_lines(facts)
    if check.dropped:
        lines.append(dropped_line(check, source))
    if check.paragraphs_without_quotes:
        lines.append(lost_quotes_line(check))
    return "\n".join(lines)


def plan_record(
    plan: SectionPlan,
    check: PlanCheck,
    kept_words: list[dict],
    draft_checks: list[PlanCheck],
    units_before: Sequence[PlacedUnit],
) -> dict:
    """The plan and what became of each of its words in the final text. `kept_words` is the
    rewriter's last list of replace words it kept, with its reasons. `units_before`: the
    units of the text before it the checks scored the section after."""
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
        if word.group in KEEP_GROUPS:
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
        "taps": {name: round(plan.taps(name), 2) for name in (FREE, *KEEP_GROUPS, REPLACE)},
        "own_word_taps": round(plan.own_word_taps, 2),
        # units the section was scored after: by the plan (the text before it, written
        # or planned) and by the checks (as written)
        "plan_units_before": len(plan.units_before),
        "units_before": len(units_before),
        # the check of each rewriter attempt (scored as the attempt's own difficulty)
        "attempt_checks": [_check_summary(draft_check) for draft_check in draft_checks],
        "final_check": _check_summary(check),
        "words": words,
        "kept_words_named": kept_words,
    }


def _check_summary(check: PlanCheck) -> dict:
    return {
        "rate": round(check.difficulty.rate, 3),
        "expected_taps": round(check.difficulty.expected_taps, 2),
        "own_word_taps": round(check.difficulty.own_word_taps, 2),
        "over": check.over,
        "dropped": [word.lemma for word in check.dropped],
        # from 0; null: the paragraphs do not line up with the source's
        "paragraphs_without_quotes": check.paragraphs_without_quotes,
        "hard_words": [
            {
                "lemma": w.lemma,
                "surface": w.surface,
                "tap": round(w.tap, 3),
                "new": w.lemma in check.new_hard,
            }
            for w in check.hard
        ],
    }
