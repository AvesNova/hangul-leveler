"""Retelling by proposals: the rewriter writes several versions of each paragraph and code
takes, paragraph by paragraph, the version the reader's model scores best.

Why: a rewriter cannot see the learner model, so the words it brings in are guesses, and a
repair swaps failed guesses for fresh ones (runs of 2026-12-14: a cheap rewriter added about
half as many expected taps in each repair as it removed, and plain repairs stalled above the
target). The scorer is exact and free, so the rewriter proposes and the scorer chooses:

  the draft    `versions` tellings of every source paragraph, built differently
  the choice   per paragraph, the version with the fewest expected taps outside the keep
               words, a missing keep word of that source paragraph counting as
               `KEEP_MISSING_COST` taps
  a repair     new versions of the paragraphs that still hold hard words, each listed with the
               words of its earlier versions the reader probably does not know and their tap
               chances; the standing version stays a candidate, so a repair cannot raise a
               paragraph's cost. A paragraph named by a lost fact must change.
  the facts    checked on the chosen text; a paragraph whose new version loses a fact the
               text before had goes back to what it was

The passes that do this are in retelling.py (`draft:N`, `repair:N`, `sheet:N`); here is what
they share: scoring the versions, the choice, and the requests.

One retold paragraph per source paragraph, always: a version written as several paragraphs is
joined into one.

Assumptions that could be wrong: the versions of neighbouring paragraphs are chosen
independently, so a word's later appearances are costed in whichever versions it was scored
with (`scored_versions` scores version k of every paragraph together); and versions written in
one reply may differ too little to give the choice anything to do (see the record's costs).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from leveler.learner.repeat_curve import PlacedUnit

from .attempt import Attempt, failed_fact_lines, paragraphs_of
from .difficulty import Budget, Difficulty, SectionScorer, WordTap
from .plan import INTRODUCED, KEPT, SectionPlan
from .planned import HARD_TAP, PlanCheck, difficulty_line, dropped_line
from .prompts import (
    PROPOSALS_REPAIR_TASK,
    PROPOSALS_SHEET_TASK,
    numbered,
)

# A keep word of the source paragraph missing from a version costs this many expected taps in
# the choice: more than any one word's tap, so a version is not chosen for having dropped it.
KEEP_MISSING_COST = 2.0
WORDS_PER_PARAGRAPH = 12  # hard words listed with a paragraph in a repair request
# The word sheet's bands of first-meeting tap chance below `HARD_TAP`, as the rewriter reads
# them; words at or above the last bound are listed as unknown, each with its tap chance.
SHEET_BANDS = (
    (0.1, "The reader surely knows (use freely)"),
    (HARD_TAP, "The reader probably knows"),
)


@dataclass
class ScoredVersions:
    """Each paragraph's candidate versions with what the choice needs to know of them."""

    texts: list[list[str]]
    costs: list[list[float]]  # expected taps outside the keep words, plus missing keep words
    # per version: the first use of each of its words outside the keep words
    words: list[list[list[WordTap]]]
    missing: list[list[int]]  # per version: the paragraph's keep words it lacks

    def hard_words(self, paragraph: int) -> list[WordTap]:
        """The words in any version of the paragraph that the reader probably does not know
        (tap chance of `HARD_TAP` or more), likeliest tap first."""
        return [word for word in self.all_words([paragraph]) if word.model_tap >= HARD_TAP]

    def all_words(self, paragraphs: list[int] | None = None) -> list[WordTap]:
        """One use of every word in the versions of `paragraphs` (default: all), likeliest
        tap first."""
        found: dict[str, WordTap] = {}
        for index in range(len(self.words)) if paragraphs is None else paragraphs:
            for version in self.words[index]:
                for word in version:
                    if word.lemma not in found or word.model_tap > found[word.lemma].model_tap:
                        found[word.lemma] = word
        return sorted(found.values(), key=lambda word: -word.model_tap)

    def cheapest(self) -> list[int]:
        """Per paragraph, the index of its cheapest version (the earliest among equals)."""
        return [min(range(len(costs)), key=costs.__getitem__) for costs in self.costs]

    def record(self, chosen: list[int]) -> list[dict]:
        return [
            {
                "paragraph": number,
                "chosen": index,
                "versions": [
                    {"text": text, "cost": round(cost, 3)}
                    for text, cost in zip(texts, costs, strict=True)
                ],
            }
            for number, (texts, costs, index) in enumerate(
                zip(self.texts, self.costs, chosen, strict=True), 1
            )
        ]


def one_paragraph(text: str) -> str:
    return " ".join(paragraphs_of(text))


def versions_in(reply: dict, paragraph_count: int) -> dict[int, list[str]]:
    """The reply's versions by paragraph index (from 0); empty texts and paragraph numbers
    outside the section are left out."""
    found: dict[int, list[str]] = {}
    for item in reply["paragraphs"]:
        index = item["paragraph"] - 1
        texts = [one_paragraph(text) for text in item["versions"]]
        texts = [text for text in texts if text]
        if 0 <= index < paragraph_count and texts:
            found.setdefault(index, []).extend(texts)
    return found


def keep_words_wanted(plan: SectionPlan, source: Difficulty) -> list[set[str]]:
    """Per source paragraph, the keep words the source uses there."""
    keep = {word.lemma for word in plan.words if word.group in (KEPT, INTRODUCED)}
    wanted: list[set[str]] = [set() for _ in source.paragraphs]
    for word in source.words:
        if word.lemma in keep:
            wanted[word.paragraph].add(word.lemma)
    return wanted


def scored_versions(
    scorer: SectionScorer,
    plan: SectionPlan,
    source: Difficulty,
    texts: list[list[str]],
    units_before: Sequence[PlacedUnit],
) -> ScoredVersions:
    """Score every version: version k of every paragraph is scored as one text (a paragraph
    with fewer versions lends its last), so each version is costed among neighbours, after
    `units_before` (the content units within one section's length before the section)."""
    keep = {word.lemma for word in plan.words if word.group in (KEPT, INTRODUCED)}
    wanted = keep_words_wanted(plan, source)
    costs: list[list[float]] = [[] for _ in texts]
    words: list[list[list[WordTap]]] = [[] for _ in texts]
    lacking: list[list[int]] = [[] for _ in texts]
    for layer in range(max(len(versions) for versions in texts)):
        layout = [versions[min(layer, len(versions) - 1)] for versions in texts]
        difficulty = scorer.difficulty(layout, units_before)
        taps = [0.0] * len(texts)
        present: list[set[str]] = [set() for _ in texts]
        first_uses: list[dict[str, WordTap]] = [{} for _ in texts]
        for word in difficulty.words:
            present[word.paragraph].add(word.lemma)
            if word.lemma in keep:
                continue
            taps[word.paragraph] += word.tap
            first_uses[word.paragraph].setdefault(word.lemma, word)
        for index, versions in enumerate(texts):
            if layer < len(versions):
                missing = wanted[index] - present[index]
                costs[index].append(taps[index] + KEEP_MISSING_COST * len(missing))
                words[index].append(list(first_uses[index].values()))
                lacking[index].append(len(missing))
    return ScoredVersions(texts, costs, words, lacking)


def paragraphs_to_redo(
    check: PlanCheck, attempt: Attempt, paragraph_count: int
) -> tuple[list[int], set[int]]:
    """Indices of the paragraphs a repair asks new versions of, and those among them that
    must change (a lost fact names them): the standing version of the others stays a
    candidate."""
    must_change = {
        number - 1
        for graded in attempt.facts
        if not graded.correct
        for number in graded.question.paragraphs
        if 1 <= number <= paragraph_count
    }
    with_hard_words = {word.paragraph for word in check.hard} if check.over else set()
    return sorted(must_change | with_hard_words), must_change


def repair_request(
    paragraphs: list[str],
    scored: ScoredVersions,
    check: PlanCheck,
    attempt: Attempt,
    source: Difficulty,
    budget: Budget,
    redo: list[int],
    versions: int,
) -> str:
    """The chosen text, what the check found and, per paragraph to tell again, the words of
    all its versions so far that the reader probably does not know, likeliest tap first."""
    lines = [difficulty_line(check, budget)]
    if check.dropped:
        lines.append(dropped_line(check, source))
    lines.append(
        "Paragraphs to tell again, each with the words of your versions of it that this "
        "reader probably does not know (chance of a tap):"
    )
    for index in redo:
        listed = ", ".join(
            f"{word.surface} {word.model_tap:.0%}"
            for word in scored.hard_words(index)[:WORDS_PER_PARAGRAPH]
        )
        lines.append(f"- [{index + 1}] {listed or 'see the facts below'}")
    lines += failed_fact_lines(attempt.facts)
    report = "\n".join(lines)
    return (
        f"<your_retelling>\n{numbered(paragraphs)}\n</your_retelling>\n\n"
        f"<check_results>\n{report}\n</check_results>\n\n"
        f"{PROPOSALS_REPAIR_TASK.format(versions=versions)}"
    )


def word_sheet(scored: ScoredVersions) -> str:
    """Every word of the versions written so far (outside the keep words) as the reader's
    model rates it: in bands of tap chance, the surest first within a band."""
    words = scored.all_words()[::-1]
    lines = ["<word_sheet>"]
    low = 0.0
    for high, label in SHEET_BANDS:
        inside = [word.lemma for word in words if low <= word.model_tap < high]
        if inside:
            lines.append(f"{label}: {', '.join(inside)}")
        low = high
    unknown = [f"{word.lemma} {word.model_tap:.0%}" for word in words if word.model_tap >= low]
    if unknown:
        lines.append(
            "The reader probably does not know (chance of a tap), do not use: "
            + ", ".join(unknown[::-1])
        )
    return "\n".join([*lines, "</word_sheet>"])


def sheet_request(
    paragraphs: list[str],
    scored: ScoredVersions,
    check: PlanCheck,
    attempt: Attempt,
    source: Difficulty,
    budget: Budget,
    versions: int,
) -> str:
    """A request to tell the whole section again, knowing how the reader's model rates every
    word of the versions written so far."""
    lines = [difficulty_line(check, budget)]
    if check.dropped:
        lines.append(dropped_line(check, source))
    report = "\n".join(lines + failed_fact_lines(attempt.facts))
    return (
        f"<your_retelling>\n{numbered(paragraphs)}\n</your_retelling>\n\n"
        f"<check_results>\n{report}\n</check_results>\n\n{word_sheet(scored)}\n\n"
        f"{PROPOSALS_SHEET_TASK.format(versions=versions)}"
    )


def lost_since(before: Attempt, after: Attempt) -> set[int]:
    """Indices of the source paragraphs named by facts `after` loses that `before` had."""
    return {
        number - 1
        for was, now in zip(before.facts, after.facts, strict=True)
        if was.correct and not now.correct
        for number in now.question.paragraphs
    }
