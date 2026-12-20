"""The code referee of the naturalness pass (retelling.py): every paragraph's versions scored by
the reader's model, and the facts a new text lost.

  the score    per paragraph, its expected taps outside the keep words, a missing keep word of
               that source paragraph counting as `KEEP_MISSING_COST` taps
  the facts    checked on the new text; a paragraph whose new version loses a fact the text
               before had goes back to what it was

One retold paragraph per source paragraph, always: a version written as several paragraphs is
joined into one.

Assumption that could be wrong: version k of every paragraph is scored together with version k
of its neighbours, so a word's later appearances are costed in whichever versions it was scored
with.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from leveler.learner.repeat_curve import PlacedUnit

from .attempt import Attempt, paragraphs_of
from .difficulty import Difficulty, SectionScorer
from .plan import KEEP_GROUPS, SectionPlan

# A keep word of the source paragraph missing from a version costs this many expected taps in
# the choice: more than any one word's tap, so a version is not chosen for having dropped it.
KEEP_MISSING_COST = 2.0


@dataclass
class ScoredVersions:
    """Each paragraph's candidate versions with what the choice needs to know of them."""

    texts: list[list[str]]
    costs: list[list[float]]  # expected taps outside the keep words, plus missing keep words
    missing: list[list[int]]  # per version: the paragraph's keep words it lacks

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
    keep = {word.lemma for word in plan.words if word.group in KEEP_GROUPS}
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
    keep = {word.lemma for word in plan.words if word.group in KEEP_GROUPS}
    wanted = keep_words_wanted(plan, source)
    costs: list[list[float]] = [[] for _ in texts]
    lacking: list[list[int]] = [[] for _ in texts]
    for layer in range(max(len(versions) for versions in texts)):
        layout = [versions[min(layer, len(versions) - 1)] for versions in texts]
        difficulty = scorer.difficulty(layout, units_before)
        taps = [0.0] * len(texts)
        present: list[set[str]] = [set() for _ in texts]
        for word in difficulty.words:
            present[word.paragraph].add(word.lemma)
            if word.lemma not in keep:
                taps[word.paragraph] += word.tap
        for index, versions in enumerate(texts):
            if layer < len(versions):
                missing = wanted[index] - present[index]
                costs[index].append(taps[index] + KEEP_MISSING_COST * len(missing))
                lacking[index].append(len(missing))
    return ScoredVersions(texts, costs, lacking)


def lost_since(before: Attempt, after: Attempt) -> set[int]:
    """Indices of the source paragraphs named by facts `after` loses that `before` had (details
    are not counted)."""
    return {
        number - 1
        for was, now in zip(before.facts, after.facts, strict=True)
        if was.correct and now.lost
        for number in now.question.paragraphs
    }
