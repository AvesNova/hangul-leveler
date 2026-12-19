"""A section's text one sentence to a line, each line rated by how hard it is for this reader.

Kept for a planned experiment: the cascade of progressively more refined fixes (private notes,
`cascade-draft-2026-12-15.md`) will show the writer its text rated this way. No pass of the
retelling uses it now.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from leveler.learner.repeat_curve import PlacedUnit

from .difficulty import SectionScorer

# taps per 100 eojeol of a line, outside the words to keep: up to this, the line's rating
RATINGS = ((4.5, "EASY"), (10.0, "A LITTLE HARD"), (20.0, "HARD"), (float("inf"), "MUCH TOO HARD"))
# a sentence ends at . ? ! … with any closing quotes or brackets after it, which stay with it
SENTENCE_END = re.compile(r"([.?!…][\"'”’」』)]*)\s+")


def sentences(paragraph: str) -> list[str]:
    """The paragraph's sentences, in order."""
    return [s for s in SENTENCE_END.sub(r"\1\n", paragraph).split("\n") if s.strip()]


def rated_lines(
    scorer: SectionScorer,
    lines: list[list[str]],
    keep: frozenset[str],
    numbers: bool,
    units_before: Sequence[PlacedUnit],
) -> str:
    """The section's lines, paragraph by paragraph, each with the rating of its expected taps
    per 100 eojeol outside the words to keep (`numbers`: and its number in the section), scored
    after `units_before` (the content units within one section's length before the section)."""
    difficulty = scorer.difficulty([" ".join(paragraph) for paragraph in lines], units_before)
    bounds, position = [], 0
    for paragraph in lines:
        for line in paragraph:
            position += len(line.split())
            bounds.append(position)
    taps = [0.0] * len(bounds)
    line = 0
    for word in sorted(difficulty.words, key=lambda word: word.eojeol):
        while line < len(bounds) - 1 and word.eojeol >= bounds[line]:
            line += 1
        if word.lemma not in keep:
            taps[line] += word.tap
    blocks, number = [], 0
    for paragraph in lines:
        block = []
        for text in paragraph:
            eojeol = bounds[number] - (bounds[number - 1] if number else 0)
            density = 100 * taps[number] / max(eojeol, 1)
            rating = next(label for bound, label in RATINGS if density <= bound)
            block.append(f"{f'{number + 1} ' if numbers else ''}{rating}: {text}")
            number += 1
        blocks.append("\n".join(block))
    return "\n\n".join(blocks)
