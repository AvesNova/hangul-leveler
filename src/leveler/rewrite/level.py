"""The reader's level in words a model can use: the expected share of known words per
frequency-rank band, and example words from the learner model.

A calibration check (private notes, level-description-2026-12-13) found that a description
moves the level of a model's guesses about this reader, not their order: with the prompt's one
sentence the rewriter's model put a word's tap chance 27 points too low on average, with bands
18, with bands and examples 9. The examples are drawn at
random, so they show the model's spread at each level, not hand-picked typical words.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence

from leveler.text.lexicon.table import Lexicon

from .prompts import READER, READER_LEVEL

RANK_BANDS = ((1, 1000), (1001, 2000), (2001, 3000), (3001, 5000), (5001, 10_000), (10_001, 20_000))
EXAMPLE_RANKS = 10_000  # examples come from the words at least this common
EXAMPLES_PER_GROUP = 30
KNOWN_BELOW, EDGE, UNKNOWN_ABOVE = 0.05, (0.35, 0.65), 0.90  # first-meeting tap chance
EXAMPLE_SEED = 20261213

TapChances = Callable[[Sequence[str]], Sequence[float]]


def reader_level(lexicon: Lexicon, tap_chances: TapChances, seed: int = EXAMPLE_SEED) -> str:
    """`READER` followed by the level in bands and examples. `tap_chances` gives the learner
    model's first-meeting tap chance of each lemma."""
    best_rank: dict[str, int] = {}
    for entry in lexicon.entries.values():
        if entry.rank is not None and entry.rank < best_rank.get(entry.lemma, 10**9):
            best_rank[entry.lemma] = entry.rank
    ranked = sorted(
        (lemma for lemma in best_rank if best_rank[lemma] <= RANK_BANDS[-1][1]), key=best_rank.get
    )
    taps = dict(zip(ranked, tap_chances(ranked), strict=True))
    bands = []
    for low, high in RANK_BANDS:
        inside = [taps[lemma] for lemma in ranked if low <= best_rank[lemma] <= high]
        known = 1 - sum(inside) / len(inside) if inside else 0.0
        bands.append(f"{known:.0%} of the words ranked {low:,}-{high:,}")
    candidates = [lemma for lemma in ranked if best_rank[lemma] <= EXAMPLE_RANKS]
    groups = (
        [lemma for lemma in candidates if taps[lemma] < KNOWN_BELOW],
        [lemma for lemma in candidates if EDGE[0] <= taps[lemma] <= EDGE[1]],
        [lemma for lemma in candidates if taps[lemma] > UNKNOWN_ABOVE],
    )
    randomness = random.Random(seed)
    known, edge, unknown = (
        ", ".join(
            sorted(randomness.sample(group, min(EXAMPLES_PER_GROUP, len(group))), key=best_rank.get)
        )
        for group in groups
    )
    level = READER_LEVEL.format(bands="; ".join(bands), known=known, edge=edge, unknown=unknown)
    return f"{READER}\n\n{level}"
