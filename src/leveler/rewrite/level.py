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

from .prompts import ENGLISH, WriterTexts

RANK_BANDS = ((1, 1000), (1001, 2000), (2001, 3000), (3001, 5000), (5001, 10_000), (10_001, 20_000))
EXAMPLE_RANKS = 10_000  # examples come from the words at least this common
EXAMPLES_PER_GROUP = 30
# first-meeting tap chance: the chance the gloss is opened, by a lookup or a check
KNOWN_BELOW, EDGE, UNKNOWN_ABOVE = 0.05, (0.35, 0.65), 0.90
EXAMPLE_SEED = 20261213
# What a rewriter can be told of the reader's level, by name (`--reader`):
#   level       the share of known words per frequency band, and example words
#   known-list  every word the learner model expects the reader to know, the surest first
#   star-list   every common word, known or not, one a line with 1-5 stars for the chance the
#               reader knows it, the surest first
READER_PARTS = ("level", "known-list", "star-list")
DEFAULT_PARTS = ("level", "known-list")
# The known-words list: every word at least as common as the last rank band whose
# first-meeting tap chance is below the last bound, in these bands of tap chance.
KNOWN_WORD_BANDS = ((0.0, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 0.30))
STAR_RANKS = 10_000  # the star list rates the words at least this common
# Stars by the chance the reader knows the word: at least this chance for 5, 4, 3 and 2 stars.
STAR_BOUNDS = (0.9, 0.7, 0.5, 0.3)

TapChances = Callable[[Sequence[str]], Sequence[float]]


def reader_level(
    lexicon: Lexicon,
    tap_chances: TapChances,
    seed: int = EXAMPLE_SEED,
    parts: Sequence[str] = DEFAULT_PARTS,
    texts: WriterTexts = ENGLISH,
) -> str:
    """The reader's description followed by the named `parts` of the level (`READER_PARTS`),
    in the language of `texts`. `tap_chances` gives the learner model's first-meeting tap
    chance of each lemma."""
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
    written = {
        "level": lambda: texts.reader_level.format(
            bands="; ".join(bands), known=known, edge=edge, unknown=unknown
        ),
        "known-list": lambda: known_word_list(ranked, taps, texts.known_words),
        "star-list": lambda: star_word_list(
            [lemma for lemma in ranked if best_rank[lemma] <= STAR_RANKS], taps, texts.star_words
        ),
    }
    return "\n\n".join([texts.reader, *(written[part]() for part in parts)])


def known_word_list(lemmas: Sequence[str], taps: dict[str, float], template: str) -> str:
    """The words among `lemmas` the reader probably knows, in bands of how sure the learner
    model is, the surest first within each band."""
    bands = []
    for low, high in KNOWN_WORD_BANDS:
        inside = sorted((lemma for lemma in lemmas if low <= taps[lemma] < high), key=taps.get)
        bands.append(
            f"Known with a chance of {1 - high:.0%} to {1 - low:.0%} ({len(inside):,} words): "
            + ", ".join(inside)
        )
    return template.format(bound=1 - KNOWN_WORD_BANDS[-1][1], bands="\n\n".join(bands))


def stars(known_chance: float) -> int:
    """5 stars for a chance of at least `STAR_BOUNDS[0]` that the reader knows the word, down
    to 1 for less than the last bound."""
    return 5 - sum(known_chance < bound for bound in STAR_BOUNDS)


def star_word_list(lemmas: Sequence[str], taps: dict[str, float], template: str) -> str:
    """Every one of `lemmas` on a line with its stars, the surest first."""
    lines = [f"{lemma} {stars(1 - taps[lemma])}" for lemma in sorted(lemmas, key=taps.get)]
    five, four, three, two = (f"{bound:.0%}" for bound in STAR_BOUNDS)
    return template.format(
        count=len(lines), five=five, four=four, three=three, two=two, words="\n".join(lines)
    )
