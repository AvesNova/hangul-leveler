"""Grammar pattern matcher (v0).

Reports which grammar points a text uses: particles, endings, auxiliaries and
the multi-morpheme expressions built from them (-(으)ㄹ 수밖에 없다, -아/어
버리다, -는 바람에). Patterns are data (`patterns.toml`); matching runs on the
analyser's morpheme stream and never changes it, so the scorer is unaffected.

For callers that already hold morphemes (the scorer holds `Unit`s):

    from leveler.text import grammar
    morphs = [m for u in units for m in u.morphs]
    for match in grammar.find_patterns(morphs):
        match.pattern.id, match.pattern.level, match.start, match.end

`find_patterns` treats its input as one stretch of text; use
`matcher.match_text` to analyse raw text sentence by sentence.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

from leveler.text.analyser import Morph
from leveler.text.grammar.kimchi import KimchiRanks
from leveler.text.grammar.matcher import (
    GrammarMatcher,
    Match,
    Sentence,
    match_text,
    split_sentences,
)
from leveler.text.grammar.patterns import Pattern, PatternError, load_patterns
from leveler.text.grammar.report import above_level, inventory

__all__ = [
    "GrammarMatcher",
    "KimchiRanks",
    "Match",
    "Pattern",
    "PatternError",
    "Sentence",
    "above_level",
    "default_matcher",
    "find_patterns",
    "inventory",
    "load_patterns",
    "match_text",
    "split_sentences",
]


@lru_cache(maxsize=1)
def default_matcher() -> GrammarMatcher:
    """The matcher for the shipped pattern file (loaded once)."""
    return GrammarMatcher.load()


def find_patterns(morphs: Sequence[Morph], matcher: GrammarMatcher | None = None) -> list[Match]:
    """Non-overlapping grammar matches over a morpheme list, in text order."""
    return (matcher or default_matcher()).match(morphs)
