"""Coverage arithmetic.

The word probability estimates a no-tap (the gloss stays closed: neither a lookup nor a "just
checking" tap; learner/ordered_readout.py) while reading in averaged context, for a word with a
given number of earlier appearances in the scored text: their outcomes are unknown when the text
is scored, and the learner model fits how much easier a repeat is (see strength_models).
Coverage is computed as an expected count:

  token coverage = sum over content tokens of theta(appearance) / content tokens
  type coverage  = sum over distinct content units of theta(first appearance) / distinct units

Only `content` units count in coverage (see `tags.py` for what that includes); grammar is
assumed known, listed names and `other` tokens are excluded. The expected lookups count the
listed names too, each as its book's own word (learner/own_words.py): a reader opens a name as
they open a word. A Hangul unit with no lexical
match is scored as its own word (`scored_words`); a partial match, foreign script and hanja
without a match are scored as theta = 0. Scoring every unmatched unit as 0 made the reading forecast
certain of a lookup the learner did not make (an interjection such as 윽).

With no content tokens, coverage is None, not 1.0: an empty, English-only
or names-only text has not shown that it is readable. `Score.validity`
(`validity.py`) carries the counts a gate needs to reject such texts.

A unit is "unknown" when theta < 0.5. Unknowns are split into
`ranked_unknown` (the lexicon ranks the word, the learner is not expected to
know it) and `out_of_lexicon` (no usable rank: not in the lexicon, unranked,
partial match, foreign script or hanja).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from leveler.text import tags
from leveler.text.lexicon.table import Resolved
from leveler.text.validity import Validity, check

# (distinct word, the word of the unit it is scored in: itself, or the compound it is a part of,
# earlier appearances of that unit in the scored text) -> P(no tap), None if unknown. The words are
# identities of `lexicon/words.py`.
type WordProbability = Callable[[str, str, int], float | None]


# A compound is read as the product of its parts' probabilities times this factor. 1.0 is the
# plain product (knowing every part is assumed to be enough); a fitted discount goes here.
COMPOUND_DISCOUNT = 1.0
_HANGUL_WORD = re.compile(r"^[가-힣]+$")


def scored_words(r: Resolved) -> list[str]:
    """The distinct words whose word probabilities make the unit's reading probability: the
    word of its usable lexical entry (a compound: of each part); with no lexicon match at all,
    a Hangul unit's own word (the learner model's estimate for a word without a rank); none
    for a partial match (its lemma is only part of the word), foreign script or hanja, and
    none for a unit that is no distinct word (grammar; a name, unless it is read as its
    book's own word, learner/own_words.py)."""
    if not r.word:
        return []
    if r.unit.category == tags.PROPER:  # a name has a word only as its book's own word
        return [r.word]
    if r.parts:
        return list(r.part_words)
    if r.scored_entry:
        return [r.word]
    unmatched_hangul = r.match == "none" and r.lemma and _HANGUL_WORD.match(r.lemma)
    return [r.word] if unmatched_hangul else []


def unit_reading_probability(
    r: Resolved, probability: WordProbability, appearance: int = 0
) -> float:
    """Return the word prediction at its `appearance` (earlier appearances of the unit), made
    of `scored_words` (0 without any). A compound's probability is the product of its parts'
    at the compound's appearance."""
    words = scored_words(r)
    if not words:
        return 0.0
    result = COMPOUND_DISCOUNT if r.parts else 1.0
    for word in words:
        result *= probability(word, r.word, appearance) or 0.0
    return result


@dataclass
class UnitStat:
    lemma: str
    pos: str
    count: int
    rank: int | None
    rank_source: str | None
    match: str
    recall: float  # P(no tap) at the first appearance
    known_occurrences: float  # expected no-tap occurrences over all `count` appearances

    @property
    def ranked(self) -> bool:
        return self.rank is not None and self.match not in ("partial", "none")


@dataclass
class Score:
    category_tokens: dict[str, int]
    content_tokens: int
    content_types: int
    known_tokens: float
    known_types: float
    validity: Validity
    unknown: list[UnitStat] = field(default_factory=list)  # all, most frequent first
    ranked_unknown: list[UnitStat] = field(default_factory=list)
    out_of_lexicon: list[UnitStat] = field(default_factory=list)
    names: list[UnitStat] = field(default_factory=list)  # the text's own words

    @property
    def token_coverage(self) -> float | None:
        return self.known_tokens / self.content_tokens if self.content_tokens else None

    @property
    def expected_lookups(self) -> float:
        """Of the content words and the names."""
        return self.content_tokens - self.known_tokens + self.expected_name_lookups

    @property
    def expected_first_lookups(self) -> float:
        """Expected lookups if each word is looked up only the first time it appears."""
        return self.content_types - self.known_types + sum(1 - name.recall for name in self.names)

    @property
    def expected_name_lookups(self) -> float:
        return sum(name.count - name.known_occurrences for name in self.names)

    @property
    def type_coverage(self) -> float | None:
        return self.known_types / self.content_types if self.content_types else None


def _key(r: Resolved) -> tuple[str, str, str]:
    return (r.word, r.lemma, r.pos)


def _stats(units: list[Resolved], probability: WordProbability) -> list[UnitStat]:
    counts = Counter(_key(r) for r in units)
    first: dict[tuple[str, str, str], Resolved] = {}
    for r in units:
        first.setdefault(_key(r), r)
    stats = []
    for key, n in counts.items():
        r = first[key]
        e = r.entry
        stats.append(
            UnitStat(
                r.lemma,
                r.pos,
                n,
                r.rank,
                e.rank_source if e else None,
                r.match,
                unit_reading_probability(r, probability),
                sum(unit_reading_probability(r, probability, number) for number in range(n)),
            )
        )
    # most frequent first; ties: rarer word first, then alphabetical
    stats.sort(key=lambda s: (-s.count, -(s.rank or 10**9), s.lemma))
    return stats


def score(resolved: Iterable[Resolved], probability: WordProbability) -> Score:
    """The score of a text's units. Raises ValueError for a name that is not read as an own word of
    the text (`own_words.as_read`)."""
    resolved = list(resolved)
    names = [r for r in resolved if r.unit.category == tags.PROPER]
    if nameless := [r.lemma for r in names if not r.word]:
        raise ValueError(f"names that are not read as the text's own words: {nameless}")
    cat_tokens = Counter(r.unit.category for r in resolved)
    content = [r for r in resolved if r.unit.category == tags.CONTENT]
    stats = _stats(content, probability)
    unknown = [s for s in stats if s.recall < 0.5]
    return Score(
        category_tokens={c: cat_tokens.get(c, 0) for c in tags.CATEGORIES},
        content_tokens=len(content),
        content_types=len(stats),
        known_tokens=sum(s.known_occurrences for s in stats),
        known_types=sum(s.recall for s in stats),
        validity=check(resolved),
        unknown=unknown,
        ranked_unknown=[s for s in unknown if s.ranked],
        out_of_lexicon=[s for s in unknown if not s.ranked],
        names=_stats(names, probability),
    )
