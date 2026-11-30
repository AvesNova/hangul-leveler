"""Coverage arithmetic.

The known-word model is any callable `Entry | None -> P(known)`: either a
hard rank cutoff (`RankCutoff`, P is 0 or 1) or the vocabulary test's fitted
curve P(known | rank) (`CurveModel`). The arithmetic is the same for both,
because coverage is computed as an *expected* count:

  token coverage = sum over content tokens of P(known) / content tokens
  type coverage  = sum over distinct content units of P(known) / distinct units

A unit is listed as "unknown" when P(known) < 0.5. Only `content` units count;
grammar is assumed known in v0, proper nouns and `other` are excluded.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Protocol

from . import tags
from .lexicon.table import Entry, Resolved

DEFAULT_GRID = (500, 1000, 2000, 3000, 5000, 7500, 10000, 15000, 20000)


class KnownModel(Protocol):
    def __call__(self, entry: Entry | None) -> float: ...


@dataclass(frozen=True)
class RankCutoff:
    """Known iff the resolved rank is <= n. Unranked and out-of-lexicon: unknown."""

    n: int

    def __call__(self, entry: Entry | None) -> float:
        return 1.0 if entry is not None and entry.rank is not None and entry.rank <= self.n else 0.0


@dataclass
class CurveModel:
    """P(known) from the vocabulary test (`leveler vocabtest`).

    Words answered in the test are known or unknown as answered (`observed`,
    lemma -> known). Every other ranked word gets the fitted curve
    P = sigmoid(a * (theta - ln rank)). Unranked and out-of-lexicon: unknown.
    """

    theta: float
    a: float
    observed: dict[str, bool] = field(default_factory=dict)

    def __call__(self, entry: Entry | None) -> float:
        if entry is None:
            return 0.0
        if entry.lemma in self.observed:
            return 1.0 if self.observed[entry.lemma] else 0.0
        if entry.rank is None:
            return 0.0
        z = self.a * (self.theta - math.log(entry.rank))
        return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


@dataclass
class UnitStat:
    lemma: str
    pos: str
    count: int
    rank: int | None
    rank_source: str | None
    match: str
    p_known: float


@dataclass
class Score:
    category_tokens: dict[str, int]
    content_tokens: int
    content_types: int
    known_tokens: float
    known_types: float
    unknown: list[UnitStat] = field(default_factory=list)
    out_of_lexicon: list[UnitStat] = field(default_factory=list)
    proper: list[UnitStat] = field(default_factory=list)

    @property
    def token_coverage(self) -> float:
        return self.known_tokens / self.content_tokens if self.content_tokens else 1.0

    @property
    def type_coverage(self) -> float:
        return self.known_types / self.content_types if self.content_types else 1.0


def _key(r: Resolved) -> tuple[str, str]:
    return (r.lemma, r.pos)


def _stats(units: list[Resolved], model: KnownModel) -> list[UnitStat]:
    counts = Counter(_key(r) for r in units)
    first: dict[tuple[str, str], Resolved] = {}
    for r in units:
        first.setdefault(_key(r), r)
    stats = []
    for key, n in counts.items():
        r = first[key]
        e = r.entry
        stats.append(
            UnitStat(r.lemma, r.pos, n, r.rank, e.rank_source if e else None, r.match, model(e))
        )
    # most frequent first; ties: rarer word first, then alphabetical
    stats.sort(key=lambda s: (-s.count, -(s.rank or 10**9), s.lemma))
    return stats


def score(resolved: Iterable[Resolved], model: KnownModel) -> Score:
    resolved = list(resolved)
    cat_tokens = Counter(r.unit.category for r in resolved)
    content = [r for r in resolved if r.unit.category == tags.CONTENT]
    stats = _stats(content, model)
    return Score(
        category_tokens={c: cat_tokens.get(c, 0) for c in tags.CATEGORIES},
        content_tokens=len(content),
        content_types=len(stats),
        known_tokens=sum(s.p_known * s.count for s in stats),
        known_types=sum(s.p_known for s in stats),
        unknown=[s for s in stats if s.p_known < 0.5],
        out_of_lexicon=[s for s in stats if s.match == "none"],
        proper=_stats([r for r in resolved if r.unit.category == tags.PROPER], model),
    )


@dataclass
class FitPoint:
    n: int
    token_coverage: float
    type_coverage: float
    unknown_types: int


def fit(resolved: Iterable[Resolved], grid: Iterable[int] = DEFAULT_GRID) -> list[FitPoint]:
    """Coverage of one text as a function of the known-rank cutoff N."""
    resolved = list(resolved)
    out = []
    for n in grid:
        s = score(resolved, RankCutoff(n))
        out.append(FitPoint(n, s.token_coverage, s.type_coverage, len(s.unknown)))
    return out
