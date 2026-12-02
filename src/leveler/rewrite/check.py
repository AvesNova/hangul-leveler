"""Deterministic acceptance check for one rewrite attempt.

An attempt is accepted when all of these hold:

  coverage      token coverage of the rewrite >= target (default 0.95); teach
                and keep words are not counted (see plan.py)
  length        eojeol(rewrite) / eojeol(source) within [min, max] (default 0.7-1.5)
  names         every proper noun and keep term of the source chunk occurs
                verbatim in the rewrite
  korean        Hangul is >= 80% of the letters in the rewrite

Ranking score (used to pick among attempts: best-of-n, and the best round of
feedback):

  score = 1[accepted]
        + coverage
        - 0.1  * |ln(length ratio)|
        - 0.5  * distance of the length ratio outside [min, max]
        - 0.05 * number of missing names
        - 1.0  * 1[not Korean]

So any accepted attempt outranks every rejected one; among accepted attempts
higher coverage wins, with a mild preference for keeping the original length
(0.1 * |ln ratio| is 0.01 at ratio 1.1, so a 1-point coverage gain outweighs
a 10% length change).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

from leveler.text.report import score_json

from .chunking import eojeol
from .plan import ChunkPlan, TextScorer


@dataclass(frozen=True)
class Criteria:
    target_coverage: float = 0.95
    min_length_ratio: float = 0.7
    max_length_ratio: float = 1.5
    min_hangul_share: float = 0.8


@dataclass
class Verdict:
    accepted: bool
    score: float
    coverage: float
    raw_coverage: float
    length_ratio: float
    eojeol: int
    hangul_share: float
    missing: list[str] = field(default_factory=list)
    unknown: list[dict] = field(default_factory=list)  # lemma, pos, count, rank
    failed: list[str] = field(default_factory=list)  # coverage | length | names | korean
    report: dict = field(default_factory=dict)  # full scorer report (allowed words removed)

    def to_json(self) -> dict:
        return asdict(self)


def hangul_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    # Hangul syllables, Jamo, Compatibility Jamo
    ranges = ((0xAC00, 0xD7A3), (0x1100, 0x11FF), (0x3130, 0x318F))
    hangul = sum(any(lo <= ord(c) <= hi for lo, hi in ranges) for c in letters)
    return hangul / len(letters)


def ranking_score(
    accepted: bool,
    coverage: float,
    ratio: float,
    missing: int,
    korean: bool,
    criteria: Criteria,
) -> float:
    log_ratio = abs(math.log(ratio)) if ratio > 0 else 10.0
    outside = max(criteria.min_length_ratio - ratio, ratio - criteria.max_length_ratio, 0.0)
    return (
        float(accepted)
        + coverage
        - 0.1 * log_ratio
        - 0.5 * outside
        - 0.05 * missing
        - (0.0 if korean else 1.0)
    )


def check(
    output: str,
    plan: ChunkPlan,
    scorer: TextScorer,
    allowed: frozenset[str],
    criteria: Criteria,
) -> Verdict:
    s, raw = scorer.score(output, allowed)
    n = eojeol(output)
    ratio = n / plan.eojeol if plan.eojeol else 0.0
    missing = [t for t in plan.must_keep if t not in output]
    share = hangul_share(output)
    failed = []
    coverage = s.token_coverage if s.token_coverage is not None else 0.0
    if coverage < criteria.target_coverage or not output.strip():
        failed.append("coverage")
    if not criteria.min_length_ratio <= ratio <= criteria.max_length_ratio:
        failed.append("length")
    if missing:
        failed.append("names")
    korean = share >= criteria.min_hangul_share
    if not korean:
        failed.append("korean")
    accepted = not failed
    return Verdict(
        accepted=accepted,
        score=ranking_score(accepted, coverage, ratio, len(missing), korean, criteria),
        coverage=coverage,
        raw_coverage=raw.token_coverage,
        length_ratio=ratio,
        eojeol=n,
        hangul_share=share,
        missing=missing,
        unknown=[
            {"lemma": u.lemma, "pos": u.pos, "count": u.count, "rank": u.rank} for u in s.unknown
        ],
        failed=failed,
        report=score_json(s),
    )
