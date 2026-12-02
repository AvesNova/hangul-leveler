"""Per-chunk plan, straight from the scorer (no LLM).

For every chunk: its unknown content units with counts and ranks, the proper
nouns found, and its baseline coverage. v0 policy for each unknown unit:

  keep   invented / fantasy terms supplied by the user (--keep); like proper
         nouns they must survive unchanged and are not counted
  teach  the `teach_per_1000` most frequent unknown words of the WHOLE text
         (per 1000 content tokens of the whole text); allowed, not counted
  avoid  everything else: paraphrase with known words

"Not counted" means the unit is dropped from the coverage arithmetic, the way
proper nouns already are, so a teach word neither helps nor hurts coverage.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass, field

from leveler.text import tags
from leveler.text.lexicon.table import Lexicon, Resolved
from leveler.text.scorer import CurveModel, KnownModel, RankCutoff, Score, score

from .chunking import Chunk, eojeol

AVOID, TEACH, KEEP = "avoid", "teach", "keep"


def level_size(model: KnownModel) -> int:
    """Roughly how many of the most frequent words the reader knows."""
    if isinstance(model, RankCutoff):
        return model.n
    if isinstance(model, CurveModel):
        return round(math.exp(model.theta))  # rank at which P(known) = 0.5
    raise TypeError(f"no level size for {type(model).__name__}")


def _allowed(r: Resolved, allowed: frozenset[str]) -> bool:
    return r.lemma in allowed or any(c.lemma in allowed for c in r.unit.candidates)


class TextScorer:
    """Analyser + lexicon + known model; scores any text, optionally ignoring
    a set of allowed lemmas (teach and keep words)."""

    def __init__(
        self, analyser, lexicon: Lexicon, model: KnownModel, names: frozenset[str] = frozenset()
    ):
        self.analyser = analyser
        self.lexicon = lexicon
        self.model = model
        # the names list: names and invented terms, matched whole and excluded
        # from coverage (every other proper noun counts as a word; see names.py)
        self.names = frozenset(names)

    def resolve(self, text: str) -> list[Resolved]:
        units = self.analyser.analyse(text, self.names, self.lexicon.has_noun)
        return [self.lexicon.resolve(u) for u in units]

    def score(
        self, text: str, allowed: frozenset[str] = frozenset(), resolved=None
    ) -> tuple[Score, Score]:
        """(score without allowed words, raw score)."""
        resolved = resolved if resolved is not None else self.resolve(text)
        raw = score(resolved, self.model)
        if not allowed:
            return raw, raw
        kept = [
            r for r in resolved if not (r.unit.category == tags.CONTENT and _allowed(r, allowed))
        ]
        return score(kept, self.model), raw


@dataclass
class Word:
    lemma: str
    pos: str
    count: int
    rank: int | None
    action: str  # avoid | teach | keep


@dataclass
class ChunkPlan:
    chunk_id: str
    eojeol: int
    content_tokens: int
    baseline_coverage: float  # teach and keep words not counted
    raw_coverage: float  # every content unit counted
    words: list[Word] = field(default_factory=list)  # unknown units, most frequent first
    proper: list[str] = field(default_factory=list)  # proper nouns found by the analyser
    keep: list[str] = field(default_factory=list)  # --keep terms that occur in the chunk

    def lemmas(self, action: str) -> list[str]:
        return [w.lemma for w in self.words if w.action == action]

    @property
    def must_keep(self) -> list[str]:
        """Strings that must appear verbatim in the rewrite."""
        return list(dict.fromkeys(self.proper + self.keep))

    def to_json(self) -> dict:
        return asdict(self)


@dataclass
class Plans:
    chunks: list[ChunkPlan]
    teach: list[str]
    keep: list[str]
    content_tokens: int

    @property
    def allowed(self) -> frozenset[str]:
        return frozenset(self.teach) | frozenset(self.keep)


def select_teach(
    unknown_counts: Counter, content_tokens: int, per_1000: float, exclude: set[str]
) -> list[str]:
    budget = int(per_1000 * content_tokens / 1000)
    ranked = sorted(
        ((lemma, n) for lemma, n in unknown_counts.items() if lemma not in exclude),
        key=lambda x: (-x[1], x[0]),
    )
    return [lemma for lemma, _ in ranked[:budget]]


def build_plans(
    chunks: list[Chunk],
    scorer: TextScorer,
    teach_per_1000: float = 0.0,
    keep_terms: list[str] = (),
) -> Plans:
    keep = frozenset(keep_terms)
    resolved = [scorer.resolve(c.text) for c in chunks]

    # pass 1: whole-text unknown counts (keep terms excluded) -> teach words
    counts: Counter = Counter()
    total_content = 0
    for c, res in zip(chunks, resolved, strict=True):
        s, _ = scorer.score(c.text, keep, res)
        total_content += s.content_tokens
        for u in s.unknown:
            counts[u.lemma] += u.count
    teach = select_teach(counts, total_content, teach_per_1000, set(keep))
    allowed = keep | frozenset(teach)

    # pass 2: per-chunk plans
    plans = []
    for c, res in zip(chunks, resolved, strict=True):
        adjusted, raw = scorer.score(c.text, allowed, res)
        words = []
        for u in raw.unknown:
            action = KEEP if u.lemma in keep else TEACH if u.lemma in allowed else AVOID
            words.append(Word(u.lemma, u.pos, u.count, u.rank, action))
        proper = [p.lemma for p in raw.proper if p.lemma in c.text]
        plans.append(
            ChunkPlan(
                chunk_id=c.id,
                eojeol=eojeol(c.text),
                content_tokens=adjusted.content_tokens,
                baseline_coverage=adjusted.token_coverage,
                raw_coverage=raw.token_coverage,
                words=words,
                proper=proper,
                keep=[t for t in keep_terms if t in c.text],
            )
        )
    return Plans(plans, teach, list(keep_terms), total_content)
