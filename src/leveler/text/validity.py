"""Is this text a fair thing to score? Counts a gate can reject on.

Coverage only says what share of the *counted* tokens are known, so a text
can score well by leaving the count: writing names, numbers or ㅋㅋ instead of
words, or by being gibberish that Kiwi splits into common one-syllable nouns
(철 학 을 공 부 한 다, 학교애). The record makes those visible:

  content_tokens       tokens counted for coverage (coverage is None at 0)
  word_tokens          content + excluded word-like tokens (names, jamo
                       runs, numbers, symbols); punctuation is not counted
  tokens_by_kind       proper (listed names, excluded), foreign and hanja
                       (counted as unknown content), jamo, number, symbol
                       (excluded), punctuation
  share_by_kind        each of those divided by word_tokens
  excluded_share       (proper + jamo + number + symbol) / word_tokens
  partial_tokens       content tokens matched only by dropping a prefix or
                       suffix (counted unknown)
  one_syllable_share   content tokens whose dictionary form is one syllable
  content_eojeols      eojeols holding at least one content token
  units_per_eojeol     content tokens / content_eojeols
  warnings             thresholds below that were crossed

The thresholds are deliberately loose: ordinary prose (tests/data/
sample_passage.txt: 0.18 one-syllable share, 1.0 units per eojeol) is far
from all of them. They flag; they do not change the score.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from leveler.text import tags
from leveler.text.lexicon.table import Resolved

MAX_EXCLUDED_SHARE = 0.25
MAX_FOREIGN_SHARE = 0.10  # foreign + hanja, of content tokens
MAX_ONE_SYLLABLE_SHARE = 0.40
MAX_UNITS_PER_EOJEOL = 1.8  # content units per eojeol; at least 1 by definition
EXCLUDED_KINDS = ("proper", "jamo", "number", "symbol")
KINDS = ("proper", "foreign", "hanja", "jamo", "number", "symbol", "punctuation")


@dataclass
class Validity:
    content_tokens: int
    word_tokens: int
    tokens_by_kind: dict[str, int]
    share_by_kind: dict[str, float | None]
    excluded_share: float | None
    partial_tokens: int
    one_syllable_share: float | None
    content_eojeols: int
    units_per_eojeol: float | None
    warnings: list[str] = field(default_factory=list)


def _share(n: int, d: int) -> float | None:
    return n / d if d else None


def _warnings(v: Validity) -> list[str]:
    out = []
    if v.content_tokens == 0:
        out.append("no content tokens: coverage is undefined")
        return out
    if v.excluded_share is not None and v.excluded_share > MAX_EXCLUDED_SHARE:
        out.append(f"{100 * v.excluded_share:.0f}% of word tokens are excluded from coverage")
    foreign = (v.tokens_by_kind["foreign"] + v.tokens_by_kind["hanja"]) / v.content_tokens
    if foreign > MAX_FOREIGN_SHARE:
        out.append(f"{100 * foreign:.0f}% of content tokens are foreign script or hanja")
    if v.one_syllable_share > MAX_ONE_SYLLABLE_SHARE:
        out.append(
            f"{100 * v.one_syllable_share:.0f}% of content tokens are one syllable "
            "(spaced-out syllables or gibberish split into short nouns?)"
        )
    if v.units_per_eojeol > MAX_UNITS_PER_EOJEOL:
        out.append(
            f"{v.units_per_eojeol:.2f} content units per eojeol "
            f"(more than {MAX_UNITS_PER_EOJEOL}: missing spaces, or words split into pieces?)"
        )
    return out


def check(resolved: list[Resolved]) -> Validity:
    kinds: Counter[str] = Counter()
    content = []
    for r in resolved:
        u = r.unit
        if u.category == tags.PROPER:
            kinds["proper"] += 1
        else:
            k = u.kind
            if k:
                kinds[k] += 1
        if u.category == tags.CONTENT:
            content.append(r)
    by_kind = {k: kinds.get(k, 0) for k in KINDS}
    excluded = sum(by_kind[k] for k in EXCLUDED_KINDS)
    word_tokens = len(content) + excluded
    eojeols = len({r.unit.word for r in content})
    v = Validity(
        content_tokens=len(content),
        word_tokens=word_tokens,
        tokens_by_kind=by_kind,
        share_by_kind={k: _share(n, word_tokens) for k, n in by_kind.items()},
        excluded_share=_share(excluded, word_tokens),
        partial_tokens=sum(r.match == "partial" for r in content),
        one_syllable_share=_share(sum(len(r.lemma) == 1 for r in content), len(content)),
        content_eojeols=eojeols,
        units_per_eojeol=_share(len(content), eojeols),
    )
    v.warnings = _warnings(v)
    return v
