"""The names list: proper nouns and invented terms that a text may use freely.

Kiwi guesses NNP for anything it does not recognise (웹툰, 레버리지, 뷁뛇), so
its tag cannot decide what is excluded from coverage. Instead the caller
passes an explicit list for the text being scored: a book's glossary terms
(`leveler.books.glossary`), or `--names FILE` for a one-off (one term per line,
`#` starts a comment). Only those terms are excluded:

- each term is matched as a whole surface string at the start of an eojeol *before* Kiwi
  runs (a name of several words too, longest first), and forced to one NNP token, so Kiwi
  cannot split an invented word into real ones (숨돌 -> 숨 + 돌, 잔향술 -> 잔 + 향 + 술)
  and every occurrence is treated the same way;
- a term in `after_digits` (an invented term, which may be a unit: 50박싱) may also start right
  after a digit; a name may not (5송이 is five bunches, not the character 송이);
- particles and endings may follow it in the same eojeol (숨돌을, 민지야). If
  anything else follows (철수세미 with 철수 listed), that occurrence is not
  the name and is analysed normally;
- a listed name followed by 하다/되다 (구글하다) is a predicate and counts as
  content.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from leveler.text.analyser import Unit

ZERO_WIDTH = re.compile("[​‌‍⁠﻿­]")


def normalise(text: str) -> str:
    """NFC (decomposed Hangul would otherwise not match anything) without
    zero-width characters (which would split words invisibly)."""
    return ZERO_WIDTH.sub("", unicodedata.normalize("NFC", text))


def term_of(unit: Unit) -> str:
    """The name or invented term a unit of the category `proper` is, without what is attached to it:
    a listed term is one morpheme of the analysis, its first."""
    return normalise(unit.morphs[0].form)


def parse(lines: Iterable[str]) -> frozenset[str]:
    out = set()
    for line in lines:
        term = normalise(line.split("#", 1)[0]).strip()
        if term:
            out.add(term)
    return frozenset(out)


def load(path: Path) -> frozenset[str]:
    return parse(Path(path).read_text(encoding="utf-8").splitlines())


# A term starts where no letter or digit comes before it; a term in `after_digits` also
# after a digit. ([^\W\d_] is a letter: a word character that is no digit or underscore.)
_NOT_AFTER_WORD = r"(?<!\w)"
_NOT_AFTER_LETTER = r"(?<![^\W\d_])"


def pattern(names: Iterable[str], after_digits: Iterable[str] = ()) -> re.Pattern | None:
    """Longest name first, only at the start of an eojeol: not after a letter or digit, or for
    the terms in `after_digits` not after a letter."""
    after_digits = frozenset(after_digits)
    terms = sorted(set(names), key=lambda t: (-len(t), t))
    if not terms:
        return None
    alternatives = (
        (_NOT_AFTER_LETTER if term in after_digits else _NOT_AFTER_WORD) + re.escape(term)
        for term in terms
    )
    return re.compile("|".join(alternatives))


def spans(line: str, pat: re.Pattern | None) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in pat.finditer(line)] if pat else []
