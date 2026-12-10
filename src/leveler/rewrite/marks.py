"""Support marks the rewriter writes into its text.

  {잠옷}        a Korean cue at this use of the word: the sentence explains it ("{잠옷}, 그러니까
                잘 때 입는 옷을 입은 채로"). The braces are removed before the text is published.
  가운(gown)    an inline English gloss of the word written just before the brackets; it stays
                in the published text (the reader can style it).

Scoring (difficulty.py): a cued occurrence counts at `CUE_TAP_SHARE` of its tap chance, a
provisional guess until taps on cued words can be fitted; a glossed occurrence is not counted,
and neither is the English inside the brackets.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from leveler.books.rewritten import english_gloss_spans

CUE = "cue"
GLOSS = "gloss"
GLOSS_TEXT = "gloss_text"  # the bracketed English itself
CUE_TAP_SHARE = 0.5

_CUE = re.compile(r"\{([^{}\n]+)\}")


@dataclass(frozen=True)
class Support:
    kind: str  # cue | gloss | gloss_text
    start: int  # character span in the published (plain) paragraph
    end: int
    english: str | None = None


def read_marks(paragraph: str) -> tuple[str, list[Support]]:
    """The published paragraph (cue braces removed) and the spans of its support marks."""
    pieces = []
    supports = []
    cursor = 0
    length = 0
    for match in _CUE.finditer(paragraph):
        before = paragraph[cursor : match.start()]
        pieces.append(before)
        length += len(before)
        word = match.group(1)
        supports.append(Support(CUE, length, length + len(word)))
        pieces.append(word)
        length += len(word)
        cursor = match.end()
    pieces.append(paragraph[cursor:])
    plain = "".join(pieces)
    for start, end in english_gloss_spans(plain):
        word_start = start
        while word_start > 0 and not plain[word_start - 1].isspace():
            word_start -= 1
        supports.append(Support(GLOSS, word_start, start, plain[start + 1 : end - 1]))
        supports.append(Support(GLOSS_TEXT, start, end))
    return plain, sorted(supports, key=lambda support: support.start)


def published(paragraph: str) -> str:
    return read_marks(paragraph)[0]


def support_at(supports: list[Support], offset: int) -> Support | None:
    return next((s for s in supports if s.start <= offset < s.end), None)
