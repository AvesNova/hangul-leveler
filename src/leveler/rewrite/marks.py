"""Inline English glosses in a paragraph: 가운(gown), the English of the word just before the
brackets.

Rewrites no longer use them (they drew the eye and were spent on words that came back); one in a
rewrite is a problem to repair (difficulty.py). Earlier rewrites keep theirs. A glossed word
counts its full tap chance and the English inside the brackets is not counted.
"""

from __future__ import annotations

from dataclasses import dataclass

from leveler.books.rewritten import english_gloss_spans, glossed_word_spans

GLOSS = "gloss"
GLOSS_TEXT = "gloss_text"  # the bracketed English itself


@dataclass(frozen=True)
class Support:
    kind: str  # gloss | gloss_text
    start: int  # character span in the paragraph
    end: int
    english: str | None = None


def read_marks(paragraph: str) -> list[Support]:
    """The spans of the paragraph's glossed words and of their English, in order."""
    supports = []
    for (word_start, word_end), (start, end) in zip(
        glossed_word_spans(paragraph), english_gloss_spans(paragraph), strict=True
    ):
        supports.append(Support(GLOSS, word_start, word_end, paragraph[start + 1 : end - 1]))
        supports.append(Support(GLOSS_TEXT, start, end))
    return supports


def support_at(supports: list[Support], offset: int) -> Support | None:
    return next((s for s in supports if s.start <= offset < s.end), None)
