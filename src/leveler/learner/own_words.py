"""A book's own words: its names and invented words (and the other forms its term list gives them),
as words of the strength model.

An own word is a place the reader's analysis tags as a name (`tags.KIND_NAME`). Its identity names
its book and its term as listed:

    "own:<slug of the source book>:<term>"

so it is no word of the dictionary and no other book's word. A retold book and its source are one
book; another form of a name (an alias) is a word of its own. Its only lexical feature is its
category, whether the reader had read the book before (books/read_before.py), one number each
(`features.LexicalDesign`). Everything else is as for any other word: evidence, strength, the
repeat count and the lasting count.

Own words are in the evidence and in every reading forecast, and nowhere else: they are never a
card, a study item or a quiz item, and no count or list of words known holds them. The reader's
units keep `Resolved.word` empty for a name; whoever forecasts or books evidence reads each unit
`as_read`, whoever wants the words of the dictionary takes the content units alone.
"""

from __future__ import annotations

from dataclasses import replace

from leveler.books.rewritten import source_book
from leveler.text.lexicon.table import Resolved
from leveler.text.names import term_of
from leveler.text.tags import KIND_CONTENT, KIND_NAME

# The kinds of the units whose opening is forecast and is evidence, when a page is read.
FORECAST_KINDS = (KIND_CONTENT, KIND_NAME)
_MARK = "own"
_SEPARATOR = ":"


def own_word(book: str, term: str) -> str:
    """The identity of the own word `term` of `book` (a source book or its retelling)."""
    return _SEPARATOR.join((_MARK, source_book(book), term))


def is_own(word: str) -> bool:
    return word.startswith(_MARK + _SEPARATOR)


def book_of(word: str) -> str:
    """The source book of an own word."""
    return word.split(_SEPARATOR, 2)[1]


def as_read(resolved: Resolved, kind: str, book: str) -> Resolved | None:
    """A unit of a text of `book` as the strength model reads it: a content unit as it is, a name
    as the book's own word, None for any other (grammar, a title), which is not forecast. `kind`:
    the unit's tappable kind."""
    if kind == KIND_CONTENT:
        return resolved
    if kind != KIND_NAME:
        return None
    return replace(resolved, word=own_word(book, term_of(resolved.unit)))
