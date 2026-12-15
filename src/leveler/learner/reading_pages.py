"""The text a reader page was cut from, with the character span of every word occurrence.

A chapter is a list of paragraphs, each analysed whole. The reader paginates it in groups: runs
of non-whitespace characters of a paragraph. A page is a run of consecutive groups. Its context
is every paragraph the page touches, in full, joined with a blank line (PARAGRAPH_SEPARATOR). A
chapter's paragraphs are split at blank lines, so a paragraph never contains one (it may contain
a single line break).
The window is the visible part of the context, from the page's first group to its last. All
offsets count Python characters.
"""

from __future__ import annotations

from typing import NamedTuple

PARAGRAPH_SEPARATOR = "\n\n"


class WordPlace(NamedTuple):
    """Where one word occurrence lies: its paragraph and character span within it."""

    paragraph: int
    start: int
    end: int


class PageGroup(NamedTuple):
    """One paginated group: its paragraph, character range within it, and the words it starts."""

    paragraph: int
    start: int
    end: int
    words: tuple[str, ...]


class ChapterLayout(NamedTuple):
    """What pagination and page snapshots need from an analysed chapter."""

    paragraph_texts: list[str]
    groups: list[PageGroup]
    word_places: dict[str, WordPlace]

    @property
    def group_of(self) -> dict[str, int]:
        """word id -> the index of the page group it starts in."""
        return {word: index for index, group in enumerate(self.groups) for word in group.words}


class PageSnapshot(NamedTuple):
    context_text: str
    page_window: tuple[int, int]
    spans: dict[str, tuple[int, int]]
    surfaces: dict[str, str]


def paragraph_starts(paragraph_texts: list[str], first: int, last: int) -> dict[int, int]:
    """Offset of each paragraph `first` to `last` inside the context joining them."""
    starts = {}
    offset = 0
    for number in range(first, last + 1):
        starts[number] = offset
        offset += len(paragraph_texts[number]) + len(PARAGRAPH_SEPARATOR)
    return starts


def page_snapshot(layout: ChapterLayout, start: int, end: int) -> PageSnapshot:
    """The context, window and word spans of the page showing groups `start` up to `end`."""
    first, last = layout.groups[start], layout.groups[end - 1]
    starts = paragraph_starts(layout.paragraph_texts, first.paragraph, last.paragraph)
    context_text = PARAGRAPH_SEPARATOR.join(
        layout.paragraph_texts[first.paragraph : last.paragraph + 1]
    )
    spans = {}
    surfaces = {}
    for group in layout.groups[start:end]:
        for word in group.words:
            place = layout.word_places[word]
            offset = starts[place.paragraph]
            spans[word] = (offset + place.start, offset + place.end)
            surfaces[word] = context_text[spans[word][0] : spans[word][1]]
    window = (starts[first.paragraph] + first.start, starts[last.paragraph] + last.end)
    return PageSnapshot(context_text, window, spans, surfaces)
