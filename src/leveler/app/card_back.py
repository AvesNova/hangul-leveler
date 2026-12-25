"""The meaning on the back of a card: the one the reader is about to meet in the book.

A card is shown before a reading: the next section, or, in a block from the menu, the rest of
the section being read. Its back shows what the reader's popup will show for the word when it
is met there: the meaning in context a model stored for that sentence (`rewrite/meanings.py`),
read by the popup's own rule (`rewritten.current_meanings`), as written. No model is called.

The coming uses of a word are its content units, by lemma (as cards are keyed), in the sections
of the book that are written and lie after the reading point, in reading order. The back shows
the stored meaning of the next coming use that has one. When a later coming use carries a
clearly different meaning (`clearly_different`), the first such meaning is shown after it, and
no more than that (`MEANINGS_IN_CONTEXT_SHOWN`): the card stays short, and what it says first
is always what the reader meets first.

When no coming use has a stored meaning (the word is not in the text ahead, or the section's
meanings are missing or were written for other units), the back shows the word's dictionary
meaning, as cards did before, and the record says so (`CardBack.source`, `CardBack.fallback`).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from leveler.app.reader import Reader, revision
from leveler.books.rewritten import MEANINGS_DIR, WORD_MEANINGS, current_meanings, meanings_file
from leveler.text import tags

SOURCE_MEANING_IN_CONTEXT = "meaning_in_context"
SOURCE_DICTIONARY = "dictionary"
# Why a back shows the dictionary meaning: the word has no use in the written text ahead, or it
# has uses there and none of them has a stored meaning.
FALLBACK_NO_COMING_USE = "no_coming_use"
FALLBACK_NO_STORED_MEANING = "no_stored_meaning"

# Meanings in context on one back: the next use's, and one that is clearly different from it.
MEANINGS_IN_CONTEXT_SHOWN = 2
MEANING_SEPARATOR = "; "  # as between the dictionary meanings of a card

# A bracketed note of a stored meaning: "open (one's eyes)", "run (a shop)".
_BRACKETED_NOTE = re.compile(r"\([^)]*\)")
_WORD = re.compile(r"[^\W\d_]+")
# Words of a short English meaning that say nothing of the sense ("one's" is read as one, s).
_SMALL_WORDS = frozenset(
    {"a", "an", "the", "to", "be", "of", "one", "s", "oneself", "something", "someone"}
)
# Two words are one word here when the first letters of one begin the other (berry and berries,
# walk and walked); fewer than `_SHORTEST_STEM` letters are the beginning of no other word.
_STEM_LETTERS = 4
_SHORTEST_STEM = 3


@dataclass(frozen=True)
class WordUse:
    """One content unit of a word in a section of the book."""

    chapter: int  # the section, as the reader numbers the book's chapters
    word_id: str  # the reader's id of the unit: "<paragraph>:<offset>"
    eojeol: int  # the page group it starts in: the unit of a reading position
    surface: str
    meaning: str | None  # its stored meaning in context; None when it has none


@dataclass(frozen=True)
class CardBack:
    """What the back of a card showed as the word's meaning, and where it came from: the
    `card_back` field of the card's `item_shown` line."""

    meaning: str  # the text shown
    source: str  # SOURCE_MEANING_IN_CONTEXT or SOURCE_DICTIONARY
    fallback: str | None  # with SOURCE_DICTIONARY: FALLBACK_NO_COMING_USE or _NO_STORED_MEANING
    uses: tuple[WordUse, ...]  # the coming uses whose meanings are shown, in the order shown
    # Where the coming uses were looked for: from this eojeol of this section up to the last
    # written section, and how many there were, with and without a stored meaning.
    first_section: int
    first_eojeol: int
    sections_written: int
    coming_uses: int
    coming_uses_without_stored_meaning: int

    def to_dict(self) -> dict:
        """The record as its log line holds it (lists, as it reads back from the line)."""
        return {**asdict(self), "uses": [asdict(use) for use in self.uses]}


def _stems(meaning: str) -> set[str]:
    """The first letters of the words of a stored meaning that carry its sense: those outside
    its bracketed notes, without the small words (all of its words when none is left)."""
    lowered = meaning.lower()
    words = _WORD.findall(_BRACKETED_NOTE.sub(" ", lowered)) or _WORD.findall(lowered)
    kept = [word for word in words if word not in _SMALL_WORDS] or words
    return {word[:_STEM_LETTERS] for word in kept}


def clearly_different(meaning: str, other: str) -> bool:
    """Whether two stored meanings of one word are different enough to show both: they share no
    word. Bracketed notes and small words do not count, and two words are the same when one
    begins with the other's first letters ("berry" and "berries", "walk" and "walked", "quick"
    and "quickly"). Code cannot tell a synonym from another sense: "big" and "large" are
    different here, and a card may then show both."""
    return not any(
        longer.startswith(shorter) and len(shorter) >= _SHORTEST_STEM
        for stem in _stems(meaning)
        for other_stem in _stems(other)
        for shorter, longer in [sorted((stem, other_stem), key=len)]
    )


def meanings_to_show(coming: Sequence[WordUse]) -> tuple[WordUse, ...]:
    """The coming uses whose meanings a back shows: the next one that has a stored meaning,
    then each later one whose meaning is clearly different from all of those before it, up to
    `MEANINGS_IN_CONTEXT_SHOWN`."""
    shown: list[WordUse] = []
    for use in coming:
        if len(shown) == MEANINGS_IN_CONTEXT_SHOWN:
            break
        if use.meaning is not None and all(
            clearly_different(use.meaning, earlier.meaning) for earlier in shown
        ):
            shown.append(use)
    return tuple(shown)


class CardBacks:
    """The backs of cards, through the reader's analysis of the sections ahead."""

    def __init__(self, reader: Reader) -> None:
        self.reader = reader
        # (book file, section) -> (what its uses were made from, lemma -> its uses there). A
        # card is shown often and a section is analysed slowly: the uses of a section are made
        # once for its text, its analysis and its stored meanings as they stand.
        self.sections: dict[tuple[Path, int], tuple[tuple, dict[str, tuple[WordUse, ...]]]] = {}

    def back(
        self,
        book_path: Path,
        word: str,
        dictionary_meaning: str,
        first_section: int,
        first_eojeol: int = 0,
    ) -> CardBack:
        """The back of the card of `word` shown before a reading of the book at `book_path`
        that starts at eojeol `first_eojeol` of section `first_section` (which need not be
        written yet). `dictionary_meaning`: what the back shows when no coming use has a
        stored meaning."""
        written = len(self.reader.chapters(book_path))
        coming = self.coming_uses(book_path, word, first_section, first_eojeol)
        shown = meanings_to_show(coming)
        without = sum(use.meaning is None for use in coming)
        searched = (first_section, first_eojeol, written, len(coming), without)
        if shown:
            meaning = MEANING_SEPARATOR.join(use.meaning for use in shown)
            return CardBack(meaning, SOURCE_MEANING_IN_CONTEXT, None, shown, *searched)
        fallback = FALLBACK_NO_STORED_MEANING if coming else FALLBACK_NO_COMING_USE
        return CardBack(dictionary_meaning, SOURCE_DICTIONARY, fallback, (), *searched)

    def coming_uses(
        self, book_path: Path, word: str, first_section: int, first_eojeol: int = 0
    ) -> list[WordUse]:
        """The uses of `word` in reading order from eojeol `first_eojeol` of section
        `first_section` to the end of the written text."""
        coming: list[WordUse] = []
        for chapter in range(max(first_section, 0), len(self.reader.chapters(book_path))):
            start = first_eojeol if chapter == first_section else 0
            uses = self.section_uses(book_path, chapter).get(word, ())
            coming.extend(use for use in uses if use.eojeol >= start)
        return coming

    def section_uses(self, book_path: Path, chapter: int) -> dict[str, tuple[WordUse, ...]]:
        """lemma -> the content units with that lemma in section `chapter`, in reading order,
        each with its stored meaning in context where the popup would show one."""
        reader = self.reader
        title, body = reader.chapters(book_path)[chapter]
        stored_file = meanings_file(book_path.parent / MEANINGS_DIR, chapter, WORD_MEANINGS)
        made_from = (
            title,
            body,
            reader.stamped_glossary(book_path)[1],
            revision(reader.settings.lexicon),
            revision(stored_file),
        )
        kept = self.sections.get((book_path, chapter))
        if kept is not None and kept[0] == made_from:
            return kept[1]
        analysed = reader.rendered_chapter(book_path.parent.name, chapter)
        layout = analysed["layout"]
        units = {}  # word id -> (lemma, written form), as `current_meanings` compares them
        for word_id, unit in analysed["units"].items():
            if unit.kind == tags.KIND_CONTENT:
                place = layout.word_places[word_id]
                surface = layout.paragraph_texts[place.paragraph][place.start : place.end]
                units[word_id] = (unit.resolved.lemma, surface)
        stored = current_meanings(book_path, chapter, analysed["version"], WORD_MEANINGS, units)
        eojeol_of = layout.group_of
        found: dict[str, list[WordUse]] = {}
        for word_id, (lemma, surface) in units.items():
            meaning = stored[word_id]["meaning"] if word_id in stored else None
            use = WordUse(chapter, word_id, eojeol_of[word_id], surface, meaning)
            found.setdefault(lemma, []).append(use)
        uses = {lemma: tuple(of_lemma) for lemma, of_lemma in found.items()}
        self.sections[book_path, chapter] = (made_from, uses)
        return uses
