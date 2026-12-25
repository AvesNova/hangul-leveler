"""The distinct words of the dictionary: what the learner model tracks and a card teaches.

Two words that share a spelling are two distinct words (the dictionary lists them as homonyms:
"eye" and "snow" under one headword); the senses, uses and forms of one word are one distinct
word. A distinct word is named by an *identity*, a string every consumer treats as opaque:

    "<dictionary>:<entry id>"   a word the dictionary has: the dictionary's own permanent id of
                                the word's first entry ("krdict:72704")
    "spelled:<form>"            a word no dictionary entry explains: its dictionary form as
                                written; one word per spelling

The identity is made of the dictionary's own entry id, so it survives a rebuild of our tables
from a newer copy of the dictionary, and it says nothing about the language: any dictionary
with entry ids gives identities the same way.

Entries and words. The dictionary makes one entry per word class, so one word used as a noun
and as an adverb is two entries. Entries of one headword are one distinct word when they
differ in word class and share an equivalent word in the explaining language (noun "today" and
adverb "today"), and an auxiliary entry belongs to the headword's main verb or adjective when
there is exactly one. Entries of the same word class are always distinct words. Which entries
form a word is worked out when the table is loaded, never stored: a stored identity names an
entry, and `canonical` gives the identity of the word that entry belongs to now.

A known tie to the explaining language: "share an equivalent word" compares the dictionary's
equivalents in that language, so a dictionary explained in another language could join or
split a few cross-class entries differently. The dictionary's own tables offer one
language-independent signal for part of this, the origin (the Chinese characters or the foreign
word a headword comes from: two entries with the same origin are one word); our tables hold it
per headword only, not per entry, and native words have none, so it cannot replace the
equivalents today. Identities are unaffected either way: each names an entry.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from leveler.paths import FileSignature, file_signature
from leveler.text import tags
from leveler.text.lexicon.glosses import content_words, parts
from leveler.text.lexicon.krdict import AUXILIARY_CLASSES, KRDICT_FILE, LEVEL_ORDER, WORD_CLASSES

DICTIONARY = "krdict"  # the dictionary whose entry ids name the words
SPELLED = "spelled"
_SEPARATOR = ":"
GLOSS_EQUIVALENTS = 3  # equivalents of a word shown to tell it from the others of its spelling


class UnknownWord(KeyError):
    """An identity names a dictionary entry the loaded dictionary does not have."""


class StaleIdentity(ValueError):
    """A stored identity names an entry that is no longer the first of its distinct word."""


def spelled(form: str) -> str:
    """The identity of a word no dictionary entry explains."""
    return f"{SPELLED}{_SEPARATOR}{form}"


def is_spelled(identity: str) -> bool:
    return identity.startswith(SPELLED + _SEPARATOR)


@dataclass(frozen=True)
class DictionaryEntry:
    """One entry of the dictionary: a headword in one word class."""

    entry_id: str  # the dictionary's own id of the entry
    headword: str
    word_class: str  # as the dictionary names it
    homonym: int  # the dictionary's number of the entry among those of its headword
    level: str  # the dictionary's learner level, one of `LEVEL_ORDER`
    equivalents: tuple[str, ...]  # in the explaining language, in sense order, each once
    definition: str = ""  # of its first sense, in the explaining language

    @property
    def identity(self) -> str:
        return f"{DICTIONARY}{_SEPARATOR}{self.entry_id}"


@dataclass(frozen=True)
class DistinctWord:
    """One distinct word: one or more entries of a headword (see the module docstring)."""

    entries: tuple[DictionaryEntry, ...]  # by homonym number

    @property
    def identity(self) -> str:
        return self.entries[0].identity

    @property
    def headword(self) -> str:
        return self.entries[0].headword

    @property
    def word_classes(self) -> frozenset[str]:
        """The coarse word classes (`tags.NOUN` ...) the word is used in."""
        return frozenset(WORD_CLASSES[entry.word_class] for entry in self.entries)

    @property
    def dictionary_classes(self) -> frozenset[str]:
        return frozenset(entry.word_class for entry in self.entries)

    @property
    def level(self) -> str:
        """The most basic learner level among its entries."""
        return min((entry.level for entry in self.entries), key=LEVEL_ORDER.index)

    @property
    def equivalents(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(e for entry in self.entries for e in entry.equivalents))

    @property
    def definition(self) -> str:
        """The definition of the first sense of its first entry."""
        return self.entries[0].definition

    def gloss(self, limit: int = GLOSS_EQUIVALENTS) -> str:
        """A few equivalents, enough to tell the word from the others of its spelling."""
        return "; ".join(self.equivalents[:limit])


def _same_word(first: DictionaryEntry, second: DictionaryEntry) -> bool:
    """Two entries of one headword in different word classes that share an equivalent word."""
    if first.word_class == second.word_class:
        return False
    words = [set().union(*map(content_words, entry.equivalents)) for entry in (first, second)]
    return bool(words[0] & words[1])


def distinct_words(entries: Iterable[DictionaryEntry]) -> tuple[DistinctWord, ...]:
    """The entries of one headword grouped into its distinct words, by first homonym number."""
    ordered = sorted(entries, key=lambda entry: (entry.homonym, entry.entry_id))
    group_of = {entry.entry_id: index for index, entry in enumerate(ordered)}

    def join(first: DictionaryEntry, second: DictionaryEntry) -> None:
        old, new = group_of[second.entry_id], group_of[first.entry_id]
        for entry_id, group in group_of.items():
            if group == old:
                group_of[entry_id] = new

    for index, first in enumerate(ordered):
        for second in ordered[index + 1 :]:
            if _same_word(first, second):
                join(first, second)
    main = [
        entry
        for entry in ordered
        if WORD_CLASSES[entry.word_class] == tags.PRED and entry.word_class not in AUXILIARY_CLASSES
    ]
    if len({group_of[entry.entry_id] for entry in main}) == 1:
        for entry in ordered:
            if entry.word_class in AUXILIARY_CLASSES:
                join(main[0], entry)
    groups: dict[int, list[DictionaryEntry]] = {}
    for entry in ordered:
        groups.setdefault(group_of[entry.entry_id], []).append(entry)
    return tuple(DistinctWord(tuple(group)) for group in groups.values())


@dataclass
class WordIndex:
    """Every distinct word of the dictionary, by headword and by identity. Empty without a
    dictionary: every word is then `spelled`."""

    by_headword: dict[str, tuple[DistinctWord, ...]] = field(default_factory=dict)
    word_of_entry: dict[str, DistinctWord] = field(default_factory=dict)  # entry identity -> word

    @classmethod
    def from_entries(cls, entries: Iterable[DictionaryEntry]) -> WordIndex:
        by_headword: dict[str, list[DictionaryEntry]] = {}
        for entry in entries:
            by_headword.setdefault(entry.headword, []).append(entry)
        index = cls()
        for headword, of_headword in by_headword.items():
            words = distinct_words(of_headword)
            index.by_headword[headword] = words
            for word in words:
                for entry in word.entries:
                    index.word_of_entry[entry.identity] = word
        return index

    @classmethod
    def load(cls, data_dir: Path) -> WordIndex:
        """The index of the dictionary table under `data_dir` (empty when there is none),
        built once per revision of the file and shared."""
        path = data_dir / KRDICT_FILE
        return _index_of_revision(path, file_signature(path)) if path.exists() else cls()

    def words(self, headword: str) -> tuple[DistinctWord, ...]:
        return self.by_headword.get(headword, ())

    def candidates(
        self, headword: str, word_class: str, dictionary_classes: Iterable[str] = ()
    ) -> tuple[DistinctWord, ...]:
        """The distinct words a form with this dictionary form can be, as far as its word
        class tells: those used in one of `dictionary_classes` (the analyser's exact word
        class in the dictionary's terms) when any is, else those of the coarse `word_class`,
        else every word of the headword (the analyser and the dictionary disagree on the
        class)."""
        words = self.words(headword)
        exact = frozenset(dictionary_classes)
        narrowed = [word for word in words if word.dictionary_classes & exact]
        if narrowed:
            return tuple(narrowed)
        return tuple(word for word in words if word_class in word.word_classes) or words

    def default(
        self, headword: str, word_class: str, dictionary_classes: Iterable[str] = ()
    ) -> str:
        """The identity code alone gives a form: of its `candidates`, the word of the most
        basic learner level, then the first in the dictionary; `spelled` when the dictionary
        has no such headword. Text nobody reads is scored with this; in text that is read a
        model checks it (the per-word record, `books/word_record.py`)."""
        found = self.candidates(headword, word_class, dictionary_classes)
        if not found:
            return spelled(headword)
        return min(found, key=lambda word: LEVEL_ORDER.index(word.level)).identity

    def canonical(self, identity: str) -> str:
        """The identity of the distinct word a stored identity names today: the word its
        entry belongs to. A `spelled` identity is its own. Raises `UnknownWord` for an entry
        the dictionary does not have."""
        if is_spelled(identity):
            return identity
        word = self.word_of_entry.get(identity)
        if word is None:
            raise UnknownWord(identity)
        return word.identity

    def require_canonical(self, identities: Iterable[str], where: str) -> None:
        """Raise `StaleIdentity` when one of `identities`, stored in `where`, is no longer the
        identity of its distinct word (a dictionary rebuilt since has joined its entry to
        another word), and `UnknownWord` for an entry the dictionary no longer has. For stored
        identities that are compared as written with the words of a text (card words): such a
        one would silently never meet its word again, so the data must be converted first."""
        stale = sorted(identity for identity in identities if self.canonical(identity) != identity)
        if stale:
            raise StaleIdentity(
                f"{len(stale)} identities in {where} name an entry that now belongs to another "
                f"word (first: {stale[0]} is {self.canonical(stale[0])}): convert the stored "
                "data to the dictionary as it is now"
            )

    def word(self, identity: str) -> DistinctWord | None:
        """The distinct word of a dictionary identity; None for a `spelled` one."""
        if is_spelled(identity):
            return None
        word = self.word_of_entry.get(identity)
        if word is None:
            raise UnknownWord(identity)
        return word

    def headword(self, identity: str) -> str:
        """The dictionary form of the word an identity names."""
        word = self.word(identity)
        return identity.split(_SEPARATOR, 1)[1] if word is None else word.headword


@lru_cache(maxsize=1)
def _index_of_revision(path: Path, _signature: FileSignature) -> WordIndex:
    by_id: dict[str, dict] = {}
    with open(path, encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["pos"] not in WORD_CLASSES:
                continue
            # the first row of an entry is its first sense: its definition describes the entry
            entry = by_id.setdefault(row["krdict_id"], {"row": row, "equivalents": {}})
            for part in parts(row["equivalent"]):
                entry["equivalents"].setdefault(part)
    return WordIndex.from_entries(
        DictionaryEntry(
            entry_id,
            found["row"]["lemma"],
            found["row"]["pos"],
            int(found["row"]["homonym"] or 0),
            found["row"]["level"] if found["row"]["level"] in LEVEL_ORDER else LEVEL_ORDER[-1],
            tuple(found["equivalents"]),
            found["row"]["definition"],
        )
        for entry_id, found in by_id.items()
    )
