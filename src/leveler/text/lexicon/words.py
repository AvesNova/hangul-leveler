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
and as an adverb is two entries. Which entries are one word is decided by the language's own
standard dictionary, which gives one numbered headword to a word in all its word classes and
separate numbers to unrelated words of one spelling: entries of one spelling are one distinct
word exactly when they sit under the same headword there. Related meanings are therefore one
word even where another language has two words for them.

That is data, not code: a table gives each entry id the key of its headword, and nothing here
knows how it was made, what language the words are of or what language explains them. Another
language brings its own dictionary and its own table. The table must place every entry; an entry
with an empty key (no headword was found for it) is a word of its own. It never puts two entries
of one word class under one key: those are always distinct words. For Korean it is made by
`headword_mapping.py`.

Which entries form a word is worked out when the tables are loaded, never stored: a stored
identity names an entry, and `canonical` gives the identity of the word that entry belongs to
now.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from leveler.paths import FileSignature, file_signature
from leveler.text.lexicon.glosses import parts
from leveler.text.lexicon.krdict import (
    HEADWORD_KEY_COLUMN,
    KRDICT_FILE,
    LEVEL_ORDER,
    STANDARD_HEADWORDS_FILE,
    WORD_CLASSES,
)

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
    # The key of its headword in the language's standard dictionary; "" when it has none there.
    headword_key: str = ""

    @property
    def identity(self) -> str:
        return f"{DICTIONARY}{_SEPARATOR}{self.entry_id}"


def most_basic(entries: Iterable[DictionaryEntry]) -> DictionaryEntry:
    """The entry with the lowest learner level, then the first in the dictionary."""
    return min(entries, key=lambda e: (LEVEL_ORDER.index(e.level), e.homonym, e.entry_id))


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
    def most_basic_entry(self) -> DictionaryEntry:
        """The entry the word's class and level are both taken from."""
        return most_basic(self.entries)

    @property
    def equivalents(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(e for entry in self.entries for e in entry.equivalents))

    def gloss(self, limit: int = GLOSS_EQUIVALENTS) -> str:
        """A few equivalents, enough to tell the word from the others of its spelling."""
        return "; ".join(self.equivalents[:limit])


def distinct_words(entries: Iterable[DictionaryEntry]) -> tuple[DistinctWord, ...]:
    """The entries of one spelling grouped into its distinct words, by first homonym number:
    those with the same headword key are one word, one without a key is a word of its own.
    Raises ValueError when two entries of one word class have the same key."""
    groups: dict[str, list[DictionaryEntry]] = {}
    for entry in sorted(entries, key=lambda entry: (entry.homonym, entry.entry_id)):
        group = groups.setdefault(entry.headword_key or entry.identity, [])
        for other in group:
            if other.word_class == entry.word_class:
                raise ValueError(
                    f"{other.identity} and {entry.identity} are two {entry.word_class} entries of "
                    f"{entry.headword!r} under one headword, {entry.headword_key}"
                )
        group.append(entry)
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
        built once per revision of its files and shared. Raises FileNotFoundError when the
        dictionary is there without its table of headwords."""
        path, headwords = data_dir / KRDICT_FILE, data_dir / STANDARD_HEADWORDS_FILE
        if not path.exists():
            return cls()
        if not headwords.exists():
            raise FileNotFoundError(
                f"{headwords} is missing: it says which entries of {path.name} are one word "
                "(build it with `leveler lexicon headwords`)"
            )
        return _index_of_revision(path, headwords, file_signature(path), file_signature(headwords))

    def words(self, headword: str) -> tuple[DistinctWord, ...]:
        return self.by_headword.get(headword, ())

    def is_shared(self, spelling: str) -> bool:
        """Whether several distinct words have this spelling, so that it names none of them."""
        return len(self.words(spelling)) > 1

    def candidates(
        self, headword: str, word_class: str, dictionary_classes: Iterable[str] = ()
    ) -> tuple[DistinctWord, ...]:
        """The distinct words a form with this dictionary form can be, as far as its word
        class tells: those used in one of `dictionary_classes` (the analyser's exact word
        class in the dictionary's terms) when any is, else those of the coarse `word_class`,
        else every word of the headword (the analyser and the dictionary disagree on the
        class)."""
        fitting = self._fitting_entries(headword, word_class, dictionary_classes)
        return tuple(
            word for word in self.words(headword) if any(entry in fitting for entry in word.entries)
        )

    def _fitting_entries(
        self, headword: str, word_class: str, dictionary_classes: Iterable[str]
    ) -> list[DictionaryEntry]:
        """The entries `candidates` narrows a headword's words by."""
        entries = [entry for word in self.words(headword) for entry in word.entries]
        exact = frozenset(dictionary_classes)
        return (
            [entry for entry in entries if entry.word_class in exact]
            or [entry for entry in entries if WORD_CLASSES[entry.word_class] == word_class]
            or entries
        )

    def default(
        self, headword: str, word_class: str, dictionary_classes: Iterable[str] = ()
    ) -> str:
        """The identity code alone gives a form: the word of the most basic entry it can be
        (the lowest learner level, then the first in the dictionary, among the entries of the
        word class as `candidates` narrows them); `spelled` when the dictionary has no such
        headword. The entry is chosen, not the word, so the other entries of a word, in other
        classes, never decide. Text nobody reads is scored with this; in text that is read a
        model checks it (the per-word record, `books/word_record.py`)."""
        fitting = self._fitting_entries(headword, word_class, dictionary_classes)
        if not fitting:
            return spelled(headword)
        return self.canonical(most_basic(fitting).identity)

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
        identity of its distinct word (a table rebuilt since has joined its entry to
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


def _headword_rows(path: Path) -> dict[str, dict]:
    """Entry id -> its row in the table of headwords at `path`."""
    rows: dict[str, dict] = {}
    with open(path, encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        needed = ("krdict_id", "lemma", HEADWORD_KEY_COLUMN)
        if missing := [name for name in needed if name not in (reader.fieldnames or ())]:
            raise ValueError(
                f"{path} has no column {', '.join(missing)} "
                "(build it again with `leveler lexicon headwords`)"
            )
        for row in reader:
            if row["krdict_id"] in rows:
                raise ValueError(f"{path}: entry {row['krdict_id']} has two rows")
            if row[HEADWORD_KEY_COLUMN] is None:
                raise ValueError(f"{path}: the row of entry {row['krdict_id']} is cut short")
            rows[row["krdict_id"]] = row
    return rows


@lru_cache(maxsize=1)
def _index_of_revision(
    path: Path, headwords: Path, _signature: FileSignature, _headwords_signature: FileSignature
) -> WordIndex:
    by_id: dict[str, dict] = {}
    with open(path, encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["pos"] not in WORD_CLASSES:
                continue
            # the first row of an entry is its first sense: its definition describes the entry
            entry = by_id.setdefault(row["krdict_id"], {"row": row, "equivalents": {}})
            for part in parts(row["equivalent"]):
                entry["equivalents"].setdefault(part)
    placed = _headword_rows(headwords)
    if placed.keys() != by_id.keys():
        raise ValueError(
            f"{headwords.name} is not of this {path.name}: {len(by_id.keys() - placed.keys())} "
            f"entries have no row and {len(placed.keys() - by_id.keys())} rows have no entry "
            "(build it again with `leveler lexicon headwords`)"
        )
    for entry_id, found in by_id.items():
        if placed[entry_id]["lemma"] != found["row"]["lemma"]:
            raise ValueError(
                f"{headwords.name} is not of this {path.name}: entry {entry_id} is "
                f"{placed[entry_id]['lemma']!r} there and {found['row']['lemma']!r} here "
                "(build it again with `leveler lexicon headwords`)"
            )
    return WordIndex.from_entries(
        DictionaryEntry(
            entry_id,
            found["row"]["lemma"],
            found["row"]["pos"],
            int(found["row"]["homonym"] or 0),
            found["row"]["level"] if found["row"]["level"] in LEVEL_ORDER else LEVEL_ORDER[-1],
            tuple(found["equivalents"]),
            found["row"]["definition"],
            placed[entry_id][HEADWORD_KEY_COLUMN],
        )
        for entry_id, found in by_id.items()
    )
