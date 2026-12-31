"""KRDict's breakdown of a word: for the card's "Definitions" and "Examples" sections (`lookup`) and
for the fronts and backs of cards (`entries`, with every phrase; `app/word_fronts.py`).

Two tables of the private repository (`glosses/`) are read: `krdict_glosses.csv` (one row per
sense: lemma, pos, homonym, sense, equivalent, definition, ..., krdict_id) and
`krdict_phrases.csv` (one row per short Korean example phrase: krdict_id, lemma, homonym, pos,
..., sense, equivalent, phrase). Both are loaded on the first lookup and kept in memory, indexed
by lemma. An entry is one krdict_id (homonym 0 means the spelling has only one entry); a
phrase belongs to the sense with its krdict_id and sense number. A phrase whose sense has no
row in the gloss table (KRDict gave the sense no English equivalent) is shown under a sense of
its own, with no definition, so that no phrase is lost. A row with an empty phrase is an error.
"""

from __future__ import annotations

import csv
import threading
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

GLOSSES_FILE = "glosses/krdict_glosses.csv"
PHRASES_FILE = "glosses/krdict_phrases.csv"
MAX_PHRASES_PER_SENSE = 6  # a word with dozens of phrases stays readable

GLOSS_COLUMNS = ("lemma", "pos", "homonym", "sense", "equivalent", "definition", "krdict_id")
PHRASE_COLUMNS = ("krdict_id", "lemma", "homonym", "pos", "sense", "equivalent", "phrase")


class DictionaryError(ValueError):
    """A dictionary table is missing or has a row that cannot be read."""


@dataclass
class DictionarySense:
    number: int
    equivalent: str
    definition: str
    phrases: list[str] = field(default_factory=list)


@dataclass
class EntrySenses:
    krdict_id: str
    pos: str
    homonym: int | None  # None: the spelling has only this entry
    senses: dict[int, DictionarySense] = field(default_factory=dict)

    def in_order(self) -> list[DictionarySense]:
        return sorted(self.senses.values(), key=lambda sense: sense.number)


def _read_rows(path: Path, columns: tuple[str, ...]):
    """The rows of a table as (line number, row); raises DictionaryError for a missing file,
    a missing column or a row with a missing cell."""
    try:
        file = open(path, encoding="utf-8", newline="")  # noqa: SIM115 (a generator closes it)
    except OSError as error:
        raise DictionaryError(f"dictionary table {path} cannot be read: {error}") from error
    with file:
        reader = csv.DictReader(file)
        missing = [column for column in columns if column not in (reader.fieldnames or [])]
        if missing:
            raise DictionaryError(f"dictionary table {path} has no column {', '.join(missing)}")
        for row in reader:
            if any(row[column] is None for column in columns):
                raise DictionaryError(f"dictionary table {path} line {reader.line_num}: short row")
            yield reader.line_num, row


def _number(path: Path, line: int, row: dict, column: str) -> int:
    try:
        return int(row[column])
    except ValueError as error:
        raise DictionaryError(
            f"dictionary table {path} line {line}: {column} {row[column]!r} is not a number"
        ) from error


def _entry_of(entries: dict[str, EntrySenses], row: dict, homonym: int) -> EntrySenses:
    return entries.setdefault(
        row["krdict_id"], EntrySenses(row["krdict_id"], row["pos"], homonym or None)
    )


class Dictionary:
    """KRDict's entries, senses and example phrases of a lemma, read from `private_repo` on the
    first lookup (not at startup)."""

    def __init__(self, private_repo: Path) -> None:
        self.glosses_path = private_repo / GLOSSES_FILE
        self.phrases_path = private_repo / PHRASES_FILE
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, EntrySenses]] | None = (
            None  # lemma -> krdict_id -> entry
        )

    def lookup(self, lemma: str) -> list[dict]:
        """The breakdown of `lemma`: a list of entries
        `{krdict_id, pos, homonym, senses: [{sense, equivalent, definition, phrases}]}` by
        homonym number, each sense with at most MAX_PHRASES_PER_SENSE phrases. Empty for a lemma
        KRDict does not have. Raises DictionaryError if a table cannot be read."""
        return [
            {
                "krdict_id": entry.krdict_id,
                "pos": entry.pos,
                "homonym": entry.homonym,
                "senses": [
                    {
                        "sense": sense.number,
                        "equivalent": sense.equivalent,
                        "definition": sense.definition,
                        "phrases": sense.phrases[:MAX_PHRASES_PER_SENSE],
                    }
                    for sense in entry.in_order()
                ],
            }
            for entry in sorted(self.entries(lemma).values(), key=lambda entry: entry.homonym or 0)
        ]

    def entries(self, lemma: str) -> Mapping[str, EntrySenses]:
        """The entries of `lemma` by krdict_id, with all their phrases; empty for a lemma KRDict
        does not have. Raises DictionaryError if a table cannot be read."""
        with self._lock:
            if self._entries is None:
                self._entries = self._load()
        return self._entries.get(lemma, {})

    def _load(self) -> dict[str, dict[str, EntrySenses]]:
        by_lemma: dict[str, dict[str, EntrySenses]] = defaultdict(dict)
        for line, row in _read_rows(self.glosses_path, GLOSS_COLUMNS):
            homonym = _number(self.glosses_path, line, row, "homonym")
            number = _number(self.glosses_path, line, row, "sense")
            entry = _entry_of(by_lemma[row["lemma"]], row, homonym)
            entry.senses[number] = DictionarySense(number, row["equivalent"], row["definition"])
        for line, row in _read_rows(self.phrases_path, PHRASE_COLUMNS):
            if not row["phrase"].strip():
                raise DictionaryError(
                    f"dictionary table {self.phrases_path} line {line}: empty phrase "
                    f"(entry {row['krdict_id']})"
                )
            homonym = _number(self.phrases_path, line, row, "homonym")
            number = _number(self.phrases_path, line, row, "sense")
            entry = _entry_of(by_lemma[row["lemma"]], row, homonym)
            sense = entry.senses.setdefault(number, DictionarySense(number, row["equivalent"], ""))
            sense.phrases.append(row["phrase"])
        return dict(by_lemma)
