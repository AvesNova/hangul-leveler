"""The per-word record of a section of text the reader reads: one entry per tappable position,
saying what stands there, which distinct word it is and what it means here.

The record is written once, when a section's text becomes ready to read (`rewrite/meanings.py`
writes it, for a retold section and for a section read as the book has it alike), and is then
what everything reads: the page and its popups, the learner's evidence and the cards. The
analyser runs when the record is made, never again for that text, so a later change of the
analysis, the dictionary tables or the prompts does not change what a read position was. Only
the development command `leveler rewrite meanings --remake` writes a section's record again, and
it says what changed.

Stored as `words/<chapter>.json` next to the book:

    text_version    the text the positions belong to (`blocks.section_version`)
    languages       {book, reading, explaining}: the language the book is held in, the language
                    of the text that is read, the language meanings are written in
    model, prompt_version
                    what wrote the meanings and decisions; null for a record made from stored
                    meanings without a model
    counts          what the writer decided, by decision (see `rewrite/meanings.py`)
    units           position ("<block>:<start>") -> entry, in reading order

An entry:

    end             past-the-end offset in the block
    form            the text as written
    kind            word      an ordinary word
                    unknown   a word no dictionary or word list explains (also a word the
                              analysis could only match in part)
                    name      a name
                    invented  a word made up for the text's own world
                    grammar   a particle, an ending, a suffix or a grammatical word
    dictionary_form, word_class
                    the form a dictionary lists it under and its coarse word class
    word            the identity of the distinct word (`text/lexicon/words.py`) of a word or an
                    unknown; null for the other kinds
    parts           a compound no entry explains whole: [dictionary form, word class, identity]
                    of each part it is scored as
    decided_by      how `word` was settled: "dictionary" (the spelling and word class leave one
                    word), "model" (chosen among several, or the form or kind corrected), or
                    "default" (several possible and the model chose none: the most basic one)
    analysed_as     the dictionary form the analysis gave, when the model corrected it
    meaning         its meaning here, in the explaining language; null when none was written
    construction    grammar: {form, group}, the grammar point it belongs to and the positions
                    of all its pieces
    title           grammar: a title after a name
    gloss           an invented word's meaning, shown in place of a dictionary meaning
    description     a name or an invented word: what the book has said of it up to this place
                    (the term list's description as it stood at this passage, never a later
                    one; of a name the model found itself, what the model said), or null
    analysis        what the analyser made of the position, kept so the page can be drawn
                    without analysing again: morphemes [form, tag, start, end] (the analyser's
                    own tags), eojeol (the whitespace word it starts in), match and
                    matched_from (`lexicon/table.py`)

A text whose version has no record (a section not ready yet, a draft) is analysed by code
alone and has no meanings in context.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

from leveler.stored import write_whole
from leveler.text import tags
from leveler.text.analyser import Candidate, Morph, Unit
from leveler.text.lexicon.table import Lexicon, Resolved
from leveler.text.lexicon.words import UnknownWord

RECORDS_DIR = "words"
REPLACED_DIR = "replaced"  # under RECORDS_DIR: records of texts a section no longer has

KIND_WORD = "word"
KIND_UNKNOWN = "unknown"
KIND_NAME = "name"
KIND_INVENTED = "invented"
KIND_GRAMMAR = "grammar"
KINDS = (KIND_WORD, KIND_UNKNOWN, KIND_NAME, KIND_INVENTED, KIND_GRAMMAR)
TRACKED_KINDS = (KIND_WORD, KIND_UNKNOWN)  # the kinds that are a distinct word of the learner

BY_DICTIONARY = "dictionary"
BY_MODEL = "model"
BY_DEFAULT = "default"
DECIDED_BY = (BY_DICTIONARY, BY_MODEL, BY_DEFAULT)

_CATEGORY_OF_KIND = {
    KIND_WORD: tags.CONTENT,
    KIND_UNKNOWN: tags.CONTENT,
    KIND_NAME: tags.PROPER,
    KIND_INVENTED: tags.PROPER,
    KIND_GRAMMAR: tags.GRAMMAR,
}
_UNIT_KEYS = frozenset(
    {
        "end",
        "form",
        "kind",
        "dictionary_form",
        "word_class",
        "word",
        "parts",
        "decided_by",
        "analysed_as",
        "meaning",
        "construction",
        "title",
        "gloss",
        "description",
        "analysis",
    }
)
_RECORD_KEYS = frozenset(
    {"text_version", "languages", "model", "prompt_version", "counts", "units"}
)


class RecordExists(Exception):
    """The section's text already has a record: a record is written once."""


class Languages(NamedTuple):
    """The three languages of a reading: the language the book is held in, the language of the
    text that is read, and the language its words are explained in."""

    book: str
    reading: str
    explaining: str


class Construction(NamedTuple):
    """The grammar point a grammar piece belongs to and the positions of all its pieces."""

    form: str
    group: tuple[str, ...]


class Part(NamedTuple):
    dictionary_form: str
    word_class: str
    word: str


class Analysis(NamedTuple):
    morphemes: tuple[tuple[str, str, int, int], ...]  # form, the analyser's tag, start, end
    eojeol: int
    match: str
    matched_from: str | None


@dataclass(frozen=True)
class RecordedUnit:
    """One position of a section's record (see the module's description of an entry)."""

    end: int
    form: str
    kind: str
    dictionary_form: str
    word_class: str
    word: str | None
    parts: tuple[Part, ...]
    decided_by: str
    analysed_as: str | None
    meaning: str | None
    construction: Construction | None
    title: bool
    gloss: str | None
    description: str | None
    analysis: Analysis

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown kind {self.kind!r}")
        if self.decided_by not in DECIDED_BY:
            raise ValueError(f"unknown decided_by {self.decided_by!r}")
        if (self.word is not None) != (self.kind in TRACKED_KINDS):
            raise ValueError(f"a {self.kind} with word {self.word!r}")
        if self.construction is not None and self.kind != KIND_GRAMMAR:
            raise ValueError(f"a {self.kind} with a construction")
        if self.description is not None and self.kind not in (KIND_NAME, KIND_INVENTED):
            raise ValueError(f"a {self.kind} with a description")

    @property
    def tappable_kind(self) -> str:
        """The kind of the reader's tappable unit (`tags.TAPPABLE_KINDS`)."""
        return tags.tappable_kind(_CATEGORY_OF_KIND[self.kind], self.title)

    @property
    def scored_words(self) -> tuple[str, ...]:
        """The distinct words the position's reading probability is made of."""
        if self.parts:
            return tuple(part.word for part in self.parts)
        return (self.word,) if self.word is not None else ()

    def to_json(self) -> dict:
        construction = self.construction
        return {
            "end": self.end,
            "form": self.form,
            "kind": self.kind,
            "dictionary_form": self.dictionary_form,
            "word_class": self.word_class,
            "word": self.word,
            "parts": [list(part) for part in self.parts],
            "decided_by": self.decided_by,
            "analysed_as": self.analysed_as,
            "meaning": self.meaning,
            "construction": None
            if construction is None
            else {"form": construction.form, "group": list(construction.group)},
            "title": self.title,
            "gloss": self.gloss,
            "description": self.description,
            "analysis": {
                "morphemes": [list(morpheme) for morpheme in self.analysis.morphemes],
                "eojeol": self.analysis.eojeol,
                "match": self.analysis.match,
                "matched_from": self.analysis.matched_from,
            },
        }

    @classmethod
    def from_json(cls, data: Mapping) -> RecordedUnit:
        if set(data) != _UNIT_KEYS:
            raise ValueError(f"a record entry with keys {sorted(data)}")
        construction, analysis = data["construction"], data["analysis"]
        return cls(
            end=data["end"],
            form=data["form"],
            kind=data["kind"],
            dictionary_form=data["dictionary_form"],
            word_class=data["word_class"],
            word=data["word"],
            parts=tuple(Part(*part) for part in data["parts"]),
            decided_by=data["decided_by"],
            analysed_as=data["analysed_as"],
            meaning=data["meaning"],
            construction=None
            if construction is None
            else Construction(construction["form"], tuple(construction["group"])),
            title=data["title"],
            gloss=data["gloss"],
            description=data["description"],
            analysis=Analysis(
                tuple((form, tag, start, end) for form, tag, start, end in analysis["morphemes"]),
                analysis["eojeol"],
                analysis["match"],
                analysis["matched_from"],
            ),
        )

    def resolved(self, lexicon: Lexicon) -> Resolved:
        """The position as the analysis gives a unit (`Resolved`), from the record alone: its
        morphemes and word as recorded, its lexicon entries (rank, level) as the lexicon has
        them now. A recorded identity whose dictionary entry has since joined another word is
        read as that word (`WordIndex.canonical`)."""
        analysis = self.analysis
        looked_up = analysis.match != "n/a"
        unit = Unit(
            tuple(Morph(*morpheme) for morpheme in analysis.morphemes),
            _CATEGORY_OF_KIND[self.kind],
            (Candidate(self.dictionary_form, self.word_class),) if looked_up else (),
            analysis.eojeol,
            self.title,
        )
        entry = None
        if looked_up and analysis.match not in ("none", "compound"):
            entry = lexicon.lookup(self.dictionary_form, self.word_class)[0]
        parts = tuple(
            found
            for part in self.parts
            if (found := lexicon.lookup(part.dictionary_form, part.word_class)[0]) is not None
        )
        if len(parts) != len(self.parts):
            raise UnknownWord(f"a part of {self.dictionary_form!r} is no longer in the lexicon")
        return Resolved(
            unit,
            self.dictionary_form,
            self.word_class,
            entry,
            analysis.match,
            parts,
            analysis.matched_from,
            "" if self.word is None else lexicon.words.canonical(self.word),
            tuple(lexicon.words.canonical(part.word) for part in self.parts),
        )


@dataclass(frozen=True)
class SectionRecord:
    """The record of one section's text."""

    text_version: str
    languages: Languages
    model: str | None
    prompt_version: str | None
    units: dict[str, RecordedUnit]
    counts: dict[str, int] = field(default_factory=dict)

    def to_text(self) -> str:
        """The stored file: a header, then one line per position."""
        header = {
            "text_version": self.text_version,
            "languages": self.languages._asdict(),
            "model": self.model,
            "prompt_version": self.prompt_version,
            "counts": self.counts,
        }
        lines = [
            f" {json.dumps(word_id, ensure_ascii=False)}: "
            f"{json.dumps(unit.to_json(), ensure_ascii=False)}"
            for word_id, unit in self.units.items()
        ]
        head = json.dumps(header, ensure_ascii=False, indent=1)[:-2]
        return f'{head},\n "units": {{\n' + ",\n".join(lines) + "\n }\n}\n"

    @classmethod
    def from_text(cls, text: str) -> SectionRecord:
        data = json.loads(text)
        if set(data) != _RECORD_KEYS:
            raise ValueError(f"a section record with keys {sorted(data)}")
        return cls(
            data["text_version"],
            Languages(**data["languages"]),
            data["model"],
            data["prompt_version"],
            {word_id: RecordedUnit.from_json(unit) for word_id, unit in data["units"].items()},
            data["counts"],
        )

    def words(self) -> frozenset[str]:
        """Every distinct word a position of the record is."""
        return frozenset(unit.word for unit in self.units.values() if unit.word is not None)


def record_file(book_path: Path, chapter: int) -> Path:
    """Where the record of section `chapter` of the book at `book_path` (its `book.md`) is."""
    return book_path.parent / RECORDS_DIR / f"{chapter:02d}.json"


def _replaced_file(book_path: Path, chapter: int, text_version: str) -> Path:
    return book_path.parent / RECORDS_DIR / REPLACED_DIR / f"{chapter:02d}.{text_version}.json"


def record_revision(book_path: Path, chapter: int) -> int | None:
    """Changes whenever the section's record file does; None without one."""
    path = record_file(book_path, chapter)
    return path.stat().st_mtime_ns if path.is_file() else None


def stored_record(book_path: Path, chapter: int) -> SectionRecord | None:
    """The section's record as stored, whichever text it is of; None without one."""
    path = record_file(book_path, chapter)
    return SectionRecord.from_text(path.read_text(encoding="utf-8")) if path.is_file() else None


def load_record(book_path: Path, chapter: int, text_version: str) -> SectionRecord | None:
    """The record of the section's text `text_version`: the section's record when it is of
    that text, else the kept record of a text the section had before; None when that text has
    no record."""
    record = stored_record(book_path, chapter)
    if record is not None and record.text_version == text_version:
        return record
    replaced = _replaced_file(book_path, chapter, text_version)
    if replaced.is_file():
        return SectionRecord.from_text(replaced.read_text(encoding="utf-8"))
    return None


def section_words(book_path: Path, chapter: int) -> frozenset[str] | None:
    """Every distinct word of the section's records: of its present text and of every earlier
    text it has had (the kept records); None for a section without a record."""
    kept = (book_path.parent / RECORDS_DIR / REPLACED_DIR).glob(f"{chapter:02d}.*.json")
    records = [SectionRecord.from_text(path.read_text(encoding="utf-8")) for path in sorted(kept)]
    present = stored_record(book_path, chapter)
    if present is not None:
        records.append(present)
    if not records:
        return None
    return frozenset(word for record in records for word in record.words())


def save_record(
    book_path: Path, chapter: int, record: SectionRecord, *, remake: bool = False
) -> Path:
    """Store the record of a section's text. A text's record is written once: a second one for
    the same text raises `RecordExists` unless `remake` (the development command). The record
    of another text of the section (the section was written again) is kept, under
    `words/replaced/`, for the pages that showed that text."""
    path = record_file(book_path, chapter)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = stored_record(book_path, chapter)
    if existing is not None and existing.text_version == record.text_version and not remake:
        raise RecordExists(f"{path} already records text {record.text_version}")
    if existing is not None and existing.text_version != record.text_version:
        replaced = _replaced_file(book_path, chapter, existing.text_version)
        replaced.parent.mkdir(parents=True, exist_ok=True)
        write_whole(replaced, existing.to_text())
    write_whole(path, record.to_text())
    return path


def changes(before: SectionRecord, after: SectionRecord) -> list[str]:
    """What a remade record says differently, one line per position and field, in reading
    order: positions only one of them has, and the fields a reader or the learner sees
    (kind, dictionary form, word, parts, meaning, construction, gloss, description)."""
    if before.text_version != after.text_version:
        raise ValueError("the records are of different texts")
    lines = []
    for word_id in dict.fromkeys([*before.units, *after.units]):
        old, new = before.units.get(word_id), after.units.get(word_id)
        if old is None or new is None:
            unit = old or new
            lines.append(f"{word_id} {unit.form}: {'removed' if new is None else 'added'}")
            continue
        for name in (
            "end",
            "kind",
            "dictionary_form",
            "word",
            "parts",
            "meaning",
            "gloss",
            "description",
        ):
            if getattr(old, name) != getattr(new, name):
                lines.append(
                    f"{word_id} {new.form}: {name} {getattr(old, name)!r} -> {getattr(new, name)!r}"
                )
        if old.construction != new.construction:
            lines.append(f"{word_id} {new.form}: construction changed")
    return lines
