"""Reading the two dictionaries the headword table is built from: 표준국어대사전 (the Standard
Korean Dictionary) and 한국어기초사전 (KRDict), both of the National Institute of Korean Language,
as the XML files of their full downloads.

Only what the match needs is taken: spelling, word class, origin and Korean definitions. The
definitions are compared in memory and never written anywhere.
"""

from __future__ import annotations

import html
import re
import xml.etree.ElementTree as ElementTree
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

# KRDict's files hold a few control characters XML does not allow.
_NOT_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


@dataclass(frozen=True)
class HeadwordSection:
    """The part of a Standard headword that is of one word class."""

    word_class: str
    definitions: tuple[str, ...]


@dataclass(frozen=True)
class StandardHeadword:
    """One numbered headword of the Standard dictionary: one word, in all its word classes."""

    code: str  # the dictionary's own id of the headword (`target_code`)
    headword: str  # as the dictionary writes it, with its marks and homonym number: "배02"
    origin: str  # the Chinese characters or foreign word it comes from, "" for a native word
    sections: tuple[HeadwordSection, ...]


@dataclass(frozen=True)
class SourceEntry:
    """One KRDict entry as its full file has it."""

    entry_id: str
    headword: str
    word_class: str
    homonym: int
    origin: str
    definitions: tuple[str, ...]  # Korean, in sense order


def _xml_files(directory: Path) -> list[Path]:
    files = sorted(directory.glob("*.xml"))
    if not files:
        raise FileNotFoundError(f"no dictionary files (*.xml) in {directory}")
    return files


def _root(path: Path) -> ElementTree.Element:
    return ElementTree.fromstring(_NOT_XML.sub("", path.read_text(encoding="utf-8")))


def _text(element: ElementTree.Element, path: str) -> str:
    """The text at `path`, which must be there."""
    found = element.findtext(path)
    if found is None:
        raise ValueError(f"<{element.tag}> without {path}")
    return html.unescape(found).strip()


def standard_headwords(directory: Path) -> Iterator[StandardHeadword]:
    """Every headword in the Standard dictionary's files under `directory`."""
    for path in _xml_files(directory):
        for item in _root(path).iterfind("item"):
            word = item.find("word_info")
            if word is None:
                raise ValueError(f"{path}: an item without word_info")
            origins = [
                html.unescape(origin.text or "").strip()
                for origin in word.iterfind("original_language_info/original_language")
            ]
            yield StandardHeadword(
                _text(item, "target_code"),
                _text(word, "word"),
                "".join(origin for origin in origins if origin != "null"),
                tuple(
                    HeadwordSection(
                        _text(section, "pos"),
                        tuple(
                            html.unescape(definition.text or "").strip()
                            for definition in section.iterfind(
                                "comm_pattern_info/sense_info/definition"
                            )
                        ),
                    )
                    for section in word.iterfind("pos_info")
                ),
            )


def _feature(element: ElementTree.Element, name: str) -> str:
    """The value of the element's own feature `name` ("" when it has none)."""
    for feature in element.iterfind("feat"):
        if feature.get("att") == name:
            return html.unescape(feature.get("val") or "").strip()
    return ""


def krdict_source_entries(directory: Path) -> Iterator[SourceEntry]:
    """Every single-word entry in KRDict's files under `directory`."""
    for path in _xml_files(directory):
        for entry in _root(path).iterfind("Lexicon/LexicalEntry"):
            if _feature(entry, "lexicalUnit") != "단어":
                continue
            entry_id, lemma = entry.get("val"), entry.find("Lemma")
            if not entry_id or lemma is None:
                raise ValueError(f"{path}: an entry without an id or a lemma")
            definitions = (_feature(sense, "definition") for sense in entry.iterfind("Sense"))
            yield SourceEntry(
                entry_id,
                _feature(lemma, "writtenForm"),
                _feature(entry, "partOfSpeech"),
                int(_feature(entry, "homonym_number") or 0),
                _feature(entry, "origin"),
                tuple(definition for definition in definitions if definition),
            )
