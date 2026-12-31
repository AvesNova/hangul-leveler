"""Adding a book: the one entry point of intake (docs/intake.md).

`add_book` takes a book file and the three languages and does all the work that needs no model
for the whole book, at once: the stored text (`book.md`), its chapters (`chapters.py`), the
quality check (`quality_check.py`, with the reader's analyser) and the book's record
(`book.json`: the languages, the chapters with their lengths, the check's numbers). It never
calls a model and never asks anybody anything: what cannot be done by a rule is refused with a
typed reason (`BookRefused`), and nothing is written for a refused book. It returns the status a
screen could show (`AddedBook`). `leveler books add` is a thin command over it.

Whole-book word counts are not part of the record: they depend on the term list (a name is not
a word), which is made later, a chapter at a time (`rewrite/plan.py` counts them then).

The same text again: a book whose stored text is already another book's is refused
(`Refusal.SAME_TEXT`, with the slugs that hold it), so a screen can warn; called again with
`separate_copy=True` it is added as a book of its own, and the record says which books held the
text. Nothing is shared between the copies.
"""

from __future__ import annotations

import enum
import hashlib
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from leveler.books import epub
from leveler.books.blocks import (
    clean_markdown,
    page_group_count,
    split_chapters,
    split_preface_and_chapters,
)
from leveler.books.chapters import (
    FoundChapter,
    chapters_markdown,
    find_chapters,
    paragraph_eojeol,
)
from leveler.books.footnote_numbers import without_footnote_numbers
from leveler.books.glossary.store import code_version, now, sha256_text, write_whole
from leveler.books.quality_check import (
    PROBLEM_MARKUP,
    QualityCheck,
    check_quality,
)
from leveler.books.rewritten import REWRITE_FILE
from leveler.books.slug import is_valid_slug
from leveler.text.analyser import READER_MODEL, shared_analyser
from leveler.text.lexicon.table import Lexicon
from leveler.text.names import normalise
from leveler.text.resolver import Resolver

BOOK_RECORD_FILE = "book.json"
_KEPT_EPUB = "book.epub"  # the original beside the text: the conversion rules may change
_KEPT_MARKDOWN = "source.md"
_HEADING = re.compile(r"#{1,6}\s+(.*)")
_HEADING_LINE = re.compile(r"^(#{1,6}\s.*)$", re.MULTILINE)


@dataclass(frozen=True)
class Languages:
    """The three languages of a book, as language codes: the one the book is written in, the
    one the reader reads it in (the retelling's) and the one words are explained in."""

    book: str
    reading: str
    explaining: str

    def to_json(self) -> dict:
        return {"book": self.book, "reading": self.reading, "explaining": self.explaining}


# The combinations intake accepts. Everything behind intake (the analyser, the dictionary, the
# prompts) serves this one today; another is added here when the pipeline can serve it.
SUPPORTED_LANGUAGES = frozenset({Languages(book="ko", reading="ko", explaining="en")})


class Refusal(enum.StrEnum):
    """Why a book was not added."""

    UNSUPPORTED_LANGUAGES = "unsupported languages"
    UNSUPPORTED_FILE = "unsupported file"  # neither an epub nor a Markdown file
    UNREADABLE_FILE = "unreadable file"  # missing, damaged, or not what its name says
    COPY_PROTECTED = "copy protected"
    NO_TEXT = "no text"  # images only, or nothing the analyser reads as words
    MARKUP_LEFT = "markup left"  # the conversion left HTML in the text
    NOT_THE_BOOK_LANGUAGE = "not the book language"  # the text is not read as that language
    INVALID_SLUG = "invalid slug"
    SLUG_TAKEN = "slug taken"
    SAME_TEXT = "same text already added"


class BookRefused(Exception):
    """A book was not added, and nothing was written. `reason` says why, for code; the message
    says it in words; `same_text_as` holds the books with the same text (`Refusal.SAME_TEXT`)."""

    def __init__(self, reason: Refusal, message: str, same_text_as: tuple[str, ...] = ()):
        super().__init__(message)
        self.reason = reason
        self.same_text_as = same_text_as


@dataclass(frozen=True)
class ChapterEntry:
    title: str
    eojeol: int  # its length as the reader pages it: space-separated written words
    found_by: str  # a `chapters.FOUND_BY_` value, or FOUND_BY_STORED

    def to_json(self) -> dict:
        return {"title": self.title, "eojeol": self.eojeol, "found_by": self.found_by}


# A chapter of a book stored before records were kept: how it was found was not recorded.
FOUND_BY_STORED = "stored text"


@dataclass(frozen=True)
class BookRecord:
    """What is the same for every reader of a book's text, stored with it as `book.json`."""

    title: str
    recorded: str  # when this record was written (UTC)
    languages: Languages
    source_file: str | None  # the original kept beside the text; None: none was kept
    source_sha256: str | None
    text_sha256: str  # of the stored text, normalised: what a term list run is made from
    chapters: tuple[ChapterEntry, ...]
    footnotes: int  # whose numbers were taken out of the text (the notes: notes.md)
    quality: dict  # `QualityCheck.to_json`
    same_text_as: tuple[str, ...]  # the books that held this text when it was added as a copy
    code: dict  # the code that wrote the record (`code_version`)

    @property
    def eojeol(self) -> int:
        return sum(chapter.eojeol for chapter in self.chapters)

    def to_json(self) -> dict:
        return {
            "title": self.title,
            "recorded": self.recorded,
            "languages": self.languages.to_json(),
            "source_file": self.source_file,
            "source_sha256": self.source_sha256,
            "text_sha256": self.text_sha256,
            "eojeol": self.eojeol,
            "chapters": [chapter.to_json() for chapter in self.chapters],
            "footnotes": self.footnotes,
            "quality": self.quality,
            "same_text_as": list(self.same_text_as),
            "code": self.code,
        }

    @classmethod
    def from_json(cls, data: dict) -> BookRecord:
        return cls(
            title=data["title"],
            recorded=data["recorded"],
            languages=Languages(**data["languages"]),
            source_file=data["source_file"],
            source_sha256=data["source_sha256"],
            text_sha256=data["text_sha256"],
            chapters=tuple(ChapterEntry(**chapter) for chapter in data["chapters"]),
            footnotes=data["footnotes"],
            quality=data["quality"],
            same_text_as=tuple(data["same_text_as"]),
            code=data["code"],
        )


@dataclass(frozen=True)
class AddedBook:
    """The status of a book that was added: where it is and its record."""

    slug: str
    path: Path  # its book.md
    record: BookRecord


def read_book_record(book_directory: Path) -> BookRecord:
    """The record of the book in `book_directory`. Raises when the book has none or it is not
    the record `add_book` writes: every source book has one."""
    path = book_directory / BOOK_RECORD_FILE
    if not path.is_file():
        raise ValueError(f"{book_directory} has no {BOOK_RECORD_FILE}: the book was not added")
    try:
        return BookRecord.from_json(json.loads(path.read_text(encoding="utf-8")))
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError(f"{path} is not a book record: {error!r}") from None


def chapter_entries(markdown: str, found_by: list[str]) -> tuple[ChapterEntry, ...]:
    """The chapter list of a stored text, as the reader splits and pages it. `found_by`: how
    each chapter was found, in order."""
    chapters = split_chapters(markdown, "")
    if len(chapters) != len(found_by):
        raise ValueError(
            f"the stored text has {len(chapters)} chapters where {len(found_by)} were written"
        )
    return tuple(
        ChapterEntry(title.strip(), page_group_count(body, title), found)
        for (title, body), found in zip(chapters, found_by, strict=True)
    )


def books_with_text(books_directory: Path, text_sha256: str) -> tuple[str, ...]:
    """The slugs of the source books whose stored text is this one (retold books aside)."""
    same = []
    for path in sorted(books_directory.glob("*/book.md")):
        if (path.parent / REWRITE_FILE).is_file():
            continue
        if sha256_text(normalise(path.read_text(encoding="utf-8"))) == text_sha256:
            same.append(path.parent.name)
    return tuple(same)


def add_book(
    source: Path,
    books_directory: Path,
    languages: Languages,
    lexicon: Lexicon,
    reading: str,
    slug: str | None = None,
    separate_copy: bool = False,
) -> AddedBook:
    """Add the book in the file `source` (an epub, or Markdown with `#` chapter headings) to
    `books_directory` and return its status; see the module's note. `reading`: how it is read,
    retold or as written (preparation/books.py); the book added is wanted, so its preparation
    starts. `slug`: the folder name (default: made from the file's name, else from the text).
    Raises `BookRefused`."""
    from leveler.preparation.books import BookChoice, write_choice

    choice = BookChoice(reading, wanted=True)  # an unknown reading raises before any work
    if languages not in SUPPORTED_LANGUAGES:
        supported = "; ".join(
            f"book {each.book}, reading {each.reading}, explaining {each.explaining}"
            for each in sorted(SUPPORTED_LANGUAGES, key=lambda each: tuple(each.to_json().values()))
        )
        raise BookRefused(
            Refusal.UNSUPPORTED_LANGUAGES,
            f"a book in {languages.book!r} read in {languages.reading!r} and explained in "
            f"{languages.explaining!r} cannot be prepared yet (supported: {supported})",
        )
    if slug is not None and not is_valid_slug(slug):
        raise BookRefused(
            Refusal.INVALID_SLUG, f"slug {slug!r} must be lowercase ASCII words joined by hyphens"
        )
    if slug is not None and (books_directory / slug).exists():
        raise BookRefused(Refusal.SLUG_TAKEN, f"{books_directory / slug} exists")
    title, from_headings, notes, footnotes, kept_name = _read_source(source)
    chapters = find_chapters(from_headings)
    for chapter in chapters:
        chapter.paragraphs, removed = without_footnote_numbers(chapter.paragraphs)
        footnotes += removed
    markdown = chapters_markdown(chapters)
    entries = chapter_entries(markdown, [chapter.found_by for chapter in chapters])
    if sum(entry.eojeol for entry in entries) == 0:
        raise BookRefused(Refusal.NO_TEXT, f"{source.name} holds no text to read")
    text_sha256 = sha256_text(normalise(markdown))
    same_text_as = books_with_text(books_directory, text_sha256)
    if same_text_as and not separate_copy:
        raise BookRefused(
            Refusal.SAME_TEXT,
            f"the text of {source.name} is already the text of {', '.join(same_text_as)}",
            same_text_as,
        )
    quality = check_quality(markdown, Resolver(shared_analyser(READER_MODEL), lexicon))
    _refuse_poor_text(source, quality)
    slug = slug or _free_slug(books_directory, source.stem, text_sha256)
    record = BookRecord(
        title=title,
        recorded=now(),
        languages=languages,
        source_file=kept_name,
        source_sha256="sha256:" + hashlib.sha256(source.read_bytes()).hexdigest(),
        text_sha256=text_sha256,
        chapters=entries,
        footnotes=footnotes,
        quality=quality.to_json(),
        same_text_as=same_text_as,
        code=code_version(),
    )
    # Written whole beside the other books, then renamed: a book is listed only once complete.
    writing = books_directory / f".adding-{slug}"
    if writing.exists():
        shutil.rmtree(writing)  # left by a call that was interrupted
    writing.mkdir(parents=True)
    write_whole(writing / "book.md", markdown)
    if notes:
        write_whole(writing / "notes.md", notes)
    shutil.copy2(source, writing / kept_name)
    write_record(writing, record)
    write_choice(writing, choice)
    writing.rename(books_directory / slug)
    return AddedBook(slug, books_directory / slug / "book.md", record)


def write_record(book_directory: Path, record: BookRecord) -> None:
    text = json.dumps(record.to_json(), ensure_ascii=False, indent=1) + "\n"
    write_whole(book_directory / BOOK_RECORD_FILE, text)


def format_status(slug: str, record: BookRecord) -> str:
    """A book's status in a few lines, for the commands."""
    found = {}
    for chapter in record.chapters:
        found[chapter.found_by] = found.get(chapter.found_by, 0) + 1
    quality = record.quality
    tokens = quality["content_tokens"]
    lines = [
        f"{slug}: {record.title}",
        f"  languages: book {record.languages.book}, reading {record.languages.reading}, "
        f"explaining {record.languages.explaining}",
        f"  {len(record.chapters)} chapters, {record.eojeol} eojeol (found by: "
        + ", ".join(f"{how} x{count}" for how, count in found.items())
        + f"); {record.footnotes} footnotes taken out of the text",
        f"  quality check: {tokens} content tokens; {quality['unmatched_tokens']} match no "
        f"dictionary entry ({_percent(quality['unmatched_tokens'], tokens)}, not judged before a "
        f"term list beyond {100 * quality['limits']['max_unmatched_share']:.0f}%); "
        f"{quality['latin_tokens']} Latin-script ({_percent(quality['latin_tokens'], tokens)}); "
        + ("passed" if not quality["problems"] else "PROBLEMS: " + "; ".join(quality["problems"])),
    ]
    if record.same_text_as:
        lines.append(f"  a separate copy of the text of: {', '.join(record.same_text_as)}")
    return "\n".join(lines)


def _percent(part: int, whole: int) -> str:
    return f"{100 * part / whole:.2f}%" if whole else "0%"


def _read_source(source: Path) -> tuple[str, list[FoundChapter], str | None, int, str]:
    """The book's title, the chapters its headings give, the footnotes taken out of the text
    (as the text of notes.md, None without any, and their number) and the name the original is
    kept under."""
    suffix = source.suffix.lower()
    if suffix not in (".epub", ".md"):
        raise BookRefused(
            Refusal.UNSUPPORTED_FILE,
            f"{source.name} is neither an epub nor a Markdown file (.epub, .md)",
        )
    if not source.is_file():
        raise BookRefused(Refusal.UNREADABLE_FILE, f"{source} is not a file")
    if suffix == ".epub":
        try:
            book = epub.read_epub(source)
        except epub.EpubError as error:
            reason = {
                epub.COPY_PROTECTED: Refusal.COPY_PROTECTED,
                epub.NO_TEXT: Refusal.NO_TEXT,
                epub.UNREADABLE: Refusal.UNREADABLE_FILE,
            }[error.problem]
            raise BookRefused(reason, str(error)) from None
        chapters = [
            FoundChapter(chapter.title, list(chapter.paragraphs)) for chapter in book.chapters
        ]
        footnotes = sum(chapter.note_references for chapter in book.chapters)
        return book.title, chapters, epub.notes_markdown(book), footnotes, _KEPT_EPUB
    try:
        text = source.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise BookRefused(
            Refusal.UNREADABLE_FILE, f"{source.name} is not UTF-8 text: {error}"
        ) from None
    title = source.stem
    # every heading a paragraph of its own, so the chapters are split as the reader splits them
    cleaned = _HEADING_LINE.sub(r"\n\1\n", clean_markdown(text))
    preface, sections = split_preface_and_chapters(cleaned, title)
    chapters = [FoundChapter(name.strip(), _body_paragraphs(body)) for name, body in sections]
    opening = _paragraphs(preface)
    heading = _HEADING.fullmatch(opening[0]) if opening else None
    if heading:  # the book's own title line, above its chapters
        title, opening = heading.group(1).strip(), opening[1:]
    opening = _body_paragraphs("\n\n".join(opening))
    if any(paragraph_eojeol(paragraph) for paragraph in opening):
        chapters.insert(0, FoundChapter(title, opening))  # text before the first chapter heading
    elif chapters:
        chapters[0].paragraphs[:0] = opening  # images above the first heading open its chapter
    return title, chapters, None, 0, _KEPT_MARKDOWN


def _paragraphs(text: str) -> list[str]:
    return [paragraph.strip() for paragraph in re.split(r"\n[ \t]*\n", text) if paragraph.strip()]


def _body_paragraphs(text: str) -> list[str]:
    """The paragraphs of a chapter's body; a heading inside it becomes a bold line, as the epub
    conversion writes the headings below a chapter's own (a `#` line would start a chapter)."""
    return [
        f"**{heading.group(1).strip()}**"
        if (heading := _HEADING.fullmatch(paragraph))
        else paragraph
        for paragraph in _paragraphs(text)
    ]


def _refuse_poor_text(source: Path, quality: QualityCheck) -> None:
    if quality.content_tokens == 0:
        raise BookRefused(Refusal.NO_TEXT, f"{source.name} holds no words the analyser reads")
    for kind, message in quality.problems:
        reason = Refusal.MARKUP_LEFT if kind == PROBLEM_MARKUP else Refusal.NOT_THE_BOOK_LANGUAGE
        raise BookRefused(reason, f"{source.name}: {message}")


def _free_slug(books_directory: Path, file_stem: str, text_sha256: str) -> str:
    """A folder name nobody has: the file's name in lowercase ASCII words (a name with none:
    `book-` and the start of the text's hash), with a number after it when it is taken."""
    words = re.findall(r"[a-z0-9]+", file_stem.lower())
    wanted = "-".join(words) if words else f"book-{text_sha256.removeprefix('sha256:')[:8]}"
    slug, number = wanted, 1
    while (books_directory / slug).exists():
        number += 1
        slug = f"{wanted}-{number}"
    return slug
