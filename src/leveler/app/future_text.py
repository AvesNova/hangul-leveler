"""The words the reader has yet to meet: in the unread rest of the book being read, each with its
distance ahead in eojeol, and in general Korean, as a rate per eojeol.

The unread rest starts where the reader's furthest first reading ends (not at the page last
opened: going back is not reading less). In a book that is retold section by section it is the
written sections as retold, then the source book from the place where the last written section
ends. Of a book read as written it is the rest of the book. The retelling still to come will use
fewer rare words than the source it is made from: until it is written, their meetings are counted
too high.

Texts are analysed by the reader's own analysis, a section with a per-word record from its record.
A chapter is analysed once and kept in the cache folder under a digest of the contents it depends
on, so a copy of the data finds the analyses copied with it. The first time, a long book takes
minutes.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np

from leveler.app.reader import Reader, RecordKey, revision
from leveler.books.blocks import split_blocks, text_version
from leveler.books.glossary.rewrite_view import glossary_files
from leveler.books.rewritten import REWRITE_FILE, rewrite_source, section_source_chapter
from leveler.books.word_record import record_files
from leveler.learner.reading_evidence import PageView
from leveler.preparation.states import finished_records
from leveler.rewrite.sections import eojeol, is_scene_break
from leveler.stored import write_whole
from leveler.study.general_frequency import RankCurve, word_rates

# Of each sample book this much of its beginning is counted, so that no book outweighs the rest.
SAMPLE_EOJEOL_PER_BOOK = 20_000


@dataclass(frozen=True)
class ChapterWords:
    """The distinct word of each content unit of a chapter and the eojeol it starts in."""

    words: tuple[str, ...]
    positions: np.ndarray
    eojeol: int


@dataclass(frozen=True)
class WordsAhead:
    """The content words of the unread rest of a book, in reading order, with their distance
    from the reader's place in eojeol."""

    words: tuple[str, ...]
    distances: np.ndarray
    eojeol: int  # the length of the rest


def reading_place(views: Sequence[PageView], book: str) -> tuple[int, int]:
    """(chapter, eojeol in it) up to which the book was read: the end of the furthest view that
    read text for the first time; (0, 0) for a book not begun."""
    return max(
        (
            (view.shown.chapter, view.shown.end)
            for view in views
            if view.shown.book == book and view.first_reading
        ),
        default=(0, 0),
    )


def eojeol_read(body: str, title: str, prose_eojeol: int) -> int:
    """How far into a chapter its first `prose_eojeol` eojeol of prose reach, in eojeol as the
    reader counts them: headings and scene breaks too, which are in no section's paragraphs."""
    position = prose = 0
    for block in split_blocks(body, title):
        if prose >= prose_eojeol:
            break
        if not block.image:
            position += eojeol(block.text)
            prose += 0 if not block.scored or is_scene_break(block.text) else eojeol(block.text)
    return position


def share_read(body: str, title: str, end: int) -> Fraction:
    """The share of a chapter's prose eojeol that lie before its eojeol `end`, counted as in
    `eojeol_read`."""
    position = prose = before = 0
    for block in split_blocks(body, title):
        if block.image:
            continue
        length = eojeol(block.text)
        if block.scored and not is_scene_break(block.text):
            prose += length
            before += min(max(end - position, 0), length)
        position += length
    return Fraction(before, prose)


def source_spans(
    book_path: Path, source: Path, sections: Collection[int]
) -> dict[int, tuple[int, int, int]]:
    """Section number -> (source chapter, start, end) of each of `sections` of a retold book: the
    prose eojeol of that chapter it was told from, past-the-end. Raises ValueError when the
    writer's record of a section of those chapters, up to the last of `sections`, is missing."""
    published = json.loads((book_path.parent / REWRITE_FILE).read_text(encoding="utf-8"))
    records = finished_records(source, published)
    chapters = {section_source_chapter(book_path, number) for number in sections}
    spans = {}
    lengths: Counter[int] = Counter()
    for number in range(max(sections, default=-1) + 1):
        chapter = section_source_chapter(book_path, number)
        if chapter not in chapters:
            continue
        section = published["sections"][number]["id"]
        if section not in records:
            raise ValueError(f"no writer's record of section {section} of {book_path}")
        start = lengths[chapter]
        lengths[chapter] += sum(eojeol(paragraph) for paragraph in records[section]["source"])
        if number in sections:
            spans[number] = (chapter, start, lengths[chapter])
    return spans


class FutureText:
    """Reads texts ahead through the reader's analysis."""

    def __init__(self, reader: Reader) -> None:
        self.reader = reader
        self.directory = reader.settings.cache_dir / "study" / "chapters"
        self.file_digest = lru_cache(maxsize=4096)(self._file_digest)
        self.words_ahead = lru_cache(maxsize=2)(self._words_ahead)
        self.general_rates = lru_cache(maxsize=2)(self._general_rates)

    def chapter_words(self, book_path: Path, chapter: int) -> ChapterWords:
        reader = self.reader
        title, body = reader.chapters(book_path)[chapter]
        depends_on = [
            *record_files(book_path, chapter, text_version(title, body)),
            *glossary_files(book_path),
            reader.settings.lexicon,
        ]
        contents = [self.file_digest(file, revision(file)) for file in depends_on]
        identity = json.dumps([chapter, title, body, contents], ensure_ascii=False)
        path = self.directory / f"{hashlib.sha256(identity.encode()).hexdigest()}.json"
        if path.is_file():
            stored = json.loads(path.read_text(encoding="utf-8"))
        else:
            record: RecordKey | None = reader.record_key(book_path, chapter)
            glossary = reader.glossary(book_path)
            lexicon_revision = revision(reader.settings.lexicon)
            with reader.preparation_lock:  # one analysis at a time, as everywhere in the reader
                placed = reader.placed_content_once(
                    chapter, title, body, glossary, lexicon_revision, record
                )
            stored = {
                "words": [unit.unit.word for unit in placed.units],
                "positions": [unit.eojeol for unit in placed.units],
                "eojeol": placed.eojeol,
            }
            path.parent.mkdir(parents=True, exist_ok=True)
            write_whole(path, json.dumps(stored, ensure_ascii=False))
        return ChapterWords(
            tuple(stored["words"]), np.array(stored["positions"], dtype=int), stored["eojeol"]
        )

    @staticmethod
    def _file_digest(path: Path, stamp: int | None) -> str | None:
        """Identifies the file's contents (None: no such file, `stamp` is None)."""
        return None if stamp is None else hashlib.sha256(path.read_bytes()).hexdigest()

    def _words_ahead(self, book_path: Path, place: tuple[int, int], _stamp: tuple) -> WordsAhead:
        words: list[str] = []
        distances = [np.empty(0, dtype=int)]
        ahead = 0
        for path, chapter, start in self.stretches_ahead(book_path, place):
            text = self.chapter_words(path, chapter)
            unread = np.flatnonzero(text.positions >= start)
            words.extend(text.words[number] for number in unread)
            distances.append(ahead + text.positions[unread] - start)
            ahead += max(text.eojeol - start, 0)
        return WordsAhead(tuple(words), np.concatenate(distances), ahead)

    def stamp(self, book_path: Path) -> tuple:
        """Changes when the text ahead may: the book's text, its sections, records and names, and
        the source book's."""
        reader = self.reader
        return (
            tuple(revision(file) for file in glossary_files(book_path)),  # the texts among them
            tuple(reader.record_key(book_path, i) for i in range(len(reader.chapters(book_path)))),
            revision(reader.settings.lexicon),
        )

    def stretches_ahead(
        self, book_path: Path, place: tuple[int, int]
    ) -> Iterator[tuple[Path, int, int]]:
        """(book file, chapter, first unread eojeol) of each chapter still to be read, in reading
        order: the book's own chapters, then the source's from where the written sections end."""
        at_chapter, at_eojeol = place
        written = len(self.reader.chapters(book_path))
        for chapter in range(at_chapter, written):
            yield book_path, chapter, at_eojeol if chapter == at_chapter else 0
        source = rewrite_source(book_path)
        if source is None:
            return
        source_chapter, source_eojeol = self.source_place(book_path, source, written)
        for chapter in range(source_chapter, len(self.reader.chapters(source))):
            yield source, chapter, source_eojeol if chapter == source_chapter else 0

    def source_place(self, book_path: Path, source: Path, written: int) -> tuple[int, int]:
        """(source chapter, eojeol in it) where the last written section ends. Raises ValueError
        when the writer's record of a section of that chapter is missing."""
        if not written:
            return 0, 0
        last, _, length = source_spans(book_path, source, [written - 1])[written - 1]
        title, body = self.reader.chapters(source)[last]
        return last, eojeol_read(body, title, length)

    def sample_books(self, book_path: Path) -> tuple[Path, ...]:
        """The books general Korean is counted in: every source book of the library but the one
        being read; that one when there is no other."""
        reading = rewrite_source(book_path) or book_path
        sources = [path for path in self.reader.books().values() if rewrite_source(path) is None]
        return tuple(path for path in sources if path != reading) or (reading,)

    def _general_rates(
        self, books: tuple[Path, ...], _stamps: tuple
    ) -> tuple[RankCurve, dict[str, float]]:
        """Uses per eojeol of general Korean of every ranked word of the dictionary
        (`study/general_frequency.py`), counted in the first `SAMPLE_EOJEOL_PER_BOOK` of each
        of `books`."""
        uses: Counter = Counter()
        total = 0
        for path in books:
            of_book = 0
            for chapter in range(len(self.reader.chapters(path))):
                if of_book >= SAMPLE_EOJEOL_PER_BOOK:
                    break
                text = self.chapter_words(path, chapter)
                within = text.positions < SAMPLE_EOJEOL_PER_BOOK - of_book
                uses.update(np.array(text.words, dtype=object)[within].tolist())
                of_book += min(text.eojeol, SAMPLE_EOJEOL_PER_BOOK - of_book)
            total += of_book
        lexicon = self.reader.lexicon(revision(self.reader.settings.lexicon))
        ranks = {}
        for spelling, entries in lexicon.by_lemma.items():
            of_spelling = [entry.rank for entry in entries if entry.rank is not None]
            if of_spelling:
                ranks[spelling] = min(of_spelling)
        return word_rates(uses, total, ranks, lexicon.words)
