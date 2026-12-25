"""The state of every part of every section of a book, worked out from what is stored
(docs/preparation.md). Nothing here is stored a second time, so a state cannot go stale.

    done         the part's artefact exists for the text it belongs to
    running      a process holds the lock of the work (rewrite/ahead.py: the writer's lock for a
                 retelling, the meanings lock for the ambiguity answers and records)
    failed       the latest outcome of the piece is a failure (outcomes.py) and the part is not
                 done; the reason is shown
    skipped      by design: the retelling of a book read as written; the ambiguity answers of a
                 book with no term list (there is nothing to ask)
    waiting      a prerequisite is not done
    not_started  none of these

Where each part's "done" comes from:

    term_list   the book's active list (`glossary/active`) reaches the source chapter
    breaks      `books/<book>/breaks/chNN.json` holds ratings of the chapter's present paragraphs
    questions   `rewrites/<book>/reading/prepared/<section id>.json` made with the present
                fingerprint (rewrite/prepared.py), or the section is published (its facts and
                quiz are in its record)
    retelling   the section is in the published rewritten book (`rewrite.json`)
    ambiguity   a record of the section in the rewritten book's `glossary/ambiguity.jsonl`, made
                with the active list, or the section's per-word record (made after the answers)
    record      the per-word record of the section's present text (`books/word_record.py`);
                one made without a model (outcomes.py) says so

The rows of a retold book are its published sections, the sections prepared ahead of it with
the present fingerprint, and the next section when its preparation failed after the book was
last published. Sections not yet cut from their chapter have no row; the chapter parts are
counted per chapter.

A section of a retold book is ready when the parts the reader needs (`parts.READER_NEEDS`) are
done and every section before it is ready (`BookStatus.ready_sections`). A book read as written
is not prepared by this pipeline yet: every chapter is offered, as the app does
(`offered_sections`, the one rule of both), and its parts are not shown.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from leveler.books.blocks import reader_chapters, text_version
from leveler.books.glossary.rewrite_view import rewrite_ambiguity_path, source_run_id
from leveler.books.glossary.store import active_list, glossary_dir
from leveler.books.rewritten import REWRITE_FILE, rewrite_source, rewritten_slug
from leveler.books.word_record import load_record
from leveler.preparation.outcomes import MADE_WITHOUT_MODEL, last_failures, last_outcomes
from leveler.preparation.parts import (
    AMBIGUITY,
    BREAKS,
    CHAPTER_PARTS,
    PARTS,
    PREREQUISITES,
    QUESTIONS,
    READER_NEEDS,
    RECORD,
    RETELLING,
    TERM_LIST,
)
from leveler.stored import read_jsonl

NOT_STARTED = "not_started"
WAITING = "waiting"
RUNNING = "running"
DONE = "done"
FAILED = "failed"
SKIPPED = "skipped"
STATES = (DONE, RUNNING, FAILED, SKIPPED, WAITING, NOT_STARTED)
FINISHED = (DONE, SKIPPED)  # a prerequisite in one of these lets the part after it go on

READING_RUN = "reading"  # rewrite/ahead.py; repeated so this module needs no rewrite code
PREPARED_DIR = "prepared"  # rewrite/prepared.py


@dataclass(frozen=True)
class PartState:
    state: str
    reason: str | None = None  # of a failure: the error; of a record made without a model: why

    def to_json(self) -> dict:
        return {"state": self.state, **({"reason": self.reason} if self.reason else {})}


RECORD_WITHOUT_MODEL = "record made without a model"


@dataclass
class SectionStatus:
    number: int | None  # the section's chapter index in the reader's book; None: not published
    section_id: str | None  # None for a chapter of a book read as written
    source_chapter: int
    parts: dict[str, PartState]
    ready: bool = False

    def to_json(self) -> dict:
        return {
            "number": self.number,
            "id": self.section_id,
            "source_chapter": self.source_chapter,
            "ready": self.ready,
            "parts": {part: state.to_json() for part, state in self.parts.items()},
        }


@dataclass
class BookStatus:
    book: str  # the source book's slug
    reader_book: str  # the book the reader reads: the rewritten copy, or the book itself
    retold: bool
    chapter_states: dict[str, list[PartState]]  # chapter part -> state per source chapter
    sections: list[SectionStatus] = field(default_factory=list)
    writer_at_work: bool = False
    meanings_at_work: bool = False
    term_list_through: int | None = None  # the last source chapter the active list reaches

    @property
    def ready_sections(self) -> int:
        """How many sections from the first are ready: the reader is offered these."""
        count = 0
        for section in self.sections:
            if not section.ready:
                break
            count += 1
        return count

    def counts(self) -> dict[str, dict[str, int]]:
        """part -> state -> how many pieces (chapters for the chapter parts, else sections);
        none for a book read as written (not prepared by the pipeline)."""
        result: dict[str, dict[str, int]] = {}
        if not self.retold:
            return result
        for part in PARTS:
            if part in CHAPTER_PARTS:
                states = Counter(state.state for state in self.chapter_states[part])
            else:
                states = Counter(section.parts[part].state for section in self.sections)
            result[part] = {state: states[state] for state in STATES if states[state]}
        return result

    def to_json(self) -> dict:
        return {
            "book": self.book,
            "reader_book": self.reader_book,
            "retold": self.retold,
            "prepared_by_pipeline": self.retold,
            "source_chapters": len(self.chapter_states[TERM_LIST]),
            "term_list_through": self.term_list_through,
            "writer_at_work": self.writer_at_work,
            "meanings_at_work": self.meanings_at_work,
            "ready_sections": self.ready_sections,
            "counts": self.counts(),
            "sections": [section.to_json() for section in self.sections],
        }


def source_book_of(private_repo: Path, book: str) -> str:
    """The source book of `book` (a source book, or its rewritten copy); raises when there is
    no such book."""
    path = private_repo / "books" / book / "book.md"
    if not path.is_file():
        raise ValueError(f"no book {book!r} in {private_repo / 'books'}")
    source = rewrite_source(path)
    return book if source is None else source.parent.name


def _lock_held(run_dir: Path, writer: bool) -> bool:
    from leveler.rewrite.ahead import a_writer_is_at_work, meanings_are_being_written

    return a_writer_is_at_work(run_dir) if writer else meanings_are_being_written(run_dir)


def _chapter_states(
    source_path: Path, through: int | None, failures: dict
) -> dict[str, list[PartState]]:
    from leveler.rewrite.breaks import has_ratings
    from leveler.rewrite.sections import book_chapters

    states: dict[str, list[PartState]] = {TERM_LIST: [], BREAKS: []}
    for index, chapter in enumerate(book_chapters(source_path)):
        listed = through is not None and index <= through
        rated = has_ratings(source_path.parent, index, chapter.paragraphs)
        for part, done in ((TERM_LIST, listed), (BREAKS, rated)):
            failure = failures.get((part, index))
            if done:
                states[part].append(PartState(DONE))
            elif failure is not None:
                states[part].append(PartState(FAILED, failure["reason"]))
            else:
                states[part].append(PartState(NOT_STARTED))
    return states


def _later_part(
    part: str, done: bool, running: bool, failure: dict | None, parts: dict[str, PartState]
) -> PartState:
    """The state of a section part from what is stored, its lock and its prerequisites."""
    if done:
        return PartState(DONE)
    if running:
        return PartState(RUNNING)
    if failure is not None:
        return PartState(FAILED, failure["reason"])
    if any(parts[needed].state not in FINISHED for needed in PREREQUISITES[part]):
        return PartState(WAITING)
    return PartState(NOT_STARTED)


def book_status(private_repo: Path, book: str) -> BookStatus:
    """The state of every part of `book` (a source book or its rewritten copy) for its reader."""
    source = source_book_of(private_repo, book)
    books_dir = private_repo / "books"
    source_path = books_dir / source / "book.md"
    reader_path = books_dir / rewritten_slug(source) / "book.md"
    retold = (reader_path.parent / REWRITE_FILE).is_file()
    if not retold:
        reader_path = source_path
    active = active_list(glossary_dir(source_path))
    through = None if active is None else active.through_chapter
    failures = last_failures(private_repo, source)
    run_dir = private_repo / "rewrites" / source / READING_RUN
    status = BookStatus(
        source,
        reader_path.parent.name,
        retold,
        _chapter_states(source_path, through, failures),
        writer_at_work=retold and _lock_held(run_dir, writer=True),
        meanings_at_work=retold and _lock_held(run_dir, writer=False),
        term_list_through=through,
    )
    if retold:
        without_model = last_outcomes(private_repo, source, MADE_WITHOUT_MODEL)
        _retold_sections(status, source_path, reader_path, run_dir, failures, without_model)
    else:
        _chapters_as_sections(status, reader_path)
    return status


def _chapter_part(status: BookStatus, part: str, chapter: int) -> PartState:
    states = status.chapter_states[part]
    return states[chapter] if chapter < len(states) else PartState(NOT_STARTED)


def _retold_sections(
    status: BookStatus,
    source_path: Path,
    reader_path: Path,
    run_dir: Path,
    failures: dict,
    without_model: dict,
) -> None:
    import json
    import re

    published_file = reader_path.parent / REWRITE_FILE
    published = json.loads(published_file.read_text(encoding="utf-8"))
    ids = [section["id"] for section in published["sections"]]
    chapters = reader_chapters(reader_path)
    has_list = source_run_id(reader_path) is not None
    answered = {
        record["section"]
        for record in read_jsonl(rewrite_ambiguity_path(reader_path))
        if record["source_run"] == source_run_id(reader_path)
    }
    ahead = _prepared_ahead(source_path, run_dir / PREPARED_DIR, set(ids))
    rows = [*ids, *ahead]
    failed_next = _failed_preparation(failures, published_file, rows)
    if failed_next is not None:
        rows.append(failed_next)
    record_claimed = False  # the meanings lock works on the first section without its record
    retelling_claimed = False  # the writer's lock, on the first prepared section not published
    for number, section_id in enumerate(rows):
        is_published = number < len(ids)
        chapter = int(re.match(r"ch(\d+)-", section_id).group(1))
        parts = {part: _chapter_part(status, part, chapter) for part in (TERM_LIST, BREAKS)}
        prepared = section_id != failed_next
        parts[QUESTIONS] = _later_part(
            QUESTIONS, prepared, False, failures.get((QUESTIONS, section_id)), parts
        )
        running = prepared and not is_published and status.writer_at_work
        running = running and not retelling_claimed
        retelling_claimed |= running
        parts[RETELLING] = _later_part(
            RETELLING, is_published, running, failures.get((RETELLING, section_id)), parts
        )
        recorded = (
            is_published
            and number < len(chapters)
            and has_record(reader_path, number, *chapters[number])
        )
        working = is_published and not recorded and status.meanings_at_work
        working = working and not record_claimed
        record_claimed |= working
        if not has_list:
            parts[AMBIGUITY] = PartState(SKIPPED)
        else:
            parts[AMBIGUITY] = _later_part(
                AMBIGUITY,
                recorded or section_id in answered,
                working,
                failures.get((AMBIGUITY, section_id)),
                parts,
            )
        parts[RECORD] = _later_part(
            RECORD, recorded, working, failures.get((RECORD, section_id)), parts
        )
        if recorded and _made_without_model(reader_path, number, *chapters[number]):
            outcome = without_model.get((RECORD, section_id))
            why = f": {outcome['reason']}" if outcome else ""
            parts[RECORD] = PartState(DONE, RECORD_WITHOUT_MODEL + why)
        status.sections.append(
            SectionStatus(number if is_published else None, section_id, chapter, parts)
        )
    _mark_ready(status)


def _prepared_ahead(source_path: Path, prepared_dir: Path, published: set[str]) -> list[str]:
    """The ids of the sections not yet published whose stored preparation was made with the
    fingerprint the writer has now (a file of an older one, or of a section cut differently
    since, is not the writer's next section's)."""
    import json

    from leveler.books.glossary.reader import ChapterBeyondList, GlossaryRun, names_up_to
    from leveler.rewrite.prepared import current_fingerprint

    names = names_up_to(GlossaryRun.load(source_path))  # as the writer's (`Library.names`)
    current: dict[int, dict | None] = {}
    ahead = []
    for path in sorted(prepared_dir.glob("*.json")) if prepared_dir.is_dir() else []:
        if path.stem in published:
            continue
        chapter = int(path.stem[2:].split("-")[0])
        if chapter not in current:
            try:
                current[chapter] = current_fingerprint(names(chapter))
            except ChapterBeyondList:
                current[chapter] = None
        record = json.loads(path.read_text(encoding="utf-8"))
        if current[chapter] is not None and record["fingerprint"] == current[chapter]:
            ahead.append(path.stem)
    return ahead


def _failed_preparation(failures: dict, published_file: Path, rows: list[str]) -> str | None:
    """The next section whose preparation failed and that has no row: the latest questions
    failure noted after the book was last published (an older one is of a section that was
    published since, or cut differently)."""
    from datetime import UTC, datetime

    # to the second, as the outcome's time is
    published_at = datetime.fromtimestamp(published_file.stat().st_mtime, UTC).replace(
        microsecond=0
    )
    latest = None
    for (part, piece), line in failures.items():
        if part != QUESTIONS or piece in rows:
            continue
        if datetime.fromisoformat(line["time"]) < published_at:
            continue
        if latest is None or line["time"] > latest["time"]:
            latest = line
    return None if latest is None else latest["section"]


def _chapters_as_sections(status: BookStatus, book_path: Path) -> None:
    """A book read as written: each chapter is a row, offered as the app offers it
    (`offered_sections`); its parts are not shown, since the pipeline does not prepare it."""
    chapters = reader_chapters(book_path)
    offered = offered_sections(book_path, chapters)
    for number in range(len(chapters)):
        status.sections.append(SectionStatus(number, None, number, {}, ready=number < offered))


def _made_without_model(book_path: Path, chapter: int, title: str, body: str) -> bool:
    record = load_record(book_path, chapter, text_version(title, body))
    return record is not None and record.model is None


def has_record(book_path: Path, chapter: int, title: str, body: str) -> bool:
    """Whether section `chapter` (its `title` and `body`) of the reader's book at `book_path`
    has the per-word record of this text."""
    return load_record(book_path, chapter, text_version(title, body)) is not None


def ready_prefix(book_path: Path, chapters: list[tuple[str, str]]) -> int:
    """How many sections from the first of the reader's book at `book_path` are ready, given
    its `chapters` (title, body): each is published (it is a chapter of the book) and its text
    has its per-word record, so `READER_NEEDS` are met."""
    count = 0
    for chapter, (title, body) in enumerate(chapters):
        if not has_record(book_path, chapter, title, body):
            break
        count += 1
    return count


def sections_lacking_record(book_path: Path, chapters: list[tuple[str, str]]) -> list[int]:
    """The sections of the retold book at `book_path` (its `chapters`) without the record of
    their present text, in reading order from the first that is not ready: what the meanings
    catch-up makes, by the same test as the ready rule."""
    first = ready_prefix(book_path, chapters)
    return [
        chapter
        for chapter in range(first, len(chapters))
        if not has_record(book_path, chapter, *chapters[chapter])
    ]


def offered_sections(book_path: Path, chapters: list[tuple[str, str]]) -> int:
    """How many sections of the reader's book at `book_path` (its `chapters`), from the first,
    are offered to the reader; the one rule of the app and the status. A retold book: those that
    are ready (`ready_prefix`). A book read as written: every chapter (it is not prepared by the
    pipeline yet)."""
    if rewrite_source(book_path) is None:
        return len(chapters)
    return ready_prefix(book_path, chapters)


def _mark_ready(status: BookStatus) -> None:
    for section in status.sections:
        section.ready = all(section.parts[part].state in FINISHED for part in READER_NEEDS)
