"""Prepare private book chapters and record developer-reading measurements."""

from __future__ import annotations

import hashlib
import json
import logging
import sys
import traceback
from collections.abc import Callable, Hashable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from functools import cached_property, lru_cache, partial
from pathlib import Path
from threading import Lock
from typing import NamedTuple
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from leveler.app.chapter_end import (
    ChapterQuizAnswers,
    ChapterRating,
    ChapterRatings,
    QuizAnswer,
    shown_chapter_end,
)
from leveler.app.dictionary import Dictionary
from leveler.app.passage_flags import PassageFlagBatch, PassageFlags
from leveler.app.settings import AppSettings
from leveler.app.templating import templates
from leveler.app.unit_popups import UnitPopups
from leveler.books.blocks import (
    PAGE_GROUP,
    Block,
    book_title,
    page_group_count,
    section_version,
    split_blocks,
    split_chapters,
)
from leveler.books.glossary.reader import GlossaryRun, shown_units
from leveler.books.glossary.rewrite_view import glossary_files, load_rewrite_glossary
from leveler.books.read_before import READ_BEFORE_FILE, BooksReadBefore, NotAnswered
from leveler.books.rewritten import (
    REWRITE_FILE,
    ChapterEnding,
    chapter_ending,
    english_gloss_spans,
    rewrite_source,
    rewritten_slug,
    section_source_chapter,
    source_book,
)
from leveler.books.slug import is_valid_slug
from leveler.books.word_record import (
    Construction,
    SectionRecord,
    load_record,
    record_revision,
)
from leveler.learner.current_strength import (
    FORECAST_MODEL,
    NoObservations,
    StrengthLearner,
    current_strength,
)
from leveler.learner.observations import Observation
from leveler.learner.own_words import FORECAST_KINDS, as_read, is_own
from leveler.learner.reading_events import (
    BookId,
    ReadingBatch,
    ReadingEvent,
    read_reading_events,
)
from leveler.learner.reading_evidence import (
    MARK_KINDS,
    ReadingEvidence,
    ResolvedSpan,
    reading_evidence,
)
from leveler.learner.reading_pages import (
    PARAGRAPH_SEPARATOR,
    ChapterLayout,
    PageGroup,
    WordPlace,
)
from leveler.learner.repeat_curve import (
    PlacedUnit,
    TextUnits,
    units_before,
)
from leveler.paths import git_commit
from leveler.preparation.books import wanted_books
from leveler.preparation.states import has_record, offered_sections
from leveler.rewrite.ahead import asked_by_section
from leveler.rewrite.chapter_quiz import load_chapter_quiz
from leveler.rewrite.option_lengths import LETTERS
from leveler.scheduling.knowledge_start import START_FILE
from leveler.stored import read_jsonl
from leveler.study.evidence import evidence_answers
from leveler.study.state import KIND_CARRIED_OVER, StudyState
from leveler.study.state import LOG_FILE as STUDY_LOG_FILE
from leveler.text import tags
from leveler.text.analyser import READER_MODEL, Analyser, shared_analyser
from leveler.text.lexicon import glosses
from leveler.text.lexicon.table import Resolved
from leveler.text.resolver import Resolver

router = APIRouter(prefix="/reader")
PRIVATE = {"Cache-Control": "no-store"}
# How far before a section the text is looked at that its words' earlier uses are counted in: more
# than the sections written ahead of the reader are long. Unread text from further back was skipped,
# not read up to (a chapter opened in the middle of a book), and analysing it would take minutes.
TEXT_BEFORE_EOJEOL = 10_000


def revision(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns
    except FileNotFoundError:
        return None


# A section's stored per-word record: (the book's file, the section, the record's revision).
type RecordKey = tuple[str, int, int]


class TappableUnit(NamedTuple):
    """An analysed unit the learner can tap: its span in the block, resolution and kind."""

    start: int
    end: int
    resolved: Resolved
    kind: str  # one of `tags.TAPPABLE_KINDS`
    gloss: str | None = None  # the meaning of an invented term
    # of a name or an invented term: what the book has said of it up to this place
    description: str | None = None
    # from the per-word record of the text (None in a text without one):
    meaning: str | None = None  # its meaning here, or the job of a grammar piece
    construction: Construction | None = None  # the grammar point a grammar piece belongs to


class PageText(NamedTuple):
    """Everything a section's page is built from (`Reader.page_text`)."""

    title: str
    body: str
    # (index, title, body, record) of the chapters before it its words' earlier uses may be in
    before: tuple[tuple[int, str, str, RecordKey | None], ...]
    glossary: GlossaryRun | None
    lexicon_revision: int | None
    # the modification times of the glossary's files when it was loaded: names it across restarts
    glossary_stamp: tuple[int | None, ...]
    record: RecordKey | None  # the section's per-word record as stored (`Reader.record_key`)

    def digest(self) -> str:
        """Identifies the text a page was built from across restarts of the server."""
        identity = [
            self.title,
            self.body,
            self.before,
            self.glossary_stamp,
            self.lexicon_revision,
            self.record,
        ]
        return hashlib.sha256(json.dumps(identity).encode()).hexdigest()


class BuiltPage(NamedTuple):
    """A section's page as last built: from which text and with which learner model."""

    text: PageText
    learner: object  # a StrengthLearner, None (no evidence yet) or FROM_DISK
    data: dict


# The learner of a page read back from disk: whichever model built it, it is not the current
# one, so the page is built again in the background.
FROM_DISK = object()


class BackgroundWork:
    """Runs jobs one at a time off the request threads. A job that is still waiting to start
    is not queued a second time under the same name; a failing job is reported, not raised."""

    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reader-background")
        self.waiting: set[Hashable] = set()
        self.last: Future | None = None
        self.lock = Lock()

    def submit(self, name: Hashable, job: Callable[[], object]) -> None:
        with self.lock:
            if name in self.waiting:
                return
            self.waiting.add(name)
            self.last = self.executor.submit(self.run, name, job)

    def run(self, name: Hashable, job: Callable[[], object]) -> None:
        with self.lock:
            self.waiting.discard(name)  # it starts now: a later request is queued again
        try:
            job()
        except Exception:
            traceback.print_exc()

    def wait(self) -> None:
        """Return when every job submitted so far has run (jobs run in the order submitted)."""
        while True:
            with self.lock:
                last = self.last
            if last is None or last.done():
                return
            last.result()


class Reader:
    """Private Markdown library and its append-only, retry-safe reading log."""

    def __init__(self, settings: AppSettings):
        self.settings = settings
        self.books_dir = settings.private_repo / "books"
        # Real reading feeds the learner; the dev view (testing features) logs apart, never read
        # by the learner, so tests cannot pollute the evidence.
        self.reading_log = ReadingLog(settings.private_repo / "reader")
        self.dev_log = ReadingLog(settings.private_repo / "reader" / "dev")
        self.study_log = self.reading_log.path.parent / STUDY_LOG_FILE
        self.read_before = BooksReadBefore(settings.private_repo / "reader" / READ_BEFORE_FILE)
        self.card_start = self.settings.observations.parent / START_FILE
        self.dictionary = Dictionary(settings.private_repo)  # read on the first lookup
        self.preparation_lock = Lock()
        self.glossary_lock = Lock()
        self.model_lock = Lock()
        self.ready_lock = Lock()
        self.ready_counts: dict[str, tuple[tuple, int]] = {}  # book path -> (files, count)
        self.load_chapters = lru_cache(maxsize=16)(self._load_chapters)
        self.lexicon = lru_cache(maxsize=2)(self._load_lexicon)
        self.load_model = lru_cache(maxsize=1)(self._load_model)
        self.load_block_answers = lru_cache(maxsize=1)(self._load_block_answers)
        self.prepare = lru_cache(maxsize=8)(self._prepare)
        # a section's page analyses the unread sections before it too
        self.analyse_chapter = lru_cache(maxsize=32)(self._analyse_chapter)
        self.resolver = lru_cache(maxsize=4)(self._resolver)
        self.load_glossary = lru_cache(maxsize=4)(self._load_glossary)
        self.resolve_page = lru_cache(maxsize=512)(self._resolve_page)
        self.record_units = lru_cache(maxsize=64)(self._record_units)
        # A section is shown from the copy last built, at once; refitting the learner model on
        # new evidence and building pages with it happen here, behind the reader's back.
        self.background = BackgroundWork()
        self.pages: dict[tuple[str, int], BuiltPage] = {}
        self.fitted = False
        self.last_learner: StrengthLearner | None = None

    @property
    def analyser(self) -> Analyser:
        """The process's one analyser of the reader's model: every reader shares it."""
        return shared_analyser(READER_MODEL)

    @cached_property
    def meanings(self):
        return glosses.reader_meaning_lookup(self.settings.data_dir)

    @cached_property
    def popups(self) -> UnitPopups:
        return UnitPopups(self.meanings, glosses.grammar_definition_lookup(self.settings.data_dir))

    @cached_property
    def analysis_version(self) -> str:
        """Identify the code and lexicon behind the lemmas recorded with each page view."""
        meta = self.lexicon(revision(self.settings.lexicon)).meta or {}
        return f"{git_commit() or 'unknown'};lexicon={meta.get('fingerprint', 'unknown')}"

    def books(self) -> dict[str, Path]:
        root = self.books_dir.resolve()
        return {
            path.parent.name: path
            for path in sorted(self.books_dir.glob("*/book.md"))
            if is_valid_slug(path.parent.name)
            and path.resolve().is_relative_to(root)
            and path.is_file()
        }

    def chapters(self, path: Path):
        modified = revision(path)
        return self.load_chapters(path, modified) if modified is not None else []

    def _load_chapters(self, path: Path, _modified: int):
        if not path.is_file():
            return []
        source = path.read_text(encoding="utf-8")
        return split_chapters(source, book_title(path.parent.name))

    def _load_lexicon(self, _modified: int | None):
        from leveler.cli import load_lexicon

        return load_lexicon(self.settings.lexicon, self.settings.data_dir)

    def _resolver(self, lexicon_revision: int | None) -> Resolver:
        return Resolver(self.analyser, self.lexicon(lexicon_revision))

    def _load_glossary(self, path: Path, _stamp: tuple) -> GlossaryRun | None:
        if rewrite_source(path) is None:
            return GlossaryRun.load(path)
        return load_rewrite_glossary(path)

    def glossary(self, path: Path) -> GlossaryRun | None:
        """The book's active glossary run (reloaded when its files change), or None. The same
        object is returned while nothing changed, so it can key the caches below. A rewritten
        book reads its source book's run, each section the terms up to its source chapter
        (`rewrite_view.py`)."""
        return self.stamped_glossary(path)[0]

    def stamped_glossary(self, path: Path) -> tuple[GlossaryRun | None, tuple[int | None, ...]]:
        """`glossary` and the stamp it was loaded at (the modification times of
        `glossary_files`). One thread at a time, so two threads
        asking at the same stamp get the same object, not a run loaded twice."""
        with self.glossary_lock:
            stamp = tuple(revision(file) for file in glossary_files(path))
            return self.load_glossary(path, stamp), stamp

    def learner(self) -> StrengthLearner | None:
        """Return the cached joint model for the current evidence logs. Of the study
        blocks only tests and first cards are evidence, so a new line about a card fits nothing
        again."""
        settings = self.settings
        # The evidence is read under the lock too: of two calls the later never has the older.
        with self.model_lock:
            model_key = tuple(
                revision(path)
                for path in (
                    settings.lexicon,
                    settings.observations,
                    settings.facts,
                    self.reading_log.path,
                    self.read_before.path,
                )
            )
            self.last_learner = self.load_model(model_key, self.block_answers())
            self.fitted = True
            return self.last_learner

    def block_answers(self) -> tuple[Observation, ...]:
        """The answers in the log of the study blocks that are evidence for the learner model and
        in no quiz log."""
        return self.load_block_answers(revision(self.settings.lexicon), revision(self.study_log))

    def _load_block_answers(
        self, lexicon_revision: int | None, _study_revision: int | None
    ) -> tuple[Observation, ...]:
        study_lines = read_jsonl(self.study_log)
        self.require_earlier_log_gone(study_lines)
        state = StudyState.from_lines(study_lines)
        return evidence_answers(state, self.lexicon(lexicon_revision).words)

    def require_earlier_log_gone(self, study_lines: Sequence[dict]) -> None:
        """Raises ValueError when the study log holds the carried-over lines of an earlier log
        that is still in its place beside it: a conversion that was not finished."""
        for line in study_lines:
            if line["kind"] != KIND_CARRIED_OVER:
                continue
            earlier = self.study_log.with_name(line["earlier_log"])
            if earlier.is_file():
                raise ValueError(
                    f"{self.study_log} already holds the answers of {earlier}: move that file away"
                )

    def learner_at_hand(self) -> StrengthLearner | None:
        """The model fitted last, without waiting for a fit on newer evidence (the first call
        fits). The study blocks choose with it."""
        return self.last_learner if self.fitted else self.learner()

    def page(self, path: Path, chapter: int, title: str, body: str) -> dict:
        """A section's analysed page with the learner's forecasts. The copy built last for
        this text is returned at once, and brought up to the current learner model in the
        background: what the reader sees may be one model behind, never one wait behind. A page
        with no copy is built with the model fitted last, and without forecasts while the first
        fit since the server started is still running (it takes minutes when early evidence has
        changed): a page never waits for a fit."""
        book = path.parent.name
        text = self.page_text(path, chapter, title, body)
        built = self.page_in_memory(book, chapter, text)
        if built is None:
            # Under the lock a build holds: a page being built now is finished and found in
            # memory, not read back from the file that build has just written.
            with self.preparation_lock:
                built = self.page_in_memory(book, chapter, text) or self.saved_page(
                    path, chapter, text
                )
        if built is None:
            built = self.build_page(path, chapter, text, self.last_learner)
        self.prepare_ahead(book, chapter)
        return built.data

    def page_in_memory(self, book: str, chapter: int, text: PageText) -> BuiltPage | None:
        """The section's page as built or loaded last, if it is of this text."""
        built = self.pages.get((book, chapter))
        return built if built is not None and built.text == text else None

    def page_text(self, path: Path, chapter: int, title: str, body: str) -> PageText:
        """Everything a section's page is built from: its title and body, the (index, title,
        body) of each chapter before it that lies within `TEXT_BEFORE_EOJEOL` of its start (their
        words may count as earlier uses), the glossary run (and the stamp it was loaded at) and the
        lexicon revision."""
        chapters = self.chapters(path)
        before: list[tuple[int, str, str]] = []
        length = 0
        for index in range(min(chapter, len(chapters)) - 1, -1, -1):
            if length >= TEXT_BEFORE_EOJEOL:
                break
            earlier_title, earlier_body = chapters[index]
            before.insert(0, (index, earlier_title, earlier_body, self.record_key(path, index)))
            length += page_group_count(earlier_body, earlier_title)
        glossary, glossary_stamp = self.stamped_glossary(path)
        lexicon_revision = revision(self.settings.lexicon)
        return PageText(
            title,
            body,
            tuple(before),
            glossary,
            lexicon_revision,
            glossary_stamp,
            self.record_key(path, chapter),
        )

    def has_record(self, path: Path, chapter: int) -> bool:
        """Whether the present text of section `chapter` of the book at `path` has its
        per-word record (`books/word_record.py`)."""
        title, body = self.chapters(path)[chapter]
        return has_record(path, chapter, title, body)

    def ready_sections(self, path: Path) -> int:
        """How many sections of the book at `path`, from the first, are offered to the reader
        (`preparation.states.offered_sections`, the rule the status shows). Cached on the book's
        text, its section list (whether it is a reader's book of the pipeline) and its records'
        files."""
        chapters = self.chapters(path)
        records = tuple(record_revision(path, i) for i in range(len(chapters)))
        key = (revision(path), revision(path.parent / REWRITE_FILE), records)
        with self.ready_lock:
            cached = self.ready_counts.get(str(path))
            if cached is not None and cached[0] == key:
                return cached[1]
        count = offered_sections(path, chapters)
        with self.ready_lock:
            self.ready_counts[str(path)] = (key, count)
        return count

    def record_key(self, path: Path, chapter: int) -> RecordKey | None:
        """Names the per-word record stored for section `chapter` of the book at `path`, as it
        is now (None without one)."""
        stored = record_revision(path, chapter)
        return None if stored is None else (str(path), chapter, stored)

    def _record_units(
        self, record: RecordKey, text_version: str, lexicon_revision
    ) -> dict[str, TappableUnit] | None:
        """word id -> the tappable unit of each position of the record `record` names, when it
        (or a record kept from an earlier text of the section) is of the text `text_version`;
        None when that text has no record. No analyser runs."""
        path, chapter, _ = record
        found = load_record(Path(path), chapter, text_version)
        return None if found is None else self.units_of_record(found, lexicon_revision)

    def units_of_record(self, record: SectionRecord, lexicon_revision) -> dict[str, TappableUnit]:
        """word id -> the tappable unit of each position of a per-word record."""
        lexicon = self.lexicon(lexicon_revision)
        return {
            word_id: TappableUnit(
                int(word_id.split(":")[1]),
                unit.end,
                unit.resolved(lexicon),
                unit.tappable_kind,
                unit.gloss,
                unit.description,
                unit.meaning,
                unit.construction,
            )
            for word_id, unit in record.units.items()
        }

    def page_file(self, book: str, chapter: int) -> Path:
        return self.settings.cache_dir / "reader-pages" / f"{book}-{chapter}.json"

    def saved_page(self, path: Path, chapter: int, text: PageText) -> BuiltPage | None:
        """The page saved by an earlier run of the server, if it was built from this text. It
        is shown at once after a restart; it may come from older code or an older model, and
        is built again in the background like every page."""
        book = path.parent.name
        try:
            saved = json.loads(self.page_file(book, chapter).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if saved.get("text") != text.digest():
            return None
        built = BuiltPage(text, FROM_DISK, saved["data"])
        self.pages[book, chapter] = built
        return built

    def warm_up(self) -> None:
        """At startup, in the background: fit the learner model and build the section last
        read and the one after it, so the first page opened does not wait for either."""
        with self.reading_log.lock:
            last_views = list(self.reading_log.history.last_views.values())
        self.background.submit("model", self.learner)
        for view in sorted(last_views, key=lambda event: event.time)[-1:]:
            self.prepare_ahead(view.book, view.chapter)
            self.prepare_ahead(view.book, view.chapter + 1)

    def prepare_ahead(self, book: str, chapter: int) -> None:
        """Have the section's page built with the current learner model, in the background."""
        self.background.submit(("page", book, chapter), partial(self.refresh_page, book, chapter))

    def refresh_page(self, book: str, chapter: int) -> None:
        """Build the section's page unless the stored copy is of this text and this model."""
        path = self.books().get(book)
        chapters = self.chapters(path) if path else []
        if not 0 <= chapter < len(chapters):
            return
        title, body = chapters[chapter]
        text = self.page_text(path, chapter, title, body)
        learner = self.learner()
        built = self.pages.get((book, chapter))
        if built is None or built.text != text or built.learner is not learner:
            self.build_page(path, chapter, text, learner)

    def build_page(
        self, path: Path, chapter: int, text: PageText, learner: StrengthLearner | None
    ) -> BuiltPage:
        book = path.parent.name
        with self.preparation_lock:  # also: one writer of the page's file at a time
            data = self.prepare(
                book,
                chapter,
                text.title,
                text.body,
                text.before,
                text.glossary,
                text.lexicon_revision,
                learner,
                text.record,
            )
            built = BuiltPage(text, learner, data)
            self.pages[book, chapter] = built
            file = self.page_file(book, chapter)
            file.parent.mkdir(parents=True, exist_ok=True)
            # The digest of the text the page was built from, not of the files as they are
            # now: a glossary changed during the build must not have this page as its own.
            saved = {"text": text.digest(), "data": data}
            # A name of its own: another server (or test app) may write the same page now.
            temporary = file.with_name(f"{file.name}.{uuid4().hex}.writing")
            temporary.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
            temporary.replace(file)  # a reader of the file never sees half of it
        return built

    def _load_model(
        self, modifications: tuple[int | None, ...], tests: tuple[Observation, ...]
    ) -> StrengthLearner | None:
        settings = self.settings
        try:
            with self.reading_log.lock:
                events = read_reading_events(self.reading_log.path)
            return current_strength(
                self.lexicon(modifications[0]),
                settings.observations,
                settings.facts,
                settings.cache_dir,
                events,
                self.units_of_shown_page,
                tests,
                self.read_before,
            )
        except NoObservations:
            return None

    def chapter_data(
        self, path: Path, chapter: int, title: str, body: str, log: ReadingLog | None = None
    ):
        """A chapter as the reader shows it, with the bookmark, the marks and the answers at a
        source chapter's end of `log` (real reading unless given)."""
        log = log or self.reading_log
        book = path.parent.name
        data = self.page(path, chapter, title, body)
        with log.lock:
            position, marks, checks = log.history.chapter(book, chapter, data["version"])
        marks, checks = marks_on_current_units(data["layout"]["words"], marks, checks)
        return {
            **data,
            "book": book,
            "chapter": chapter,
            "position": position,
            "marks": marks,
            "checks": checks,
            "chapter_end": self.chapter_end(path, chapter, log),
        }

    def chapter_end(self, path: Path, section: int, log: ReadingLog) -> dict | None:
        """What is asked when the reader turns past section `section` of the book at `path`
        (`chapter_end.shown_chapter_end`): None unless a source chapter ends with it, and for a
        section that `log` shows was asked a quiz or a rating of its own."""
        ending = chapter_ending(path, section)
        book = path.parent.name
        if ending is None or (book, ending.section_id) in asked_by_section(log.path.parent):
            return None
        quiz = load_chapter_quiz(rewrite_source(path).parent, ending.source_chapter)
        answered = log.quizzes.answers(book, quiz["id"]) if quiz else {}
        return shown_chapter_end(quiz, answered, log.ratings.rated(book, ending.source_chapter))

    def what_follows(self, path: Path, chapter: int) -> str:
        """What comes after section `chapter` of the reader's book at `path`: "written" (the
        next section is ready), "not_written_yet" (the next section is not ready yet: published
        without its record, or not written while the source has later chapters) or "unknown"
        (written up to the source's last chapter; the source may still have sections of it
        left). Cheap: it reads the section list, the records' files and the source's chapter
        count, and plans nothing."""
        if chapter + 1 < self.ready_sections(path):
            return "written"
        source = rewrite_source(path)
        if source is None:
            raise ValueError(f"{path} is not a reader's book of the pipeline")
        if chapter + 1 < len(self.chapters(path)):
            return "not_written_yet"  # published, its record not written yet
        source_chapters = len(self.chapters(source))
        if section_source_chapter(path, chapter) < source_chapters - 1:
            return "not_written_yet"
        return "unknown"

    def measurements(self) -> list[ReadingEvidence]:
        """Materialize evidence from a consistent read of the append-only log."""
        with self.reading_log.lock:
            events = read_reading_events(self.reading_log.path)
        return reading_evidence(events, self.units_of_shown_page)

    def measurements_by_spelling(self) -> list[ReadingEvidence]:
        """`measurements` with each word named by its spelling: what the bare quiz, which shows
        a spelling alone, matches its items against. A book's own words are never quiz items and
        are left out: one may be spelled as a word of the dictionary."""
        index = self.lexicon(revision(self.settings.lexicon)).words
        return [
            replace(item, word=index.headword(item.word))
            for item in self.measurements()
            if not is_own(item.word)
        ]

    def units_of_shown_page(self, shown: ReadingEvent) -> list[ResolvedSpan]:
        """The tappable units of the page a "shown" event logged (the `PageResolver` of
        reading evidence): its stored context resolved with the current analysis, excluding
        the book's names."""
        path = self.books().get(shown.book)
        lexicon_revision = revision(self.settings.lexicon)
        record = self.record_key(path, shown.chapter) if path else None
        if record is not None:
            units = self.record_units(record, shown.version, lexicon_revision)
            if units is not None:
                return recorded_spans(shown, units)
        glossary = self.glossary(path) if path else None
        return self.resolve_page(shown.context_text, glossary, lexicon_revision)

    def _resolve_page(self, context_text: str, glossary, lexicon_revision) -> list[ResolvedSpan]:
        """Analyse a stored page context paragraph by paragraph, as the chapter analysis does
        (a paragraph is read with the terms of the step it lies in)."""
        paragraphs = context_text.split(PARAGRAPH_SEPARATOR)
        # Stored text is analysed as is (it may hold markup or headings from older splitting).
        blocks = [Block(paragraph, scored=True) for paragraph in paragraphs]
        with self.preparation_lock:
            steps = [glossary.step_of_text.get(p) if glossary else None for p in paragraphs]
            analysed = self.analyse_blocks(blocks, glossary, steps, lexicon_revision)
        resolved = []
        offset = 0
        for paragraph, words in zip(paragraphs, analysed, strict=True):
            resolved.extend(
                ResolvedSpan(
                    offset + unit.start,
                    offset + unit.end,
                    unit.resolved.lemma,
                    unit.kind,
                    unit.resolved,
                    unit.resolved.word,
                )
                for unit in words
            )
            offset += len(paragraph) + len(PARAGRAPH_SEPARATOR)
        return resolved

    def rendered_chapter(self, book: str, chapter: int, from_record: bool = True):
        """The analysed rendering of a chapter of the current book file, if it exists: its
        units from the text's per-word record when it has one; with `from_record` false, as
        code alone analyses the text (what a record is made from)."""
        path = self.books().get(book)
        chapters = self.chapters(path) if path else []
        if not 0 <= chapter < len(chapters):
            return None
        title, body = chapters[chapter]
        record = self.record_key(path, chapter) if from_record else None
        with self.preparation_lock:
            return self.analyse_chapter(
                chapter, title, body, self.glossary(path), revision(self.settings.lexicon), record
            )

    def content_forecasts(
        self,
        book: str,
        chapter_index,
        title,
        body,
        before,
        glossary,
        lexicon_revision,
        learner: StrengthLearner,
        record: RecordKey | None = None,
    ) -> dict[str, float]:
        """The no-tap forecast of each content unit and each name of a chapter (word id ->
        probability): the one scoring of the reader page. No tap means the gloss stays closed
        (neither a lookup nor a check), so 1 - forecast is the chance of a gloss opening. A
        unit's earlier uses are counted in this chapter, in the ones before it (`before`, from
        `page_text`) and in what `learner` knows was read (`StrengthLearner.forecast_reading`).
        `record` and the fourth item of each of `before`: the section's stored per-word record
        (`record_key`)."""

        def placed(index, *text, stored):
            analysed = self.analyse_chapter(index, *text, glossary, lexicon_revision, stored)
            units = placed_units(analysed, partial(as_read, book=book))
            return units.with_read(learner.read.groups(book, index))

        # nearest first, and analysed only as far back as the counts reach
        earlier = (placed(*text, stored=stored) for *text, stored in reversed(before))
        chapter = self.analyse_chapter(
            chapter_index, title, body, glossary, lexicon_revision, record
        )
        keys = [key for key, unit in chapter["units"].items() if unit.kind in FORECAST_KINDS]
        own = placed(chapter_index, title, body, stored=record)
        no_tap = learner.forecast_reading(units_before(earlier), own.units, book)
        return dict(zip(keys, no_tap, strict=True))

    def _prepare(
        self,
        book: str,
        chapter_index,
        title,
        body,
        before,
        glossary,
        lexicon_revision,
        learner: StrengthLearner | None,
        record: RecordKey | None = None,
    ):
        chapter = self.analyse_chapter(
            chapter_index, title, body, glossary, lexicon_revision, record
        )
        units = chapter["units"]
        baselines = {}
        if learner is not None:
            baselines = self.content_forecasts(
                book,
                chapter_index,
                title,
                body,
                before,
                glossary,
                lexicon_revision,
                learner,
                record,
            )
        words = {}
        for key, unit in units.items():
            popup = self.popups.popup(unit.kind, unit.resolved, unit.gloss, unit.description)
            baseline = baselines.get(key)
            words[key] = {
                "lemma": unit.resolved.lemma,
                "word": unit.resolved.word or None,
                "kind": unit.kind,
                "label": popup.label,
                "meanings": popup.meanings,
                "meaning_found": popup.meaning_found,
                "description": unit.description is not None,
                "baseline": baseline,
            }
        paragraphs = [
            dict(content_tokens=0, expected_lookups=0.0 if learner else None)
            for _ in chapter["paragraphs"]
        ]
        for key, unit in units.items():
            row = paragraphs[int(key.split(":")[0])]
            row["content_tokens"] += unit.kind == tags.KIND_CONTENT
            if words[key]["baseline"] is not None:  # of a content word or a name
                row["expected_lookups"] += 1 - words[key]["baseline"]
        difficulty = {
            "expected_lookups": sum(row["expected_lookups"] for row in paragraphs)
            if learner
            else None,
            "content_tokens": sum(row["content_tokens"] for row in paragraphs),
            "paragraphs": paragraphs,
        }
        paragraph_texts, groups, word_places = chapter["layout"]
        layout = {
            "separator": PARAGRAPH_SEPARATOR,
            "paragraphs": [{"text": text, "length": len(text)} for text in paragraph_texts],
            "groups": [{"paragraph": g.paragraph, "start": g.start, "end": g.end} for g in groups],
            "words": {
                word: {
                    "paragraph": place.paragraph,
                    "start": place.start,
                    "end": place.end,
                    "surface": paragraph_texts[place.paragraph][place.start : place.end],
                }
                for word, place in word_places.items()
            },
        }
        constructions = {
            key: {"form": unit.construction.form, "group": list(unit.construction.group)}
            for key, unit in units.items()
            if unit.construction is not None
            and all(member in units for member in unit.construction.group)
        }
        return {
            "version": chapter["version"],
            "paragraphs": chapter["paragraphs"],
            "words": words,
            # what the per-word record says of each position in this passage: `context`, word
            # id -> the meaning of a word or the job of a grammar piece here (a name's or an
            # invented word's text is in its popup's own lines); `constructions`,
            # grammar word id -> the form and the word ids of the grammar point it belongs to
            # (tapped and shown as one), when every piece of it is on the page
            "context": {
                key: unit.meaning
                for key, unit in units.items()
                if unit.meaning is not None
                and unit.kind != tags.KIND_NAME
                and (unit.construction is None or key in constructions)
            },
            "constructions": constructions,
            "layout": layout,
            "analysis_version": self.analysis_version,
            "difficulty": difficulty,
            "baseline_model": FORECAST_MODEL if learner else None,
        }

    def placed_content_once(
        self, chapter_index, title, body, glossary, lexicon_revision, record=None
    ) -> TextUnits:
        """The content units alone (no names) of a chapter in reading order, each on its page
        group. The chapter is not about to be shown: a whole book analysed this way does not push
        the sections being read out of memory."""
        return placed_units(
            self._analyse_chapter(chapter_index, title, body, glossary, lexicon_revision, record),
            lambda resolved, kind: resolved if kind == tags.KIND_CONTENT else None,
        )

    def analyse_blocks(
        self, blocks: list[Block], glossary: GlossaryRun | None, steps, lexicon_revision
    ):
        """The tappable units of each block (`TappableUnit`), in order. `steps`: the step of
        the glossary run each block lies in (None: all its terms), as long as `blocks`.

        The one place a paragraph becomes units: the chapter analysis, the page snapshots built
        from it and the re-resolution of stored page contexts all use it. Every unit except
        punctuation, numbers and symbols is tappable. Blocks that are not scored (headings,
        contents, images) are shown but have no units.
        """
        base = self.resolver(lexicon_revision)
        analysed = []
        for block, step in zip(blocks, steps, strict=True):
            units = []
            cursor = 0
            shown = shown_units(block.text, base, glossary, step) if block.scored else []
            glosses = english_gloss_spans(block.text)
            for shown_unit in shown:
                resolved = shown_unit.resolved
                unit = resolved.unit
                kind = unit.tappable_kind
                if kind is None:
                    continue
                start = max(cursor, min(m.start for m in unit.morphs))
                end = max(m.end for m in unit.morphs)
                if start >= end or any(left <= start < right for left, right in glosses):
                    continue
                units.append(
                    TappableUnit(
                        start, end, resolved, kind, shown_unit.gloss, shown_unit.description
                    )
                )
                cursor = end
            analysed.append(units)
        return analysed

    def _analyse_chapter(self, chapter_index, title, body, glossary, lexicon_revision, record=None):
        """The units, layout and rendering of a chapter's text: from its per-word record when
        `record` names one of this text (`record_units`), else by analysing it."""
        blocks = [block for block in split_blocks(body, title) if not block.image]
        paragraphs = [block.text for block in blocks]
        version = section_version(title, paragraphs)
        recorded = None
        if record is not None:
            recorded = self.record_units(record, version, lexicon_revision)
        if recorded is not None:
            analysed = [[] for _ in blocks]
            for word_id, unit in recorded.items():
                analysed[int(word_id.split(":")[0])].append(unit)
        else:
            steps = [
                glossary.step_of_scored_block(chapter_index, number)
                if glossary and block.scored
                else None
                for number, block in enumerate(blocks)
            ]
            analysed = self.analyse_blocks(blocks, glossary, steps, lexicon_revision)
        units = {}
        places = {}
        rendered = []
        groups = []
        for number, block_units in enumerate(analysed):
            paragraph = paragraphs[number]
            spans = {}
            for unit in block_units:
                word_id = f"{number}:{unit.start}"
                units[word_id] = unit
                places[word_id] = WordPlace(number, unit.start, unit.end)
                spans[unit.start] = (unit.end, word_id)
            paragraph_groups = []
            glosses = english_gloss_spans(paragraph)
            for match in PAGE_GROUP.finditer(paragraph):  # as books.blocks numbers them
                start, end = match.span()
                group_words = tuple(
                    spans[offset][1] for offset in range(start, end) if offset in spans
                )
                groups.append(PageGroup(number, start, end, group_words))
                paragraph_groups.append(
                    flag_glosses(group_pieces(paragraph, start, end, spans), start, glosses)
                )
            rendered.append(paragraph_groups)
        return {
            "version": version,
            "paragraphs": rendered,
            "units": units,
            "layout": ChapterLayout(paragraphs, groups, places),
        }


def placed_units(chapter: dict, chosen: Callable[[Resolved, str], Resolved | None]) -> TextUnits:
    """The units of an analysed chapter, each on its page group, none read: what `chosen` makes of
    each unit and its kind, without those it makes None of."""
    layout = chapter["layout"]
    group_of = layout.group_of
    found = (
        (chosen(unit.resolved, unit.kind), group_of[key]) for key, unit in chapter["units"].items()
    )
    units = tuple(PlacedUnit(unit, group, read=False) for unit, group in found if unit is not None)
    return TextUnits(units, len(layout.groups))


def group_pieces(paragraph: str, start: int, end: int, spans: dict[int, tuple[int, str]]):
    """One whitespace group as [text, word id or None] pieces: each unit in `spans` (start ->
    (end, word id)) is a piece of its own, the text between them has no id."""
    pieces = []
    for offset in range(start, end):
        if offset not in spans:
            continue
        unit_end, word_id = spans[offset]
        if start < offset:
            pieces.append([paragraph[start:offset], None])
        pieces.append([paragraph[offset : min(unit_end, end)], word_id])
        start = unit_end
    if start < end:
        pieces.append([paragraph[start:end], None])
    return pieces


def flag_glosses(pieces: list[list], start: int, glosses: list[tuple[int, int]]) -> list[list]:
    """Split the pieces of a group starting at `start` at the edges of English glosses, and
    add a third element, True, to each piece inside one (the reader styles them)."""
    if not glosses:
        return pieces
    flagged = []
    offset = start
    for text, word in pieces:
        end = offset + len(text)
        edges = {offset, end} | {e for span in glosses for e in span if offset < e < end}
        cuts = sorted(edges)
        for left, right in zip(cuts, cuts[1:], strict=False):
            piece = [text[left - offset : right - offset], word]
            if any(g_start <= left < g_end for g_start, g_end in glosses):
                piece.append(True)
            flagged.append(piece)
        offset = end
    return flagged


class ReadingLog:
    """One append-only reading log (`events.jsonl`), the events it refused, the chapters' ratings
    and quiz answers and the flagged passages, in one directory, with the bookmarks and marks
    restored from it."""

    def __init__(self, directory: Path):
        self.path = directory / "events.jsonl"
        self.refused_path = directory / "refused_events.jsonl"
        self.quizzes = ChapterQuizAnswers(directory)
        self.ratings = ChapterRatings(directory)
        self.flags = PassageFlags(directory)
        self.lock = Lock()

    @cached_property
    def history(self) -> ReadingHistory:
        history = ReadingHistory()
        for event in read_reading_events(self.path):
            history.apply(event)
        return history

    def refuse(self, refused: list[tuple[dict, str]]):
        """Keep events the log cannot accept in `refused_events.jsonl`, with the reason, for a
        one-time conversion; say so on the console."""
        if not refused:
            return
        with self.lock:
            self.refused_path.parent.mkdir(parents=True, exist_ok=True)
            with self.refused_path.open("a", encoding="utf-8") as file:
                for fields, reason in refused:
                    entry = {"received": datetime.now(UTC).isoformat(), "reason": reason}
                    file.write(json.dumps({**entry, "event": fields}, ensure_ascii=False) + "\n")
        print(f"set aside {len(refused)} reading events in {self.refused_path}", file=sys.stderr)

    def append(self, events: list[ReadingEvent]):
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            history = self.history
            with self.path.open("a", encoding="utf-8") as file:
                for event in events:
                    if event.id not in history.ids:
                        file.write(event.model_dump_json(exclude_none=True) + "\n")
                        file.flush()
                        history.apply(event)


class ReadingHistory:
    """Restore bookmarks and visual marks from the same log used for measurements."""

    def __init__(self):
        self.ids = set()
        self.last_views = {}
        self.positions = {}
        self.marks = {}

    def apply(self, event: ReadingEvent):
        self.ids.add(event.id)
        chapter = (event.book, event.chapter, event.version)
        if event.kind == "shown":
            previous = self.positions.get(chapter)
            if previous is None or event.time >= previous.time:
                self.positions[chapter] = event
            last = self.last_views.get(event.book)
            if last is None or event.time >= last.time:
                self.last_views.pop(event.book, None)
                self.last_views[event.book] = event
        if event.word is not None and event.kind in MARK_KINDS and not event.attachment_tap:
            word_events = self.marks.setdefault(chapter, {})
            for word in event.construction or [event.word]:  # a grammar point marks every unit
                previous = word_events.get(word)
                if previous is None or event.time >= previous.time:
                    word_events[word] = event

    def chapter(self, book: str, index: int, version: str):
        chapter = (book, index, version)
        position = self.positions.get(chapter)
        last = self.marks.get(chapter, {})
        marked = sorted(word for word, event in last.items() if event.kind == "tap")
        checked = sorted(word for word, event in last.items() if event.kind == "check")
        return position.start if position else 0, marked, checked


def marks_on_current_units(
    places: dict[str, dict], marked: list[str], checked: list[str]
) -> tuple[list[str], list[str]]:
    """The stored marks of a section as marks on its units of today: (tapped, checked) word ids.

    `places`: word id -> the paragraph, start and end of each current unit. A mark is stored
    under the word id of its day; when the analysis has changed since, the unit that now
    holds that position carries it, and a position in no unit carries none. A unit is tapped
    if any mark in it is a tap, else checked, as reading evidence counts it (`unit_outcomes`)."""
    unit_at = {
        (place["paragraph"], offset): word
        for word, place in places.items()
        for offset in range(place["start"], place["end"])
    }

    def units(word_ids: list[str]) -> set[str]:
        positions = (tuple(int(part) for part in word.split(":")) for word in word_ids)
        return {unit_at[position] for position in positions if position in unit_at}

    tapped = units(marked)
    return sorted(tapped), sorted(units(checked) - tapped)


def recorded_spans(shown: ReadingEvent, units: dict[str, TappableUnit]) -> list[ResolvedSpan]:
    """The units of the per-word record of the text a page showed, as spans in the page's
    stored context: every recorded unit of each paragraph the page logged a word of. A logged
    word id is "<paragraph>:<offset>", so its logged span says where its paragraph starts in
    the context."""
    starts: dict[int, int] = {}
    for word_id, (start, _) in shown.spans.items():
        paragraph, offset = (int(part) for part in word_id.split(":"))
        starts.setdefault(paragraph, start - offset)
    spans = []
    for word_id, unit in units.items():
        start = starts.get(int(word_id.split(":")[0]))
        if start is not None:
            spans.append(
                ResolvedSpan(
                    start + unit.start,
                    start + unit.end,
                    unit.resolved.lemma,
                    unit.kind,
                    unit.resolved,
                    unit.resolved.word,
                )
            )
    return spans


def reading_log_of(request: Request) -> ReadingLog:
    """The dev view (/dev/reader) logs apart from real reading (/reader)."""
    reader = request.app.state.reader
    return reader.dev_log if request.url.path.startswith("/dev/") else reader.reading_log


class ReadBeforeAnswer(BaseModel):
    """Whether the reader had read the book before, in any language."""

    read_before: bool


@router.get("")
def library(request: Request):
    reader = request.app.state.reader
    log = reading_log_of(request)
    dev = log is reader.dev_log
    books = {}  # the reader's books of the pipeline (retold or as written), in both views
    with log.lock:
        last_views = log.history.last_views.copy()
    for book, path in reader.books().items():
        if rewrite_source(path) is None:
            continue  # a source, or a book read chapter by chapter once: never offered
        # only the sections that are ready: a section is offered once its record exists
        titles = [title for title, _ in reader.chapters(path)][: reader.ready_sections(path)]
        last_view = last_views.get(book)
        if not titles and last_view is None:
            continue  # a book with a reading position stays, its place kept until it is ready
        books[book] = {
            "answered": reader.read_before.answer(book) is not None,
            "title": book_title(book),
            "chapters": titles,
            # kept when beyond the sections ready now: the reader waits there, not at the start
            "resume": last_view.chapter if last_view else None,
            "first": next((i for i, title in enumerate(titles) if title.startswith("프롤로그")), 0),
        }
    # A book chosen for reading is not written before the reader was asked whether they had read it
    # (preparation/states.py), so it is offered before it has a section, to be asked.
    for source in wanted_books(reader.settings.private_repo):
        book = rewritten_slug(source)
        if book not in books and reader.read_before.answer(book) is None:
            books[book] = {
                "answered": False,
                "title": book_title(book),
                "chapters": [],
                "resume": None,
                "first": 0,
            }
    # Prefer the later log entry when two views have the same timestamp.
    recently_read = [event for book, event in reversed(last_views.items()) if book in books]
    active = max(recently_read, key=lambda event: event.time).book if recently_read else None
    return templates.TemplateResponse(
        request,
        "reader.html",
        {"data": {"books": books, "active": active}, "dev": dev},
        headers=PRIVATE,
    )


@router.get("/books/{book}/chapters/{chapter}")
def get_chapter_data(request: Request, book: BookId, chapter: int):
    reader = request.app.state.reader
    path = reader.books().get(book)
    chapters = reader.chapters(path) if path else []
    ready = reader.ready_sections(path) if path else 0
    if not 0 <= chapter < ready:  # a section that is not ready is not served
        raise HTTPException(status_code=404, detail="Chapter unavailable")
    if reader.read_before.answer(book) is None:  # no page is forecast, or shown, without it
        raise HTTPException(status_code=409, detail=str(NotAnswered(book)))
    title, body = chapters[chapter]
    data = reader.chapter_data(path, chapter, title, body, reading_log_of(request))
    reader.prepare_ahead(book, chapter + 1)  # the next section is ready before it is asked for
    # The titles of the sections ready so far: the page learns of one made ready while it is open.
    data["chapters"] = [title for title, _ in chapters[:ready]]
    data["following"] = reader.what_follows(path, chapter)
    return JSONResponse(data, headers=PRIVATE)


@router.post("/books/{book}/read-before")
def answer_read_before(request: Request, book: BookId, answer: ReadBeforeAnswer):
    """Store whether the reader had read the book before; its preparation goes on with it. An
    answer stored earlier (given on another device) stands, and is the one returned."""
    reader = request.app.state.reader
    if reading_log_of(request) is reader.dev_log:
        detail = "The dev view stores no answer of the reader: answer in the reading view"
        raise HTTPException(status_code=403, detail=detail)
    source = source_book(book)
    if source not in reader.books():
        raise HTTPException(status_code=404, detail="Book unavailable")
    stored = reader.read_before.record(source, answer.read_before, datetime.now(UTC))
    request.app.state.preparer.page_shown(source)
    return JSONResponse({"read_before": stored}, headers=PRIVATE)


def _chapter_ending(request: Request, book: str, section: int) -> tuple[Path, ChapterEnding]:
    """The path of `book` and the source chapter that ends with its section `section`; 404 when
    none does."""
    path = request.app.state.reader.books().get(book)
    ending = chapter_ending(path, section) if path else None
    if ending is None:
        raise HTTPException(status_code=404, detail="No chapter ends here")
    return path, ending


@router.post("/books/{book}/chapters/{chapter}/quiz")
def answer_quiz(request: Request, book: BookId, chapter: int, answer: QuizAnswer):
    """Grade and log one answer to the quiz of the source chapter that ends with section
    `chapter`; returns the key."""
    path, ending = _chapter_ending(request, book, chapter)
    quiz = load_chapter_quiz(rewrite_source(path).parent, ending.source_chapter)
    if quiz is None or quiz["id"] != answer.quiz:
        raise HTTPException(status_code=404, detail="Quiz unavailable")
    if not 0 <= answer.question < len(quiz["questions"]):
        raise HTTPException(status_code=404, detail="Question unavailable")
    if answer.choice is not None and answer.choice not in LETTERS:
        raise HTTPException(status_code=422, detail="Choice must be A-E or null")
    line = reading_log_of(request).quizzes.record(book, ending.source_chapter, quiz, answer)
    return JSONResponse({"key": line.key, "correct": line.correct, "id": line.id}, headers=PRIVATE)


@router.post("/books/{book}/chapters/{chapter}/rating")
def rate_chapter(request: Request, book: BookId, chapter: int, rating: ChapterRating):
    """Log the answers to "How was it?" (ease and enjoyment, 1 to 5) about the source chapter
    that ends with section `chapter`; returns the rating that stands, the chapter's first."""
    _, ending = _chapter_ending(request, book, chapter)
    line = reading_log_of(request).ratings.record(book, ending.source_chapter, rating)
    return JSONResponse({"ease": line.ease, "enjoyment": line.enjoyment}, headers=PRIVATE)


def last_shown(reader: Reader) -> dict[str, datetime]:
    """Each book shown -> when it was last shown."""
    with reader.reading_log.lock:
        return {book: event.time for book, event in reader.reading_log.history.last_views.items()}


def prepare_on_page_view(books: dict, preparer, book: str) -> None:
    """A page of `book` (of `books`: slug -> path) was shown: its preparation is checked in
    the preparer's thread (app/preparer.py), never in this request."""
    try:
        path = books.get(book)
        if path is None:
            return
        source = rewrite_source(path)
        preparer.page_shown((source or path).parent.name)
    except Exception as error:  # the reader's events are stored: never an HTTP error here
        logging.getLogger(__name__).exception("page view of %s not passed on", book)
        preparer.fault(f"page view of {book}", error)


@router.post("/flags")
def flag_passages(request: Request, batch: PassageFlagBatch):
    """Log the passages the reader flagged as odd or wrong, with their notes."""
    return reading_log_of(request).flags.record(batch.flags)


@router.post("/events")
def record(request: Request, batch: ReadingBatch):
    """Log the valid events; set aside, byte for byte, any the server cannot accept, so the
    client's queue never blocks and no reading data is lost."""
    reader = request.app.state.reader
    books = reader.books()
    accepted, refused = [], []
    for fields in batch.events:
        try:
            event = ReadingEvent.model_validate(fields)
            if event.book not in books:
                raise ValueError(f"Book unavailable: {event.book}")
            accepted.append(event)
        except ValueError as error:  # pydantic's ValidationError is a ValueError
            refused.append((fields, str(error)))
    log = reading_log_of(request)
    log.append(accepted)
    log.refuse(refused)
    opened = {e.book for e in accepted if e.kind == "shown"}
    for book in sorted(opened) if log is reader.reading_log else ():  # not from the dev view
        prepare_on_page_view(books, request.app.state.preparer, book)
    return {"saved": len(accepted), "set_aside": len(refused)}
