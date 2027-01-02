"""The state of every part of every section of a book, worked out from what is stored
(docs/preparation.md). Nothing here is stored a second time, so a state cannot go stale.

    done                 the part's artefact exists for the text it belongs to
    running              a process holds the part's lock and works on the piece (locks.py)
    failed               the latest outcome of the piece is a failure (outcomes.py) that is
                         tried again: at once (free, the network is back; or permanent, made by
                         other code), or on a page view of the book (possibly paid)
    waiting_for_network  a free failure while the provider's requests fail (retry.py): since
                         when, and the probes tried
    stopped              the piece's ceiling is reached, or a permanent failure of the code that
                         runs, or the probe of the provider it waits for failed; the reason is
                         shown
    skipped              by design: the ambiguity answers of a book with no term list, the
                         chapters before the one the reading began at, the quiz of a chapter
                         the reader finished without one
    waiting              a prerequisite is not done, or the reader was not asked yet whether they
                         had read the book before (the retelling), or the reader's or the book's
                         ceiling is reached, or what they leave is less than the piece's ceiling
                         (`held`; the reason says when it goes on)
    not_started          none of these

Where each part's "done" comes from:

    term_list   the book's active list (`glossary/active`) reaches the source chapter and was
                made from the book's present text; a list of another text is done for no
                chapter, so nothing that reads it starts until it is replaced
                (`BookStatus.term_list_replacing`), and the sections prepared with it keep
                what they have
    breaks      `books/<book>/breaks/chNN.json` holds ratings of the chapter's present paragraphs
    chapter_quiz  `books/<book>/chapter_quizzes/chNN.json` holds the quiz of the chapter's present
                text (with whatever settings it was made); skipped for a chapter the reader
                finished without one
    questions   `rewrites/<book>/reading/prepared/<section id>.json` made with the present
                fingerprint (rewrite/prepared.py), or the section is published (its facts are in
                its record)
    retelling   the section is in the published rewritten book (`rewrite.json`)
    ambiguity   a record of the section in the rewritten book's `glossary/ambiguity.jsonl`, made
                with the active list, or the section's per-word record (made after the answers)
                when no failure of the answers is noted since (one made without them)
    record      the per-word record of the section's present text (`books/word_record.py`);
                one made without a model says so

The rows of a retold book are its published sections, then the sections planned in the source
chapters whose breaks are rated (`rewrite.sections.cut_sections`, around the published ones),
numbered on from them. Chapters not yet cut have no rows; the chapter parts are per chapter.

A book is retold or read as written by the owner's choice (books.py); both are prepared alike,
into the reader's book `<book>-rewrite` (`rewritten_slug`), except that the retelling of a book
read as written publishes the section's source text as it is, with no rewriter
(`retelling.AS_WRITTEN_PASSES`). A book with no published section yet has only planned rows,
from its first chapter.

A section is ready when the parts the reader needs (`parts.READER_NEEDS`) are done and every
section before it is ready (`BookStatus.ready_sections`; `offered_sections`, the one rule of the
app and the status).
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

from leveler.books.blocks import reader_chapters, text_version
from leveler.books.glossary.rewrite_view import rewrite_ambiguity_path, source_run_id
from leveler.books.glossary.store import (
    active_list,
    active_run,
    glossary_dir,
    list_of_another_text,
)
from leveler.books.read_before import READ_BEFORE_FILE, BooksReadBefore, NotAnswered
from leveler.books.rewritten import (
    REWRITE_FILE,
    rewrite_source,
    rewritten_slug,
    run_directory,
    source_chapter_of,
)
from leveler.books.word_record import load_record
from leveler.preparation.books import RETOLD, read_choice
from leveler.preparation.locks import at_work
from leveler.preparation.outcomes import (
    CLEARED,
    FAILED,
    INCOMPLETE,
    MADE_WITHOUT_MODEL,
    NOTHING_TO_ASK,
    piece_of,
    read_outcomes,
)
from leveler.preparation.parts import (
    AMBIGUITY,
    BREAKS,
    CHAPTER_PARTS,
    CHAPTER_QUIZ,
    PARTS,
    PREREQUISITES,
    QUESTIONS,
    READER_NEEDS,
    RECORD,
    RETELLING,
    TERM_LIST,
    TOLERATED,
)
from leveler.preparation.retry import CEILING, network_state, waiting_providers
from leveler.preparation.settings import PreparationSettings, book_ceiling, preparation_settings
from leveler.preparation.spending import (
    ReaderSpending,
    Spending,
    next_term_step,
    reader_spending,
    spending,
)
from leveler.rewrite.providers import FREE, PERMANENT
from leveler.stored import read_jsonl

NOT_STARTED = "not_started"
WAITING = "waiting"
RUNNING = "running"
DONE = "done"
FAILED_STATE = "failed"
WAITING_FOR_NETWORK = "waiting_for_network"
STOPPED = "stopped"
SKIPPED = "skipped"
STATES = (DONE, RUNNING, FAILED_STATE, WAITING_FOR_NETWORK, STOPPED, SKIPPED, WAITING, NOT_STARTED)
NO_TEXT = "the chapter has no text to read: it makes no section"
PASSED = "the reader finished the chapter before it had a quiz"
FINISHED = (DONE, SKIPPED)  # a prerequisite in one of these lets the part after it go on

# When a failed piece is tried again
AT_ONCE = "at_once"
ON_PAGE_VIEW = "on_page_view"

READING_RUN = "reading"  # rewrite/ahead.py; repeated so this module needs no rewrite code
PREPARED_DIR = "prepared"  # rewrite/prepared.py
RECORD_WITHOUT_MODEL = "record made without a model"


@dataclass(frozen=True)
class PartState:
    state: str
    # of a failure or a stop: why; of a record made without a model; of an incomplete artefact
    reason: str | None = None
    retry: str | None = None  # of a failure: AT_ONCE or ON_PAGE_VIEW
    since: str | None = None  # waiting for the network: since when (UTC)
    tries: int | None = None  # waiting for the network: the probes tried
    by_ceiling: bool = False  # stopped by the piece's own ceiling: raising it lets it go on
    held: bool = False  # waits for money: the reader's and the book's ceilings leave too little
    incomplete: bool = False  # done and used, with something missing (outcomes.py)

    def to_json(self) -> dict:
        fields = {"reason": self.reason, "retry": self.retry, "since": self.since}
        fields["tries"] = self.tries
        fields["by_ceiling"] = self.by_ceiling or None
        fields["held"] = self.held or None
        fields["incomplete"] = self.incomplete or None
        return {"state": self.state, **{k: v for k, v in fields.items() if v is not None}}


@dataclass
class SectionStatus:
    number: int  # the section's place in the reader's book (published, or planned after them)
    section_id: str
    source_chapter: int
    parts: dict[str, PartState]
    published: bool = True
    ready: bool = False

    def to_json(self) -> dict:
        return {
            "number": self.number,
            "id": self.section_id,
            "source_chapter": self.source_chapter,
            "published": self.published,
            "ready": self.ready,
            "parts": {part: state.to_json() for part, state in self.parts.items()},
        }


@dataclass(frozen=True)
class CeilingUse:
    """What was spent under one ceiling, in US dollars."""

    what: str  # what the money went to, in words
    spent: float
    ceiling: float

    @property
    def share(self) -> float:
        return round(self.spent / self.ceiling, 6)  # 80 % of $3 is 0.8, not 0.7999...


@dataclass
class BookStatus:
    book: str  # the source book's slug
    reader_book: str  # the book the reader reads (`<book>-rewrite`)
    reading: str  # retold or as written (preparation/books.py)
    chapter_states: dict[str, list[PartState]]  # chapter part -> state per source chapter
    sections: list[SectionStatus] = field(default_factory=list)
    at_work: dict[str, list] = field(default_factory=dict)  # part -> pieces being worked on
    term_list_through: int | None = None  # the last source chapter the active list reaches
    # why the active list is used for no new work until it is replaced (made from another text)
    term_list_replacing: str | None = None
    empty_chapters: list[int] = field(default_factory=list)  # with no text: no section of theirs
    spent_window: float = 0.0  # the reader's, over all books, in the ceiling's window
    spent: float = 0.0  # this book's, in all
    # US dollars new work may still reserve (each piece at its ceiling) under the reader's and the
    # book's ceilings, after what was paid and what the work under way may still spend
    money_left: float = float("inf")
    reader_spending: ReaderSpending | None = None
    stop: str | None = None  # the reader's or the book's ceiling reached: why nothing starts
    # set while the retelling waits for the reader's answer about the book (books/read_before.py),
    # without which the learner model forecasts none of it: what is missing
    unanswered: str | None = None
    # the ceilings spent to `ceiling_warning_share` or more: the reader's, the book's, and those of
    # pieces that are not finished
    near_ceilings: list[CeilingUse] = field(default_factory=list)
    network: list[dict] = field(default_factory=list)  # providers this book's work waits for
    # the first time work that waits for money goes on (the reader's window has room): None
    # when nothing waits for it, or only for the book's ceiling to be raised
    resume_at: datetime | None = None

    @property
    def ready_sections(self) -> int:
        """How many sections from the first are ready: the reader is offered these."""
        count = 0
        for section in self.sections:
            if not section.ready:
                break
            count += 1
        return count

    def last_section(self, chapter: int) -> int | None:
        """The place in the reader's book of the last section of source `chapter`; None for a
        chapter with no row."""
        return max((s.number for s in self.sections if s.source_chapter == chapter), default=None)

    @property
    def published_sections(self) -> int:
        return sum(section.published for section in self.sections)

    def counts(self) -> dict[str, dict[str, int]]:
        """part -> state -> how many pieces (chapters for the chapter parts, else sections)."""
        result: dict[str, dict[str, int]] = {}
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
            "reading": self.reading,
            "source_chapters": len(self.chapter_states[TERM_LIST]),
            "term_list_through": self.term_list_through,
            "term_list_replacing": self.term_list_replacing,
            "empty_chapters": self.empty_chapters,
            "at_work": self.at_work,
            "spent_window_usd": round(self.spent_window, 4),
            "spent_usd": round(self.spent, 4),
            "money_left_usd": None
            if self.money_left == float("inf")
            else round(self.money_left, 4),
            "stop": self.stop,
            "resume_at": None if self.resume_at is None else self.resume_at.isoformat(),
            "waiting_for_network": self.network,
            "ready_sections": self.ready_sections,
            "counts": self.counts(),
            "chapters": {
                part: [state.to_json() for state in states]
                for part, states in self.chapter_states.items()
            },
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


@dataclass
class _Context:
    """What every piece's state is judged by."""

    private_repo: Path
    settings: PreparationSettings
    at_work: dict[str, list]
    failures: dict  # (part, piece) -> the latest failure line since the last "cleared"
    without_model: dict  # (part, piece) -> the latest made_without_model line
    incomplete: dict  # (part, piece) -> the latest incomplete line since the last "cleared"
    nothing_to_ask: set  # (section id, source run) of ambiguity passes that had nothing to ask
    spending: Spending
    commit: str | None
    stop: str | None
    money_left: float
    reader: ReaderSpending
    reserved: float  # by the work under way
    term_list_through: int  # the last chapter the active list reaches (-1: none)
    book_usd: float  # the book's ceiling (`settings.book_ceiling`)
    ceilings: dict[str, float]  # part -> a piece's ceiling for this book (`settings.ceilings`)
    resumes: list[datetime] = field(default_factory=list)  # when work waiting for money goes on

    def state(self, part: str, piece, done: bool, prerequisites: list[PartState]) -> PartState:
        """The state of `part` of `piece` that is `done` or not, after its `prerequisites`."""
        if done:
            line = self.incomplete.get((part, piece))
            return PartState(DONE, line["reason"], incomplete=True) if line else PartState(DONE)
        if piece in self.at_work.get(part, ()):
            return PartState(RUNNING)
        if self.stop is not None:  # waits: never made without a model for a ceiling not its own
            return PartState(WAITING, self.stop)
        ceiling = self.ceilings[part]
        if self.spending.room(part, piece, ceiling) <= 0:
            reason = f"its ceiling of ${ceiling:.2f} is reached by possibly paid failures"
            return PartState(STOPPED, reason, by_ceiling=True)
        failure = (
            self._term_list_failure() if part == TERM_LIST else self.failures.get((part, piece))
        )
        if failure is not None:
            state = self._after(failure, ceiling)
            if state is not None:
                return self._for_money(state, ceiling)
        finished = (DONE, SKIPPED, STOPPED) if part in _TOLERATING else FINISHED
        if any(state.state not in finished for state in prerequisites):
            return PartState(WAITING)
        return self._for_money(PartState(NOT_STARTED), ceiling)

    def _term_list_failure(self) -> dict | None:
        """The list's latest failure beyond the chapter it reaches: the list is one series,
        extended step by step through whichever chapter is due, so its failure is the state of
        every chapter not listed yet (a later chapter due does not try it again sooner). A
        failure that names its step is over once that step is done."""
        found = [
            line
            for (part, chapter), line in self.failures.items()
            if part == TERM_LIST
            and chapter > self.term_list_through
            and not self.spending.term_step_passed(line.get("step"))
        ]
        return max(found, key=lambda line: line["time"], default=None)

    def _for_money(self, state: PartState, ceiling: float) -> PartState:
        """`state` of a piece that would start now, unless the money left is less than its
        `ceiling` (what it reserves when it starts, decide.py): then it waits, with when."""
        if state.state not in (NOT_STARTED, FAILED_STATE) or ceiling <= self.money_left:
            return state
        settings, left = self.settings, max(self.money_left, 0.0)
        window = settings.reader_usd_per_window
        # the rooms without what the work under way reserved, which it frees when it ends
        if self.book_usd - self.spending.total < ceiling:
            when = _BOOK_REMEDY  # worked out once every piece's state is known (`_book_remedy`)
        elif window - self.reader.total < ceiling:
            resume = self.reader.room_at(window, self.reserved + ceiling)
            self.resumes.append(resume)
            when = f"it goes on at {resume.isoformat(timespec='minutes')} (UTC)"
        else:
            when = "it goes on when the work under way ends"
        reason = (
            f"its ceiling of ${ceiling:.2f} is more than the ${left:.3f} the reader's and the "
            f"book's ceilings leave (${self.reserved:.3f} reserved by the work under way); {when}"
        )
        return PartState(WAITING, reason, held=True)

    def _after(self, failure: dict, ceiling: float) -> PartState | None:
        kind, reason = failure["kind"], failure["reason"]
        if kind == FREE:
            waiting = network_state(self.private_repo, failure["provider"])
            if waiting is not None and waiting.fault is not None:
                return PartState(
                    STOPPED, f"the probe of {waiting.provider} failed: {waiting.fault}"
                )
            if waiting is not None:
                return PartState(
                    WAITING_FOR_NETWORK, reason, since=waiting.since, tries=waiting.tries
                )
            return PartState(FAILED_STATE, reason, retry=AT_ONCE)
        if kind == PERMANENT:
            if failure["code"] == self.commit:
                return PartState(STOPPED, f"failed for good: {reason}")
            return PartState(FAILED_STATE, reason, retry=AT_ONCE)  # other code may succeed
        if kind == CEILING:
            if failure["ceiling_usd"] >= ceiling:
                return PartState(STOPPED, f"its cost limit: {reason}", by_ceiling=True)
            return None  # the ceiling was raised since
        return PartState(FAILED_STATE, reason, retry=ON_PAGE_VIEW)  # possibly paid


# The parts that go on without a prerequisite that stopped (TOLERATED): a record is made without
# the ambiguity answers that could not be had.
_TOLERATING = {part for part in PARTS if set(PREREQUISITES[part]) & set(TOLERATED)}


def book_status(
    private_repo: Path,
    book: str,
    settings: PreparationSettings | None = None,
    *,
    moment: datetime | None = None,
    holding: str | None = None,
) -> BookStatus:
    """The state of every part of `book` (a source book or its rewritten copy) for its reader.
    `holding`: a part whose lock the caller holds, whose pieces are judged as if not running."""
    settings = settings or preparation_settings()
    moment = moment or datetime.now(UTC)
    source = source_book_of(private_repo, book)
    books_dir = private_repo / "books"
    source_path = books_dir / source / "book.md"
    reader_path = books_dir / rewritten_slug(source) / "book.md"
    info = reader_path.parent / REWRITE_FILE
    # a book to retell that has no section yet: its first is written from the start
    published = (
        json.loads(info.read_text(encoding="utf-8"))
        if info.is_file()
        else {"sections": [], "run": None}
    )
    ids = [section["id"] for section in published["sections"]]
    active = active_list(glossary_dir(source_path))
    replacing = list_of_another_text(source_path)
    through = None if active is None or replacing else active.through_chapter
    spent = spending(private_repo, source, ids, next_term_step(source_path))
    reader = reader_spending(private_repo, moment, timedelta(hours=settings.reader_window_hours))
    choice = read_choice(source_path.parent)
    prepared = _prepared_sections(choice.reading, reader_path, len(ids))
    context = _context(
        private_repo, source, settings, spent, reader, holding, through, prepared, choice.reading
    )
    status = BookStatus(
        source,
        reader_path.parent.name,
        choice.reading,
        _chapter_states(source_path, through, context),
        empty_chapters=_empty_chapters(source_path),
        at_work=context.at_work,
        term_list_through=through,
        term_list_replacing=replacing,
        spent_window=reader.total,
        spent=spent.total,
        money_left=context.money_left,
        reader_spending=reader,
        stop=context.stop,
        network=[
            {"provider": state.provider, "since": state.since, "tries": state.tries}
            | ({"fault": state.fault} if state.fault else {})
            for state in waiting_providers(private_repo)
            if source in state.books
        ],
    )
    _retold_sections(
        status,
        source_path,
        reader_path,
        published,
        context,
        private_repo,
        replacing is None,
    )
    if status.sections:  # the reading began at the chapter of its first section
        began = min(section.source_chapter for section in status.sections)
        for states in status.chapter_states.values():
            for chapter in range(began):
                if states[chapter].state not in FINISHED:
                    states[chapter] = PartState(SKIPPED, "before the chapter the reading began at")
    status.near_ceilings = [
        use for use in _ceiling_uses(status, context) if use.share >= settings.ceiling_warning_share
    ]
    _book_remedy(status, settings)
    status.resume_at = min(context.resumes, default=None)
    return status


_BOOK_REMEDY = "{what lets it go on under the book's ceiling}"
_SETTINGS_REMEDY = (
    "`book_base_usd` or `book_usd_per_section` in preparation/settings.py is raised and the "
    "server restarted"
)


def _book_remedy(status: BookStatus, settings: PreparationSettings) -> None:
    """Say in the reason of each piece held by the book's ceiling what lets it go on: a section
    prepared raises the ceiling only when a piece that prepares one (the retelling; of a book
    read as written, the record) is running or can start now; else only the settings do."""
    prepares = RETELLING if status.reading == RETOLD else RECORD
    can_prepare = any(
        section.parts[prepares].state == RUNNING
        or (section.parts[prepares].state in (NOT_STARTED, FAILED_STATE)
            and not section.parts[prepares].held)
        for section in status.sections
    )  # fmt: skip
    if can_prepare:
        remedy = (
            f"it goes on when a section is prepared (each raises the ceiling by "
            f"${settings.book_usd_per_section:.2f}) or when {_SETTINGS_REMEDY}"
        )
    else:
        remedy = (
            f"it goes on only when {_SETTINGS_REMEDY}: no piece that could start now would "
            "prepare a section"
        )

    def fixed(state: PartState) -> PartState:
        if state.reason is None or _BOOK_REMEDY not in state.reason:
            return state
        return replace(state, reason=state.reason.replace(_BOOK_REMEDY, remedy))

    for part, states in status.chapter_states.items():
        status.chapter_states[part] = [fixed(state) for state in states]
    for section in status.sections:
        section.parts = {part: fixed(state) for part, state in section.parts.items()}


def _context(
    private_repo,
    source,
    settings,
    spent: Spending,
    reader: ReaderSpending,
    holding: str | None,
    through: int | None,
    prepared: int,
    reading: str,
) -> _Context:
    from leveler.books.glossary.store import code_version

    failures: dict = {}
    without_model: dict = {}
    incomplete: dict = {}
    nothing_to_ask: set = set()
    for line in read_outcomes(private_repo, source):
        if line["outcome"] == CLEARED:
            failures.clear()
            incomplete.clear()
        elif line["outcome"] == FAILED:
            failures[line["part"], piece_of(line)] = line
        elif line["outcome"] == MADE_WITHOUT_MODEL:
            without_model[line["part"], piece_of(line)] = line
        elif line["outcome"] == INCOMPLETE:
            incomplete[line["part"], piece_of(line)] = line
        elif line["outcome"] == NOTHING_TO_ASK:
            nothing_to_ask.add((line["section"], line["source_run"]))
    working = {part: at_work(private_repo, source, part) for part in PARTS if part != holding}
    working = {part: pieces for part, pieces in working.items() if pieces is not None}
    ceilings = settings.ceilings(reading)
    # the work under way may still spend what its pieces were given: that much is reserved
    reserved = sum(
        spent.room(part, piece, ceilings[part])
        for part, pieces in working.items()
        for piece in pieces
    )
    ceiling = settings.reader_usd_per_window
    book_usd = book_ceiling(settings, prepared)
    money_left = min(ceiling - reader.total, book_usd - spent.total) - reserved
    stop = resume = None
    if spent.total >= book_usd:
        stop = (
            f"the book's ceiling of ${book_usd:.2f} is reached (${spent.total:.3f}, "
            f"{prepared} sections prepared); it goes on when {_SETTINGS_REMEDY}"
        )
    elif money_left <= 0:
        resume = reader.room_at(ceiling, reserved + min(ceilings.values()))
        stop = (
            f"the reader's ceiling of ${ceiling:.2f} per {settings.reader_window_hours:g} hours "
            f"is reached (${reader.total:.3f} paid, ${reserved:.3f} reserved by the work under "
            f"way); it goes on at {resume.isoformat(timespec='minutes')} (UTC)"
        )
    return _Context(
        private_repo,
        settings,
        working,
        failures,
        without_model,
        incomplete,
        nothing_to_ask,
        spent,
        code_version()["commit"],
        stop,
        money_left,
        reader,
        reserved,
        -1 if through is None else through,
        book_usd,
        ceilings,
        [] if resume is None else [resume],
    )


def _ceiling_uses(status: BookStatus, context: _Context) -> list[CeilingUse]:
    """The spending under the reader's ceiling, the book's, and each unfinished piece's."""
    settings, spent = context.settings, context.spending
    window = f"all books in the last {settings.reader_window_hours:g} hours"
    uses = [
        CeilingUse(window, context.reader.total, settings.reader_usd_per_window),
        CeilingUse(f"the book {status.book}", spent.total, context.book_usd),
    ]
    pieces = [
        (part, chapter, f"chapter {chapter}", state)
        for part, states in status.chapter_states.items()
        for chapter, state in enumerate(states)
    ] + [
        (part, section.section_id, section.section_id, state)
        for section in status.sections
        for part, state in section.parts.items()
        if part not in CHAPTER_PARTS
    ]
    listed = False  # every chapter not listed yet counts the money of the list's one next step
    for part, piece, name, state in pieces:
        if state.state in FINISHED or (part == TERM_LIST and listed):
            continue
        listed = listed or part == TERM_LIST
        what = f"the {part} of {name} of {status.book}"
        uses.append(CeilingUse(what, spent.of(part, piece), context.ceilings[part]))
    return uses


def _chapter_states(
    source_path: Path, through: int | None, context: _Context
) -> dict[str, list[PartState]]:
    """The states of the term list and the breaks of every chapter (those of the quizzes need the
    sections: `_quiz_states`)."""
    from leveler.rewrite.breaks import has_ratings
    from leveler.rewrite.sections import book_chapters

    states: dict[str, list[PartState]] = {TERM_LIST: [], BREAKS: []}
    for index, chapter in enumerate(book_chapters(source_path)):
        listed = through is not None and index <= through
        rated = has_ratings(source_path.parent, index, chapter.paragraphs)
        for part, done in ((TERM_LIST, listed), (BREAKS, rated)):
            if not chapter.paragraphs and not done:  # a title page: no section, nothing to do
                states[part].append(PartState(SKIPPED, NO_TEXT))
            else:
                states[part].append(context.state(part, index, done, []))
    return states


def _quiz_states(
    status: BookStatus,
    source_path: Path,
    section_ids: list[str],
    last_sections: dict[int, int],
    context: _Context,
    private_repo: Path,
) -> list[PartState]:
    """The state of the quiz of every source chapter. `section_ids`: the sections published and
    planned, in order; `last_sections`: source chapter -> the place of its last one."""
    from leveler.rewrite.ahead import asked_by_section, sections_shown
    from leveler.rewrite.chapter_quiz import has_chapter_quiz
    from leveler.rewrite.sections import book_chapters

    shown = sections_shown(private_repo / "reader" / "events.jsonl", status.reader_book)
    asked = asked_by_section(private_repo / "reader")

    def finished(chapter: int) -> bool:
        """Whether the reader went on after the chapter's last section, or was asked that
        section's own quiz or rating, as until data format 20."""
        last = last_sections.get(chapter)
        return last is not None and (
            (last in shown and max(shown) > last)
            or (status.reader_book, section_ids[last]) in asked
        )

    states = []
    for index, chapter in enumerate(book_chapters(source_path)):
        done = has_chapter_quiz(source_path.parent, index, chapter.paragraphs)
        needs = [status.chapter_states[part][index] for part in (TERM_LIST, BREAKS)]
        state = context.state(CHAPTER_QUIZ, index, done, needs)
        if not done and not chapter.paragraphs:
            state = PartState(SKIPPED, NO_TEXT)
        elif state.state not in (DONE, RUNNING) and finished(index):
            state = PartState(SKIPPED, PASSED)
        states.append(state)
    return states


def _empty_chapters(source_path: Path) -> list[int]:
    """The source chapters with no text to read (a title page): they make no section."""
    from leveler.rewrite.sections import book_chapters

    return [
        index for index, chapter in enumerate(book_chapters(source_path)) if not chapter.paragraphs
    ]


def _chapter_part(status: BookStatus, part: str, chapter: int) -> PartState:
    states = status.chapter_states[part]
    return states[chapter] if chapter < len(states) else PartState(NOT_STARTED)


def planned_sections(source_path: Path, published: dict) -> list:
    """The sections of the source chapters whose breaks are rated, planned around the published
    ones (`published`: the rewritten book's `rewrite.json`), as the writer cuts them."""
    from leveler.rewrite.breaks import has_ratings
    from leveler.rewrite.sections import SectionSizes, book_chapters, cut_sections

    chapters = book_chapters(source_path)
    rated = [
        index
        for index, chapter in enumerate(chapters)
        if has_ratings(source_path.parent, index, chapter.paragraphs)
    ]
    finished = finished_records(source_path, published)
    return cut_sections(source_path, chapters, rated, finished, SectionSizes())


def finished_records(source_path: Path, published: dict) -> dict[str, dict]:
    """Section id -> the writer's record of it, for a source book's written sections
    (`published`: the rewritten book's `rewrite.json`): those of the reading run, or of the run
    the book was first published from."""
    from leveler.rewrite.run import SECTIONS_FILE, read_records

    private_repo, book = source_path.parents[2], source_path.parent.name
    reading = private_repo / "rewrites" / book / READING_RUN
    finished = read_records(reading / SECTIONS_FILE)
    if not finished and published["run"] is not None:
        finished = read_records(run_directory(private_repo, book, published["run"]) / SECTIONS_FILE)
    return finished


def _retold_sections(
    status: BookStatus,
    source_path: Path,
    reader_path: Path,
    published: dict,
    context: _Context,
    private_repo: Path,
    list_usable: bool,
) -> None:
    """The rows of the book's sections. `list_usable`: the active list is of the present text;
    when it is not, no answer made with it counts for new work, and the pieces that read it wait
    for the list's replacement."""
    ids = [section["id"] for section in published["sections"]]
    answers = BooksReadBefore(private_repo / "reader" / READ_BEFORE_FILE)
    unanswered = str(NotAnswered(status.book)) if answers.answer(status.book) is None else None
    if reader_path.is_file():
        chapters = reader_chapters(reader_path)
        run_id = source_run_id(reader_path)
        answered = {
            record["section"]
            for record in read_jsonl(rewrite_ambiguity_path(reader_path))
            if record["source_run"] == run_id and list_usable
        }
    else:
        chapters, answered = [], set()
        run_id = active_run(glossary_dir(source_path))
    has_list = run_id is not None
    planned = [
        section.id for section in planned_sections(source_path, published) if section.id not in ids
    ]
    prepared = _prepared(source_path, private_repo / "rewrites" / status.book, planned)
    last_sections = {source_chapter_of(row): number for number, row in enumerate([*ids, *planned])}
    status.chapter_states[CHAPTER_QUIZ] = _quiz_states(
        status, source_path, [*ids, *planned], last_sections, context, private_repo
    )
    for number, section_id in enumerate([*ids, *planned]):
        is_published = number < len(ids)
        chapter = source_chapter_of(section_id)
        parts = {part: _chapter_part(status, part, chapter) for part in CHAPTER_PARTS}
        before_questions = [parts[TERM_LIST], parts[BREAKS]]
        parts[QUESTIONS] = context.state(
            QUESTIONS, section_id, is_published or section_id in prepared, before_questions
        )
        before = status.sections[-1].parts[RETELLING] if status.sections else PartState(DONE)
        prerequisites = [*before_questions, parts[QUESTIONS], before]
        quiz = parts[CHAPTER_QUIZ]
        # without a quiz that stopped: the reader is never kept from the text for it
        if number == last_sections[chapter] and quiz.state != STOPPED:
            prerequisites.append(quiz)
        parts[RETELLING] = context.state(RETELLING, section_id, is_published, prerequisites)
        if unanswered and parts[RETELLING].state in (NOT_STARTED, FAILED_STATE):
            parts[RETELLING] = PartState(WAITING, unanswered)
            status.unanswered = unanswered
        recorded = (
            is_published
            and number < len(chapters)
            and has_record(reader_path, number, *chapters[number])
        )
        if not has_list:
            parts[AMBIGUITY] = PartState(SKIPPED)
        else:
            parts[AMBIGUITY] = context.state(
                AMBIGUITY,
                section_id,
                # a record is made after the answers, or without them when they stopped
                section_id in answered
                or ((section_id, run_id) in context.nothing_to_ask and list_usable)
                or (recorded and (AMBIGUITY, section_id) not in context.failures),
                [parts[TERM_LIST], parts[RETELLING]],
            )
        parts[RECORD] = context.state(
            RECORD, section_id, recorded, [parts[RETELLING], parts[AMBIGUITY]]
        )
        if recorded and _made_without_model(reader_path, number, *chapters[number]):
            line = context.without_model.get((RECORD, section_id))
            why = f": {line['reason']}" if line else ""
            parts[RECORD] = PartState(DONE, RECORD_WITHOUT_MODEL + why)
        status.sections.append(
            SectionStatus(number, section_id, chapter, parts, published=is_published)
        )
    for section in status.sections:
        section.ready = all(section.parts[part].state in FINISHED for part in READER_NEEDS)


def _prepared(source_path: Path, rewrites: Path, planned: list[str]) -> set[str]:
    """The planned sections whose stored preparation was made with the fingerprint the writer
    has now (a file of an older one is not used by the writer)."""
    from leveler.rewrite.prepared import fingerprint
    from leveler.rewrite.step_settings import settings_for_book

    current = fingerprint(settings_for_book(source_path).roles)
    done = set()
    for section_id in planned:
        path = rewrites / READING_RUN / PREPARED_DIR / f"{section_id}.json"
        if path.is_file() and json.loads(path.read_text("utf-8"))["fingerprint"] == current:
            done.add(section_id)
    return done


def _prepared_sections(reading: str, reader_path: Path, published: int) -> int:
    """The sections of the book prepared so far (`settings.book_ceiling`): those published, or,
    of a book read as written, those published whose record is done."""
    if reading == RETOLD:
        return published
    chapters = reader_chapters(reader_path) if reader_path.is_file() else []
    return sum(
        has_record(reader_path, number, title, body)
        for number, (title, body) in enumerate(chapters[:published])
    )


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


def offered_sections(book_path: Path, chapters: list[tuple[str, str]]) -> int:
    """How many sections of the book at `book_path` (its `chapters`), from the first, are
    offered to the reader; the one rule of the app and the status. The reader's book of the
    pipeline (it has a source book): those that are ready (`ready_prefix`). Any other book (a
    source book, or one read chapter by chapter before the pipeline prepared books as written):
    none. Its stored records and reading events stay: the learner's evidence replay reads them."""
    if rewrite_source(book_path) is None:
        return 0
    return ready_prefix(book_path, chapters)
