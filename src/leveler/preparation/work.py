"""Doing one piece of preparation work, and starting what is due (docs/preparation.md).

`do_work` runs one `decide.Work` in its own process (`leveler prepare work`), under its part's
lock: each step as its own command would run it, every reply an earlier try was given reused
(rewrite/paid.py), the calls in batches when the route is batch, and made directly as soon as
the reader comes close (the route is asked again at every call and poll). A failure is noted
with its kind (retry.py); a free one starts the waiting for the provider. A piece that ends
without its artefact and without a failure is noted as a permanent failure, so that a fault that
repeats cannot start the same work again and again (a piece of a term list's replacement run has
done its work when the run is accepted through one more chapter). When the work ends, `check`
starts what is due then: the preparation of a book goes on by itself, one part after another,
with no timer.

`check` decides (decide.py) and starts each work item as a detached process (`start_process`),
whose output is appended to the book's `rewrites/<book>/preparation.log`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from leveler.books.rewritten import rewritten_slug
from leveler.preparation.decide import WITHOUT_MODEL, Work, decide, is_due
from leveler.preparation.depth import route
from leveler.preparation.locks import mark_starting, working_on
from leveler.preparation.outcomes import MADE_WITHOUT_MODEL, note_failure, note_outcome
from leveler.preparation.parts import (
    AMBIGUITY,
    BREAKS,
    CHAPTER_PARTS,
    CHAPTER_QUIZ,
    QUESTIONS,
    RECORD,
    RETELLING,
    TERM_LIST,
)
from leveler.preparation.retry import CEILING, causes, failure_kind, network_failed
from leveler.preparation.settings import (
    BATCH,
    DIRECT,
    PreparationSettings,
    preparation_settings,
)
from leveler.preparation.spending import next_term_step, spending
from leveler.preparation.states import (
    FINISHED,
    STOPPED,
    BookStatus,
    PartState,
    book_status,
    planned_sections,
)
from leveler.rewrite.providers import FREE, PERMANENT, POSSIBLY_PAID, FaultAfterSending

LOG_FILE = "preparation.log"
READING_RUN = "reading"  # rewrite/ahead.py


@dataclass(frozen=True)
class Inputs:
    """What the work runs with: the server's inputs."""

    private_repo: Path
    lexicon: Path
    observations: Path
    facts: Path

    def settings(self) -> PreparationSettings:
        """The preparation's settings with the owner's batching, read now. Raises for a file of
        step settings that cannot be, before anything is started with it."""
        from leveler.rewrite.step_settings import step_settings

        return replace(preparation_settings(), batching=step_settings(self.private_repo).batching)

    def model_arguments(self) -> list[str]:
        return [
            *("--lexicon", str(self.lexicon), "--observations", str(self.observations)),
            *("--facts", str(self.facts), "--private-repo", str(self.private_repo)),
        ]

    def command(self, *arguments: str) -> list[str]:
        """The command line of `leveler prepare ARGUMENTS` with these inputs."""
        return [
            *(sys.executable, "-c", "from leveler.cli import main; main()"),
            *("prepare", *arguments, *self.model_arguments()),
        ]

    def app_settings(self):
        from leveler.app.settings import AppSettings

        return AppSettings(
            lexicon=self.lexicon,
            observations=self.observations,
            facts=self.facts,
            private_repo=self.private_repo,
        )


def _step(inputs: Inputs, *arguments: str) -> None:
    """One `leveler` command, run in this process as its own command would run."""
    from leveler.cli import main

    if arguments[0] == "books":
        books = inputs.private_repo / "books"
        main([*arguments, "--books-dir", str(books), "--lexicon", str(inputs.lexicon)])
    else:
        main([*arguments, *inputs.model_arguments()])


# --- one work item -----------------------------------------------------------


def do_work(inputs: Inputs, book: str, work: Work) -> None:
    """Do `work` for source `book`; returns at once when another process does this part. The step
    settings are read once, before anything: the work calls with them and is judged by them, so a
    file changed meanwhile, or broken, is the next check's and fails nothing here."""
    from leveler.rewrite.paid import reusing_paid_work
    from leveler.rewrite.step_settings import holding_step_settings

    with (
        holding_step_settings(inputs.private_repo),
        working_on(inputs.private_repo, book, work.part, list(work.pieces)) as held,
    ):
        settings = inputs.settings()
        if not held:
            print(f"{book}: {work.part} is being done by another process", file=sys.stderr)
            return
        status = book_status(inputs.private_repo, book, settings, holding=work.part)
        work = _still_due(status, work)
        if not work.pieces:  # decided before another process did it, or it stopped since
            print(f"{book}: {work.part}: nothing is due any more", file=sys.stderr)
            return
        print(f"{book}: {work.describe()}", file=sys.stderr)
        noted: set = set()
        source_path = inputs.private_repo / "books" / book / "book.md"
        replacing = _replacement_chapter(source_path) if work.part == TERM_LIST else None

        def fail(pieces: list, error: BaseException) -> None:
            _note(inputs, settings, status, work.part, pieces, error)
            noted.update(pieces)

        with reusing_paid_work():
            _run_part(inputs, settings, status, work, fail)
        after = book_status(inputs.private_repo, book, settings)
        missing = [p for p in work.pieces if p not in noted and not _done(after, work.part, p)]
        if replacing is not None:  # one chapter of the new run a piece: getting on is enough
            reached = _replacement_chapter(source_path)
            if reached is None or reached > replacing:
                missing = []
        if missing:
            fail(missing, RuntimeError("the work ended without its artefact"))


def _replacement_chapter(source_path: Path) -> int | None:
    from leveler.books.annotation.steps import DEFAULT_STEP_CHARACTERS
    from leveler.books.glossary.listing import replacement_chapter

    return replacement_chapter(source_path, DEFAULT_STEP_CHARACTERS)


def _still_due(status: BookStatus, work: Work) -> Work:
    """`work` with only the pieces that are due now that its lock is held: a check decides
    from what it saw, and the work it starts may come after another did the same pieces."""

    def state(piece) -> PartState:
        if work.part in CHAPTER_PARTS:
            return status.chapter_states[work.part][piece]
        return next(s.parts[work.part] for s in status.sections if s.section_id == piece)

    known = {s.section_id for s in status.sections}
    due = [
        (piece, way)
        for piece, way in zip(work.pieces, work.routes, strict=True)
        if (work.part in CHAPTER_PARTS or piece in known)
        and (
            state(piece).state == STOPPED
            if way == WITHOUT_MODEL
            else is_due(state(piece), work.page_view)
        )
    ]
    return replace(work, pieces=tuple(p for p, _ in due), routes=tuple(way for _, way in due))


def _direct_needed(
    inputs: Inputs, settings, status: BookStatus, part: str, pieces: tuple
) -> Callable[[], bool]:
    """Whether the batched calls of `pieces` of `part` must now be direct: the reader came close
    to the first of them (asked at every call and poll); a chapter's quiz goes by the chapter's
    last section. The term list and the breaks stay in batches."""
    if part == CHAPTER_QUIZ:
        numbers = {chapter: status.last_section(chapter) for chapter in pieces}
    else:
        numbers = {section.section_id: section.number for section in status.sections}
    found = [numbers[piece] for piece in pieces if numbers.get(piece) is not None]
    if part in (TERM_LIST, BREAKS) or not found:
        return lambda: False
    first = min(found)

    def needed() -> bool:
        position = _reader_position(inputs.private_repo, status.reader_book)
        distance = first - (-1 if position is None else position)
        return route(part, distance, settings) == DIRECT

    return needed


def _on_route(
    inputs: Inputs, settings, status: BookStatus, part: str, pieces: tuple, way: str
) -> Callable[[Callable[[], None]], Callable[[], None]]:
    """A task made to call by `way` (in batches, or directly) for `pieces` of `part`: the route
    is set in the context of the thread the task runs in (`roles.calling_in_batches`)."""
    from leveler.rewrite.roles import calling_directly, calling_in_batches

    def wrap(task: Callable[[], None]) -> Callable[[], None]:
        def run() -> None:
            if way == BATCH:
                with calling_in_batches(_direct_needed(inputs, settings, status, part, pieces)):
                    task()
            else:
                with calling_directly():
                    task()

        return run

    return wrap


def _done(status: BookStatus, part: str, piece) -> bool:
    if part in CHAPTER_PARTS:
        states = status.chapter_states[part]
        return piece < len(states) and states[piece].state in FINISHED
    for section in status.sections:
        if section.section_id == piece:
            return section.parts[part].state in FINISHED
    return True  # the section is no longer planned (the chapter was cut otherwise): nothing owed


def _note(
    inputs: Inputs, settings, status: BookStatus, part: str, pieces: list, error: BaseException
):
    book = status.book
    kind = failure_kind(error)
    reason = f"{type(error).__name__}: {error}"
    fields: dict = {}
    if kind == FREE:
        found = [getattr(cause, "provider", None) for cause in causes(error)]
        fields["provider"] = next((p for p in found if p), "anthropic")
    if kind == POSSIBLY_PAID or any(isinstance(c, FaultAfterSending) for c in causes(error)):
        fields["charged_usd"] = settings.parts[part].direct_usd  # a request went, no reply kept
        if part == TERM_LIST:  # the step the list was being extended by when it failed
            fields["step"] = next_term_step(inputs.private_repo / "books" / book / "book.md")
    elif kind == CEILING:
        fields["ceiling_usd"] = settings.ceilings(status.reading)[part]
    for piece in pieces:
        where = {"chapter": piece} if part in CHAPTER_PARTS else {"section": piece}
        note_failure(inputs.private_repo, book, part, kind, reason, **where, **fields)
    print(f"{book}: {part} of {pieces} failed ({kind}): {reason}", file=sys.stderr)
    if kind == FREE:
        retry_after = next(
            (c.retry_after for c in causes(error) if getattr(c, "retry_after", None)), None
        )
        network_failed(inputs.private_repo, book, fields["provider"], retry_after, settings)


def _run_part(inputs: Inputs, settings, status: BookStatus, work: Work, fail) -> None:
    """The steps of `work`; a failure is given to `fail(pieces, error)`, the other pieces go on."""
    from leveler.rewrite.together import run_together

    book, part, pieces = status.book, work.part, list(work.pieces)
    published = [section.section_id for section in status.sections if section.published]
    source_path = inputs.private_repo / "books" / book / "book.md"
    spent = spending(inputs.private_repo, book, published, next_term_step(source_path))
    ceiling = settings.ceilings(status.reading)[part]
    left = {piece: spent.room(part, piece, ceiling) for piece in pieces}

    way_of = dict(zip(work.pieces, work.routes, strict=True))

    def guarded(these: list, task: Callable[[], None]) -> Callable[[], None]:
        on_route = _on_route(inputs, settings, status, part, tuple(these), way_of[these[0]])

        def run() -> None:
            try:
                on_route(task)()
            except (Exception, SystemExit) as error:
                fail(these, error)

        return run

    def each(task: Callable) -> None:
        run_together([guarded([piece], lambda piece=piece: task(piece)) for piece in pieces])

    if set(work.routes) == {WITHOUT_MODEL}:
        each(
            lambda piece: _record_without_model(inputs, status, piece, _stop_reason(status, piece))
        )
    elif part == TERM_LIST:
        (due,) = pieces  # the list is extended through the last chapter due
        replacing = _replacement_chapter(source_path)  # a new run goes a chapter at a time
        through = due if replacing is None else min(due, replacing)
        guarded(pieces, lambda: _step(
            inputs, "books", "glossary", "run", book, "--through-chapter", str(through),
            "--max-cost", f"{left[due]:.4f}",
        ))()  # fmt: skip
    elif part == BREAKS:
        each(lambda chapter: _step(
            inputs, "rewrite", "breaks", book, "--chapter", str(chapter),
            "--max-cost", f"{left[chapter]:.4f}",
        ))  # fmt: skip
    elif part == CHAPTER_QUIZ:
        each(lambda chapter: _chapter_quiz(inputs, status, chapter, left[chapter]))
    elif part == QUESTIONS:
        each(lambda section_id: _questions(inputs, status, section_id, left[section_id]))
    elif part == RETELLING:
        (section_id,) = pieces  # one rewriter per book
        guarded(pieces, lambda: _retelling(inputs, status, section_id, left[section_id]))()
    elif part == AMBIGUITY:  # one pass per route over its sections, which asks them side by side
        numbers = {section.section_id: section.number for section in status.sections}

        def ambiguity(these: tuple) -> Callable[[], None]:
            chapters = [a for piece in these for a in ("--chapter", str(numbers[piece]))]
            return guarded(list(these), lambda: _step(
                inputs, "rewrite", "ambiguity", status.reader_book, *chapters,
                "--max-cost", f"{sum(left[piece] for piece in these):.4f}",
            ))  # fmt: skip

        run_together([ambiguity(these) for these in work.by_route().values()])
    elif part == RECORD:
        each(lambda section_id: _record(inputs, status, section_id, left[section_id]))
    else:
        raise ValueError(f"unknown part {part!r}")


def _stop_reason(status: BookStatus, section_id: str) -> str:
    section = next(s for s in status.sections if s.section_id == section_id)
    return section.parts[RECORD].reason or "the record stopped"


def _rewrite_info(inputs: Inputs, reader_book: str) -> dict:
    """The published book's `rewrite.json`; of a book with no section yet, an empty one."""
    from leveler.books.rewritten import REWRITE_FILE

    path = inputs.private_repo / "books" / reader_book / REWRITE_FILE
    if not path.is_file():
        return {"sections": [], "run": None}
    return json.loads(path.read_text(encoding="utf-8"))


def _calls(inputs: Inputs, book: str, part: str, max_cost: float):
    """The calls of one piece of `part`, logged in the book's reading run, booked in its ledger and
    stopped at `max_cost` US dollars."""
    from leveler.books.glossary.calls import Budget as SpendCeiling
    from leveler.preparation.ledger import Booking
    from leveler.rewrite.roles import Calls
    from leveler.rewrite.step_settings import step_settings

    run_dir = inputs.private_repo / "rewrites" / book / READING_RUN
    run_dir.mkdir(parents=True, exist_ok=True)
    roles = step_settings(inputs.private_repo).roles
    booking = Booking(inputs.private_repo, book, part)
    return Calls(roles, run_dir, SpendCeiling(max_cost), booking=booking)


def _chapter_quiz(inputs: Inputs, status: BookStatus, chapter: int, max_cost: float) -> None:
    """The quiz of source `chapter`, stored with the book (rewrite/chapter_quiz.py)."""
    from leveler.paths import git_commit
    from leveler.rewrite.chapter_quiz import make_chapter_quiz, store_chapter_quiz
    from leveler.rewrite.library import Library
    from leveler.rewrite.sections import book_chapters

    library = Library(inputs.app_settings())
    path = library.book_path(status.book)
    paragraphs = book_chapters(path)[chapter].paragraphs
    calls = _calls(inputs, status.book, CHAPTER_QUIZ, max_cost)
    quiz = make_chapter_quiz(calls, chapter, paragraphs, library.names(path)(chapter))
    store_chapter_quiz(path.parent, chapter, paragraphs, quiz, calls, git_commit())
    print(
        f"quiz of chapter {chapter}: {len(quiz.shown)} questions shown of "
        f"{len(quiz.filtered.kept)} kept and {len(quiz.filtered.questions)} written, "
        f"${quiz.cost_usd:.3f}{calls.reuse_note()}"
    )


def _questions(inputs: Inputs, status: BookStatus, section_id: str, max_cost: float) -> None:
    """The fact checks of planned section `section_id`, stored for its retelling
    (rewrite/prepared.py)."""
    from leveler.rewrite.loop import prepare_section
    from leveler.rewrite.prepared import PREPARED_DIR, fingerprint, store_preparation

    path = inputs.private_repo / "books" / status.book / "book.md"
    planned = planned_sections(path, _rewrite_info(inputs, status.reader_book))
    section = next(s for s in planned if s.id == section_id)
    calls = _calls(inputs, status.book, QUESTIONS, max_cost)
    preparation = prepare_section(calls, section)
    directory = calls.directory / PREPARED_DIR
    store_preparation(directory, section, fingerprint(calls.roles), preparation)
    print(f"prepared {section_id}: ${preparation.cost_usd:.3f}{calls.reuse_note()}")


def _retelling(inputs: Inputs, status: BookStatus, section_id: str, max_cost: float) -> None:
    """Retell and publish the next section of the reading run (`rewrite run --limit 1`), which
    is `section_id`: every chapter read so far is part of the run (the book is published from
    the run's sections, and the section before is the rewriter's context)."""
    from leveler.books.rewritten import run_directory
    from leveler.rewrite.run import SECTIONS_FILE, read_records

    run_dir = inputs.private_repo / "rewrites" / status.book / READING_RUN
    finished = read_records(run_dir / SECTIONS_FILE)
    continue_from = []
    earlier = _rewrite_info(inputs, status.reader_book)["run"]
    if not finished and earlier is not None:
        # published from another run so far: the reading run starts from it
        earlier_run = run_directory(inputs.private_repo, status.book, earlier)
        finished = read_records(earlier_run / SECTIONS_FILE)
        continue_from = ["--continue-from", str(earlier_run)]
    chapter = next(s.source_chapter for s in status.sections if s.section_id == section_id)
    chapters = sorted({record["chapter"] for record in finished.values()} | {chapter})
    _step(
        inputs,
        *("rewrite", "run", status.book, *(a for c in chapters for a in ("--chapter", str(c)))),
        *("--limit", "1", "--run-dir", str(run_dir), "--settings-may-change", "--publish"),
        *("--use-prepared", "--max-cost", f"{max_cost:.4f}", *continue_from),
    )


def _record(inputs: Inputs, status: BookStatus, section_id: str, max_cost: float) -> None:
    """The per-word record of published section `section_id`. When the model's cannot be had
    (its ceiling, a permanent failure), it is made without a model, so the section can be read:
    the reader is never kept from a section whose text exists."""
    number = next(s.number for s in status.sections if s.section_id == section_id)
    try:
        _step(
            inputs, "rewrite", "meanings", status.reader_book,
            *("--chapter", str(number), "--max-cost", f"{max_cost:.4f}"),
        )  # fmt: skip
    except (Exception, SystemExit) as error:
        if failure_kind(error) not in (PERMANENT, CEILING):
            raise
        reason = f"{type(error).__name__}: {error}"
        _record_without_model(inputs, status, section_id, reason)


def _record_without_model(inputs: Inputs, status: BookStatus, section_id: str, reason: str):
    from leveler.books.word_record import save_record
    from leveler.rewrite.library import Library
    from leveler.rewrite.meanings import record_without_model

    number = next(s.number for s in status.sections if s.section_id == section_id)
    library = Library(inputs.app_settings())
    path = library.book_path(status.reader_book)
    save_record(path, number, record_without_model(library.reader, status.reader_book, number))
    note_outcome(
        inputs.private_repo, status.book, RECORD, MADE_WITHOUT_MODEL, reason, section=section_id
    )
    print(f"section {section_id}: record made without a model ({reason})", file=sys.stderr)


# --- what is due ---------------------------------------------------------------


def _reader_position(private_repo: Path, reader_book: str) -> int | None:
    from leveler.rewrite.ahead import last_shown_chapter

    return last_shown_chapter(private_repo / "reader" / "events.jsonl", reader_book)


def chapter_sections(source_path: Path) -> list[float]:
    """The sections each source chapter is expected to become: its eojeol by the target size
    (at least one, none for a chapter with no text)."""
    from leveler.rewrite.sections import SectionSizes, book_chapters

    target = SectionSizes().target
    return [
        max(1.0, sum(len(paragraph.split()) for paragraph in chapter.paragraphs) / target)
        if chapter.paragraphs
        else 0.0
        for chapter in book_chapters(source_path)
    ]


Start = Callable[[list[str], Path], None]


def check(
    inputs: Inputs,
    book: str,
    page_view: bool,
    start: Start | None = None,
    last_shown: dict[str, datetime] | None = None,
) -> list[Work]:
    """Start the work due now for source `book` (`start`: how a command is started; default
    detached); returns it. Only a book chosen now (`books.chosen_books`, with `last_shown`) is
    prepared: one rule for the server's checks and the one a work process runs as it ends."""
    from leveler.preparation.books import chosen_books

    settings = inputs.settings()
    log = inputs.private_repo / "rewrites" / book / LOG_FILE
    _count_calls_left_behind(inputs, settings, book, log)  # its money is counted all the same
    if book not in chosen_books(inputs.private_repo, settings.books_at_once, last_shown):
        return []
    status = book_status(inputs.private_repo, book, settings)
    reader = _reader_position(inputs.private_repo, status.reader_book)
    source_path = inputs.private_repo / "books" / book / "book.md"
    held: list[str] = []
    due = decide(status, reader, settings, page_view, chapter_sections(source_path), held)
    for line in held:
        append_log(log, line)
    for work in due:
        pieces = [
            a
            for piece, way in zip(work.pieces, work.routes, strict=True)
            for a in ("--piece", str(piece), "--route", way)
        ]
        page = ["--page-view"] if work.page_view else []
        command = inputs.command("work", book, work.part, *pieces, *page)
        append_log(log, f"start {work.describe()}")
        mark_starting(inputs.private_repo, book, work.part, list(work.pieces))
        (start or start_process)(command, log)
    return due


def _count_calls_left_behind(inputs: Inputs, settings, book: str, log: Path) -> None:
    """A direct call whose process is gone before its reply was stored (`ledger.DirectCallNote`)
    may have been paid for: it becomes a possibly paid failure of its piece, charged at the
    part's direct price, so the piece is tried again on a page view, inside its ceiling."""
    from leveler.books.glossary.store import active_list, glossary_dir
    from leveler.preparation.ledger import count_left_behind
    from leveler.preparation.spending import ledger_piece

    def count(note: dict) -> None:
        published = [s["id"] for s in _rewrite_info(inputs, rewritten_slug(book))["sections"]]
        part, fields = note["part"], {}
        # the term list: its first chapter not listed (the list's failure is the state of
        # every such chapter, states.py), charged to its step
        if part == TERM_LIST:
            active = active_list(glossary_dir(inputs.private_repo / "books" / book / "book.md"))
            where = {"chapter": (active.through_chapter if active else -1) + 1}
            fields["step"] = ledger_piece(note, published)
        else:
            piece = ledger_piece(note, published)
            where = {"chapter": piece} if part in CHAPTER_PARTS else {"section": piece}
        if None in where.values():
            append_log(log, f"a {part} call left behind is of no piece: {note['label']}")
            return
        reason = f"the process was gone during a direct call of {note['label']}"
        charge = settings.parts[part].direct_usd
        note_failure(
            inputs.private_repo, book, part, POSSIBLY_PAID, reason, **where,
            charged_usd=charge, **fields,
        )  # fmt: skip
        append_log(log, f"{reason}: counted as possibly paid, ${charge:.4f}")

    count_left_behind(inputs.private_repo, book, count)


def append_log(log: Path, message: str) -> None:
    """One line of the preparation's own in the book's log, with the time (UTC)."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as file:
        file.write(f"[{datetime.now(UTC).isoformat(timespec='seconds')}] {message}\n")


# Run by the intermediate process: starts the work in a new session with its output appended to
# the log, then exits, which makes the work a child of init: a stop or restart of the server
# (which ends every descendant of the server) leaves it, and what it is paid to do, alone.
_LAUNCHER = """
import subprocess, sys
with open(sys.argv[1], "ab") as output:
    subprocess.Popen(
        sys.argv[2:],
        stdin=subprocess.DEVNULL,
        stdout=output,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
"""


def start_process(command: list[str], log: Path) -> None:
    """Start `command` detached from this process, appending its output to `log`; the
    environment is inherited unchanged. Raises when the command cannot be started."""
    log.parent.mkdir(parents=True, exist_ok=True)
    launcher = subprocess.Popen(
        [sys.executable, "-c", _LAUNCHER, str(log), *command],
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    if launcher.wait(timeout=60) != 0:  # reaped here, so it leaves no zombie
        raise RuntimeError(f"could not start {command[3:7]}")
