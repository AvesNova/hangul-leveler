"""Writing ahead of the reader: which chapter holds the next section to retell.

A book's reading run (`<private repo>/rewrites/<book>/reading`) is the one run the reader's
book is published from: `leveler rewrite next` adds one section to it at a time, and the app
starts that command, one process per section, when fewer than a buffer of written sections
follow the page shown and no process holds the run's lock (`a_writer_is_at_work`;
app/write_ahead.py). Its calls go through the Message Batches API unless the reader is
about to run out of written sections.

Two locks guard a run (`only_writer_of`, `meanings_lock`): the writer lock covers a section's
retelling up to its publication, the meanings lock the ambiguity answers and meanings written
after it, so the next writer starts while those are being written.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import tempfile
import time
from collections.abc import Callable, Collection, Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path

from leveler.books.rewritten import REWRITE_FILE
from leveler.learner.reading_events import ReadingEvent

# Written with the retelling's defaults: the passes (retelling.DEFAULT_PASSES), the plan's
# settings (plan.PlanSettings), what the rewriter is told of the reader (level.DEFAULT_PARTS)
# and the models (roles.DEFAULT_ROLES).
READING_RUN = "reading"

# The reader is in the danger zone, and model calls must be direct, when fewer than this many
# written sections follow the one last shown to them.
DIRECT_WITHIN_SECTIONS = 2


def _shown_events(events_path: Path, book: str) -> Iterator[ReadingEvent]:
    """The `shown` events of `book` in the reader's event log, in log order. Only lines that can
    be `shown` events are parsed."""
    if not events_path.exists():
        return
    with events_path.open(encoding="utf-8") as file:
        for line in file:
            if '"shown"' not in line:
                continue
            event = ReadingEvent.model_validate_json(line)
            if event.kind == "shown" and event.book == book:
                yield event


def last_shown_chapter(events_path: Path, book: str) -> int | None:
    """The chapter (0-based) of the latest `shown` event of `book` in the reader's event log,
    None when the book was never shown."""
    latest: ReadingEvent | None = None
    for event in _shown_events(events_path, book):
        if latest is None or event.time >= latest.time:
            latest = event
    return None if latest is None else latest.chapter


def greatest_shown_chapter(events_path: Path, book: str) -> int | None:
    """The greatest chapter (0-based) of `book` with any `shown` event in the reader's event log
    (the reader may have gone back, so not the latest), None when the book was never shown."""
    return max((event.chapter for event in _shown_events(events_path, book)), default=None)


def written_sections(books_dir: Path, rewritten_book: str) -> int:
    """How many sections the published rewritten book has (0 before the first)."""
    published = books_dir / rewritten_book / REWRITE_FILE
    if not published.is_file():
        return 0
    return len(json.loads(published.read_text(encoding="utf-8"))["sections"])


def sections_ahead_of_reader(shown_chapter: int | None, written: int) -> int:
    """Written sections that follow the last shown one; a book never shown has the reader
    before its first section, so all of them."""
    position = -1 if shown_chapter is None else shown_chapter
    return max(written - 1 - position, 0)


def reader_is_near_the_end(events_path: Path, books_dir: Path, rewritten_book: str) -> bool:
    """Whether fewer than `DIRECT_WITHIN_SECTIONS` written sections follow the reader."""
    ahead = sections_ahead_of_reader(
        last_shown_chapter(events_path, rewritten_book), written_sections(books_dir, rewritten_book)
    )
    return ahead < DIRECT_WITHIN_SECTIONS


# Two locks per book's reading run, one implementation (`_held`): the writer's, held while a
# process retells and publishes a section (and prepares the next), and the meanings', held while a
# process writes ambiguity answers and meanings of published sections. They are separate so that
# the next writer starts while the meanings of the last section are still being written.
WRITER_LOCK = "rewrite-next"
MEANINGS_LOCK = "meanings"

# `a_writer_is_at_work` holds the lock for an instant to ask its question; a process that meets
# it then must not take that for another holder, so it tries again for a second before stopping.
LOCK_TRIES = 5
LOCK_TRY_SECONDS = 0.25


def _lock_path(run_dir: Path, name: str = WRITER_LOCK) -> Path:
    """The lock file `name` of the run at `run_dir`: in the temporary directory, named by the
    path."""
    digest = hashlib.sha256(str(run_dir.resolve()).encode()).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / f"leveler-{name}-{digest}.lock"


@contextmanager
def _held(run_dir: Path, name: str) -> Iterator[bool]:
    """Try to hold the lock `name` of the run at `run_dir` (`flock` on a file in the temporary
    directory: the operating system's lock, which ends with the process however it ends);
    yields whether it is held, which lasts to the end of the block."""
    with _lock_path(run_dir, name).open("w") as lock:
        held = False
        for tries_left in reversed(range(LOCK_TRIES)):
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                held = True
                break
            except BlockingIOError:
                if tries_left:
                    time.sleep(LOCK_TRY_SECONDS)
        yield held


def _is_held(run_dir: Path, name: str) -> bool:
    """Whether some process holds the lock `name`: it is tried without blocking and released at
    once."""
    with _lock_path(run_dir, name).open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


@contextmanager
def only_writer_of(run_dir: Path) -> Iterator[None]:
    """Hold the reading run at `run_dir` for one process: a second `rewrite next` on the same
    run stops with an error instead of writing the same section twice. A writer runs for an hour
    or more (its calls go through batches) and outlives the server, so the server may be
    restarted while one is still at work."""
    with _held(run_dir, WRITER_LOCK) as held:
        if not held:
            raise SystemExit(f"another `rewrite next` is writing {run_dir}")
        yield


def a_writer_is_at_work(run_dir: Path) -> bool:
    """Whether some process holds the writer lock of the run at `run_dir` (`only_writer_of`)."""
    return _is_held(run_dir, WRITER_LOCK)


def meanings_lock(run_dir: Path) -> AbstractContextManager[bool]:
    """Try to hold the meanings lock of the run at `run_dir`: one process at a time writes the
    ambiguity answers and meanings of its book's published sections. Yields whether it is held;
    a process that does not get it leaves the work to the one that has it."""
    return _held(run_dir, MEANINGS_LOCK)


def meanings_are_being_written(run_dir: Path) -> bool:
    """Whether some process holds the meanings lock of the run at `run_dir`."""
    return _is_held(run_dir, MEANINGS_LOCK)


def _nothing_to_write_path(run_dir: Path) -> Path:
    return _lock_path(run_dir, "nothing-to-write").with_suffix(".txt")


def note_nothing_to_write(run_dir: Path, written: int) -> None:
    """A writer of the run at `run_dir` found nothing to write while the book had `written`
    sections (the book is finished, or enough sections follow the reader): it ended without a
    section on purpose. Kept in the temporary directory, like the locks."""
    _nothing_to_write_path(run_dir).write_text(f"{written}\n", encoding="utf-8")


def nothing_to_write(run_dir: Path, written: int) -> bool:
    """Whether a writer has noted that a book of `written` sections needed no writing."""
    path = _nothing_to_write_path(run_dir)
    return path.is_file() and path.read_text(encoding="utf-8").strip() == str(written)


def chapter_to_write(
    finished_chapters: Collection[int],
    chapter_count: int,
    section_ids: Callable[[int], list[str]],
    finished_ids: Collection[str],
) -> int | None:
    """The chapter of the next section to retell: the last chapter with a finished section
    while it has sections left, then the one after it; None when the book is done.
    `section_ids(chapter)` are that chapter's sections as planned around the finished ones."""
    if not finished_chapters:
        return 0 if chapter_count else None
    last = max(finished_chapters)
    if any(section_id not in finished_ids for section_id in section_ids(last)):
        return last
    return last + 1 if last + 1 < chapter_count else None
