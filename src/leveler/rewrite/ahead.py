"""Writing ahead of the reader: which chapter holds the next section to retell.

A book's reading run (`<private repo>/rewrites/<book>/reading`) is the one run the reader's
book is published from: `leveler rewrite next` adds one section to it at a time, and the app
starts that command, one process per section, when fewer than a buffer of written sections
follow the page shown and no process holds the run's lock (`a_writer_is_at_work`;
app/write_ahead.py). Its calls go through the Message Batches API unless the reader is
about to run out of written sections.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import tempfile
import time
from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager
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


def last_shown_chapter(events_path: Path, book: str) -> int | None:
    """The chapter (0-based) of the latest `shown` event of `book` in the reader's event log,
    None when the book was never shown. Only lines that can be `shown` events are parsed."""
    if not events_path.exists():
        return None
    latest: ReadingEvent | None = None
    with events_path.open(encoding="utf-8") as file:
        for line in file:
            if '"shown"' not in line:
                continue
            event = ReadingEvent.model_validate_json(line)
            if event.kind == "shown" and event.book == book:
                if latest is None or event.time >= latest.time:
                    latest = event
    return None if latest is None else latest.chapter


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


# `a_writer_is_at_work` holds the lock for an instant to ask its question; a writer that meets
# it then must not take that for another writer, so it tries again for a second before stopping.
LOCK_TRIES = 5
LOCK_TRY_SECONDS = 0.25


def _lock_path(run_dir: Path) -> Path:
    """The lock file of the run at `run_dir`: in the temporary directory, named by the path."""
    name = hashlib.sha256(str(run_dir.resolve()).encode()).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / f"leveler-rewrite-next-{name}.lock"


@contextmanager
def only_writer_of(run_dir: Path) -> Iterator[None]:
    """Hold the reading run at `run_dir` for one process: a second `rewrite next` on the same
    run stops with an error instead of writing the same section twice. A writer runs for an hour
    or more (its calls go through batches) and outlives the server, so the server may be
    restarted while one is still at work. The lock is the operating system's (`flock` on a file
    in the temporary directory) and ends with the process, however it ends."""
    with _lock_path(run_dir).open("w") as lock:
        for tries_left in reversed(range(LOCK_TRIES)):
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if not tries_left:
                    raise SystemExit(f"another `rewrite next` is writing {run_dir}") from None
                time.sleep(LOCK_TRY_SECONDS)
        yield


def a_writer_is_at_work(run_dir: Path) -> bool:
    """Whether some process holds the lock of the run at `run_dir` (`only_writer_of`): the same
    lock is tried without blocking and released at once."""
    with _lock_path(run_dir).open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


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
