"""Keeps a rewritten book `SECTIONS_AHEAD` sections ahead of the reader: when a page is shown,
when the server starts (for the book last shown) and every `WRITE_AHEAD_CHECK_SECONDS` after
(app/main.py), and fewer than that many written sections follow the reader,
`leveler rewrite next --until-ahead` starts and writes one section, then exits. Its model calls
go through the Message Batches API at half price, with no time limit, and are made directly
(full price) only while fewer than `DIRECT_WITHIN_SECTIONS` (rewrite/ahead.py) written sections
follow the reader.

The writer is detached from the server: `start_process` starts it through an intermediate
process that exits at once, in a new session, so the writer's parent is the system's init and a
stop or restart of the server (which ends every descendant of the server) leaves it, and the
section it is paid to write, alone. The server keeps no process handle: whether a writer is at
work is whether some process holds the reading run's lock (`ahead.a_writer_is_at_work`). A
writer exits after one section, so each section is written by the code on disk when it starts,
and the periodic check starts the next writer within 15 seconds of the writer lock's release if
the buffer is still short. The lock is released as soon as the section is published; the process
goes on to write that section's meanings under a second lock (`ahead.meanings_lock`) while the
next writer already works, and a section left without meanings gets them from the next writer.

Spending ceiling: one process writes at most one section, costing at most
`write_ahead_max_cost`, and prepares the section after it under a second ceiling of the same
size (a preparation has cost a few cents; what it cost counts against the cost limit of the
section it is for). The smaller steps of a process have fixed ceilings (rewrite/cli.py): $0.50
for a chapter's break ratings (this section's chapter and, at a chapter's end, the next one's),
$0.10 for the ambiguity answers and $0.50 for the meanings of a section, for the section written
and for at most 3 earlier sections left without meanings. A process starts only when fewer than
`SECTIONS_AHEAD` written sections follow the reader and no writer holds the lock.

A writer that ended without publishing its section (a crash, a kill, an error it could not wait
out) is started again: at most `len(RESTART_WAIT_SECONDS)` more times for the same section, each
no sooner after the start before it than its wait. A writer started again reuses every reply
the earlier ones were given and collects the batches they left (rewrite/paid.py), and a reused
reply counts against the same ceilings, so the starts of one section together stay under one
section's ceiling; the limit on starts is there so that a fault that repeats cannot loop for
ever. After the last one the write-ahead of that book is stopped until the server restarts or
the book gets a section some other way: the reason is appended to the book's `write-ahead.log`
and shown on the home page (`WriteAhead.trouble`). A writer that found nothing to write (the
book is finished) says so (`ahead.note_nothing_to_write`) and is not started again.
A process runs with the server's inputs and environment (the model key must be in it).
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from leveler.app.settings import AppSettings
from leveler.lanes.settings import LaneSettings
from leveler.rewrite.ahead import READING_RUN, a_writer_is_at_work, nothing_to_write

# Written sections kept after the one being read: the longest lead of a first card plus the next
# section, so that every section a block assigns words for (`assign_sections`) is written, and
# the next one is finished, built and on the reader's device well before the current one ends.
SECTIONS_AHEAD = max(LaneSettings().lead_sections) + 1

# How often the server looks again whether the next writer should start.
WRITE_AHEAD_CHECK_SECONDS = 15  # cheap: in-memory state and one lock tried

# After a writer that published nothing: the least seconds between the start before and each
# further start for the same section. Short first (a kill or a reboot is over at once), long
# last (an outage the writer itself waits out for 6 hours has by then outlasted it).
RESTART_WAIT_SECONDS = (60.0, 600.0, 3600.0)

Start = Callable[[list[str], Path], None]


@dataclass
class Starts:
    """The writers started for one section of a book: the book had `section_count` sections."""

    section_count: int
    count: int = 0
    last: float = 0.0  # on the write-ahead's clock
    given_up: bool = False


# Run by the intermediate process: starts the writer in a new session with its output appended
# to the log, then exits, which makes the writer a child of init.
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
        raise RuntimeError(f"could not start {command[:3]}")


class WriteAhead:
    def __init__(
        self,
        settings: AppSettings,
        start: Start = start_process,
        writer_at_work: Callable[[Path], bool] = a_writer_is_at_work,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.settings = settings
        self.start = start
        self.writer_at_work = writer_at_work
        self.clock = clock
        self.starts: dict[str, Starts] = {}  # by source book: the section now being written
        self.lock = threading.Lock()  # page turns and the periodic check call from threads

    def command(self, source_book: str) -> list[str]:
        settings = self.settings
        return [
            *(sys.executable, "-c", "from leveler.cli import main; main()"),
            *("rewrite", "next", source_book, "--until-ahead", str(SECTIONS_AHEAD)),
            *("--max-cost", str(settings.write_ahead_max_cost)),
            *("--lexicon", str(settings.lexicon), "--observations", str(settings.observations)),
            *("--facts", str(settings.facts), "--private-repo", str(settings.private_repo)),
        ]

    def reader_opened(self, source_book: str, chapter: int, chapter_count: int) -> bool:
        """The reader was shown a page of `chapter` (0-based) of the rewritten book, which has
        `chapter_count` sections so far. Returns whether a writer was started."""
        if self.settings.write_ahead_max_cost is None:
            return False
        if chapter_count - 1 - chapter >= SECTIONS_AHEAD:
            return False
        book_dir = self.settings.private_repo / "rewrites" / source_book
        log = book_dir / "write-ahead.log"
        with self.lock:
            if self.writer_at_work(book_dir / READING_RUN):
                return False
            starts = self.starts.get(source_book)
            if starts is None or starts.section_count != chapter_count:
                starts = self.starts[source_book] = Starts(chapter_count)
            elif starts.given_up or nothing_to_write(book_dir / READING_RUN, chapter_count):
                return False
            elif starts.count > len(RESTART_WAIT_SECONDS):
                # the last writer too ended without publishing the section
                starts.given_up = True
                _append(log, self._given_up_message(source_book, starts))
                return False
            elif self.clock() - starts.last < RESTART_WAIT_SECONDS[starts.count - 1]:
                return False
            if starts.count:
                _append(
                    log,
                    f"the writer of section {chapter_count + 1} of {source_book} ended without "
                    f"publishing it: start {starts.count + 1} of {len(RESTART_WAIT_SECONDS) + 1}",
                )
            self.start(self.command(source_book), log)
            starts.count += 1
            starts.last = self.clock()
        return True

    @staticmethod
    def _given_up_message(source_book: str, starts: Starts) -> str:
        return (
            f"Writing ahead of {source_book} has stopped: {starts.count} writers in a row ended "
            f"without publishing section {starts.section_count + 1}. The reasons are above in "
            "write-ahead.log; it starts again when the server is restarted."
        )

    def trouble(self) -> list[str]:
        """What the owner should know: one message per book whose write-ahead has stopped."""
        with self.lock:
            return [
                self._given_up_message(book, starts)
                for book, starts in sorted(self.starts.items())
                if starts.given_up
            ]


def _append(log: Path, message: str) -> None:
    """One line of the server's own in the book's write-ahead log, with the time (UTC)."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as file:
        file.write(f"[{datetime.now(UTC).isoformat(timespec='seconds')}] {message}\n")
