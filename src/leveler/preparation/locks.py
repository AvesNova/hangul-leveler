"""One process at a time works on one part of one book (`working_on`), and anyone can ask which
pieces it works on (`at_work`).

A lock is the operating system's (`flock` on a file in the temporary directory, named by the
book's directory and the part): it ends with its process however the process ends, so a crash
leaves no lock behind. The holder writes the pieces it works on beside it.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

# `at_work` holds a lock for an instant to ask its question; a process that meets it then must
# not take that for another holder, so it tries again for a second before giving up.
LOCK_TRIES = 5
LOCK_TRY_SECONDS = 0.25

# A process started for a part (`mark_starting`) counts as at work for this long before it holds
# the lock (a Python process takes a second or two to get there), so that a check made meanwhile
# does not start the same work again. One that never gets there frees the part after it.
STARTING_SECONDS = 120.0


def lock_path(private_repo: Path, book: str, name: str) -> Path:
    """The lock file `name` of `book` (a source book) in `private_repo`."""
    where = (private_repo / "rewrites" / book).resolve()
    digest = hashlib.sha256(f"{where}\n{name}".encode()).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / f"leveler-{name}-{digest}.lock"


def _pieces_path(private_repo: Path, book: str, part: str) -> Path:
    return lock_path(private_repo, book, part).with_suffix(".json")


def _starting_path(private_repo: Path, book: str, part: str) -> Path:
    return lock_path(private_repo, book, part).with_suffix(".starting.json")


def mark_starting(private_repo: Path, book: str, part: str, pieces: list) -> None:
    """A process for `pieces` of `part` of `book` is being started (see `STARTING_SECONDS`)."""
    record = {"pieces": pieces, "time": time.time()}
    _starting_path(private_repo, book, part).write_text(json.dumps(record), "utf-8")


@contextmanager
def working_on(private_repo: Path, book: str, part: str, pieces: list) -> Iterator[bool]:
    """Try to hold the lock of `part` of `book`; yields whether it is held, which lasts to the
    end of the block. While held, `pieces` (section ids or chapter indices) are what
    `at_work` says."""
    with lock_path(private_repo, book, part).open("w") as lock:
        held = False
        for tries_left in reversed(range(LOCK_TRIES)):
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                held = True
                break
            except BlockingIOError:
                if tries_left:
                    time.sleep(LOCK_TRY_SECONDS)
        if held:
            _pieces_path(private_repo, book, part).write_text(json.dumps(pieces), "utf-8")
        # this process has started, whether it holds the lock or another one does
        _starting_path(private_repo, book, part).unlink(missing_ok=True)
        yield held


def at_work(private_repo: Path, book: str, part: str) -> list | None:
    """The pieces some process works on in `part` of `book` (or is being started for); None
    when none holds the lock."""
    with lock_path(private_repo, book, part).open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            path = _pieces_path(private_repo, book, part)
            return json.loads(path.read_text("utf-8")) if path.is_file() else []
    starting = _starting_path(private_repo, book, part)
    if starting.is_file():
        record = json.loads(starting.read_text("utf-8"))
        if time.time() - record["time"] < STARTING_SECONDS:
            return record["pieces"]
    return None
