"""Files written so that a crash, a kill or a power cut leaves them usable.

  write_whole   a whole file: its old content or its new one, never half of the new
  append_jsonl  one record at the end of a JSON-lines log
  read_jsonl    the records of such a log
  FoldedLog     what such a log comes to, kept up to date by reading only what was added

A process killed while it appends can leave half a line at the end of a log: a line with no
line end. `read_jsonl` leaves it out and says so on stderr; the next `append_jsonl` moves it to
`<name>.incomplete` beside the log before it writes, so the new record is not glued to it and
nothing is deleted. A complete line that is not JSON is not such a leftover and raises.
"""

from __future__ import annotations

import fcntl
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from threading import RLock


def write_whole(path: Path, text: str) -> None:
    """Write `text` as the whole content of `path`: to a temporary file beside it, flushed to
    the disk, then renamed over it. A reader meanwhile, or after a crash at any moment, finds
    the old file or the new one."""
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as file:
        file.write(text)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)
    _flush_directory(path.parent)


def _flush_directory(directory: Path) -> None:
    """Make a rename in `directory` last through a power cut."""
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _line_of(record: dict) -> bytes:
    return (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")


def append_jsonl(path: Path, record: dict) -> os.stat_result:
    """Append `record` as one line of the log at `path`, flushed to the disk. The line is
    written in one piece under a lock on the file, so the lines of two writers never mix, and
    half a line left at the end by a killed writer is first moved to `<name>.incomplete`.
    Returns the file's status right after the line."""
    line = _line_of(record)
    descriptor = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        _set_aside_incomplete_end(path, descriptor)
        written = 0
        while written < len(line):
            written += os.write(descriptor, line[written:])
        os.fsync(descriptor)
        return os.fstat(descriptor)
    finally:
        os.close(descriptor)  # which releases the lock


INCOMPLETE_END_READ_BYTES = 1 << 16


def _set_aside_incomplete_end(path: Path, descriptor: int) -> None:
    """Move what follows the log's last line end, if anything, to `<name>.incomplete`."""
    size = os.fstat(descriptor).st_size
    if size == 0 or os.pread(descriptor, 1, size - 1) == b"\n":
        return
    start = size
    while start > 0:  # backwards to the last line end
        step = min(INCOMPLETE_END_READ_BYTES, start)
        found = os.pread(descriptor, step, start - step).rfind(b"\n")
        if found >= 0:
            start = start - step + found + 1
            break
        start -= step
    leftover = os.pread(descriptor, size - start, start)
    with path.with_name(path.name + ".incomplete").open("ab") as aside:
        aside.write(leftover + b"\n")
        aside.flush()
        os.fsync(aside.fileno())
    os.ftruncate(descriptor, start)
    print(
        f"{path}: an incomplete last line ({len(leftover)} bytes, from a writer that was "
        f"stopped) was moved to {path.name}.incomplete",
        file=sys.stderr,
    )


def complete_lines(data: bytes, path: Path) -> list[str]:
    """The lines of a log's bytes that end with a line end; an incomplete last line is left
    out and reported on stderr."""
    end = data.rfind(b"\n") + 1
    if end < len(data):
        print(
            f"{path}: its incomplete last line ({len(data) - end} bytes, from a writer that was "
            "stopped or is writing now) is left out",
            file=sys.stderr,
        )
    # split at line feeds only: a record's text may hold other characters `str.splitlines` breaks at
    return data[:end].decode("utf-8").split("\n")[:-1]


def read_jsonl(path: Path) -> list[dict]:
    """The records of the JSON-lines log at `path`, in order; none when it does not exist. An
    incomplete last line is left out (see the module's note); any other line that is not JSON
    raises."""
    if not path.exists():
        return []
    return [json.loads(line) for line in complete_lines(path.read_bytes(), path) if line.strip()]


class FoldedLog[Folded]:
    """What the JSON-lines log at `path` comes to when its records are taken in one by one:
    `take(folded, record)` changes the value that `empty()` made. The value is kept, and only what
    was appended since the last look is read.

    Everything is read again, into a new value, when the file shrank, was replaced or deleted, or
    was written over: when its last line read is no longer where it was, or its time changed and
    its length did not. (An earlier line changed in place is not noticed when the next look comes
    only after a further append: logs are append-only.) The same after any error, so that a record
    that cannot be read or taken in raises at every look and is never passed over. An incomplete
    last line is left out as in `read_jsonl`.

    The value changes with the log. A thread that needs it to stand still holds `lock`."""

    def __init__(
        self, path: Path, empty: Callable[[], Folded], take: Callable[[Folded, dict], None]
    ) -> None:
        self.path = path
        self.lock = RLock()
        self._empty, self._take = empty, take
        self._start_over()

    def _start_over(self) -> None:
        self._folded = self._empty()
        self._end = 0  # the bytes taken in: up to a line end
        self._last_line = b""  # the last of them
        self._seen: tuple[int, ...] | None = None  # the file as last looked at; None: no file

    def current(self) -> Folded:
        """The value of the log as it is now."""
        with self.lock:
            try:
                if _identity(self.path.stat()) != self._seen:
                    self._read_added()
            except FileNotFoundError:
                if self._seen is not None:
                    self._start_over()
            return self._folded

    def append(self, record: dict) -> None:
        """Take `record` in and append it to the log. One that cannot be taken in raises and never
        reaches the file."""
        with self.lock:
            folded, line = self.current(), _line_of(record)
            try:
                self._take(folded, json.loads(line))  # as it will be read
                status = append_jsonl(self.path, record)
            except BaseException:
                self._start_over()
                raise
            if status.st_size == self._end + len(line):
                self._end, self._last_line = status.st_size, line
                self._seen = _identity(status)
            else:  # another process wrote in between, and its line comes first
                self._start_over()

    def _read_added(self) -> None:
        with self.path.open("rb") as file:
            status = os.fstat(file.fileno())
            if not self._goes_on(file.fileno(), status):
                self._start_over()
            file.seek(self._end)
            added = file.read(status.st_size - self._end)
        try:
            for line in complete_lines(added, self.path):
                if line.strip():
                    self._take(self._folded, json.loads(line))
        except BaseException:
            self._start_over()
            raise
        complete = added[: added.rfind(b"\n") + 1]
        if complete:
            self._end += len(complete)
            self._last_line = complete[complete.rfind(b"\n", 0, -1) + 1 :]
        self._seen = _identity(status)

    def _goes_on(self, descriptor: int, status: os.stat_result) -> bool:
        """Whether the open file is the one read before, with nothing but lines added."""
        if self._seen is None:
            return False
        device, inode, size, _ = self._seen
        start = self._end - len(self._last_line)
        return (
            (status.st_dev, status.st_ino) == (device, inode)
            and status.st_size >= self._end
            and status.st_size != size
            and os.pread(descriptor, len(self._last_line), start) == self._last_line
        )


def _identity(status: os.stat_result) -> tuple[int, int, int, int]:
    return status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns
