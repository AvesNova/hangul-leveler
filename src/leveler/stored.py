"""Files written so that a crash, a kill or a power cut leaves them usable.

  write_whole   a whole file: its old content or its new one, never half of the new
  append_jsonl  one record at the end of a JSON-lines log
  read_jsonl    the records of such a log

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
from pathlib import Path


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


def append_jsonl(path: Path, record: dict) -> None:
    """Append `record` as one line of the log at `path`, flushed to the disk. The line is
    written in one piece under a lock on the file, so the lines of two writers never mix, and
    half a line left at the end by a killed writer is first moved to `<name>.incomplete`."""
    line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
    descriptor = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        _set_aside_incomplete_end(path, descriptor)
        written = 0
        while written < len(line):
            written += os.write(descriptor, line[written:])
        os.fsync(descriptor)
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
