"""The ledger: one line for every paid model call, kept per book in
`<private repo>/rewrites/<source book>/ledger.jsonl` (append-only).

The full call logs (`calls.jsonl` beside each kind of work, rewrite/paid.py) stay the raw record
and the source a restarted process reuses replies from; the ledger holds the few fields that
ceilings and a later cost model need, for every part of every book in one place. A line is
written right after the call's full record, by the one function that makes paid calls
(`rewrite.paid.paid_call`); a reply reused from the log is not booked again (it was booked when
it was paid for).

A line:

    book            the source book's slug
    part            preparation.parts (or `experiment`)
    label           the call's label in its raw log: a section id, `<book>/<chapter>/breaks`, ...
    role, model
    input_tokens, cached_input_tokens, output_tokens
    reasoning_tokens
                    the thinking among output_tokens (billed like the rest of them), as the
                    provider reported it; null when the reply did not say
    cost_usd        US dollars, as billed (a batch call at half price)
    route           "batch" or "direct"
    queued          when the work the call belongs to began (its process or step started), UTC;
                    null in the lines seeded from the logs written before the ledger
    started         when the request was sent (for a batch call: submitted), UTC
    finished        when the reply was in hand, UTC
    log             the raw log the full record is in, relative to the private repository
    request_id      the provider's id of the request (a batch call: its batch id)
"""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from uuid import uuid4

from leveler.stored import append_jsonl, read_jsonl

LEDGER_FILE = "ledger.jsonl"
BATCH = "batch"
DIRECT = "direct"


def ledger_path(private_repo: Path, source_book: str) -> Path:
    """Where the ledger of `source_book` is kept."""
    return private_repo / "rewrites" / source_book / LEDGER_FILE


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(frozen=True)
class Booking:
    """Where the paid calls of one piece of work are booked: the ledger of `book`, under `part`.
    `queued` is when the work began; `private_repo` makes the raw log paths relative."""

    private_repo: Path
    book: str
    part: str
    queued: str | None = field(default_factory=now)

    @property
    def path(self) -> Path:
        return ledger_path(self.private_repo, self.book)


def book_call(
    booking: Booking,
    *,
    label: str,
    role: str,
    model: str,
    usage: dict,
    cost_usd: float,
    batch: bool,
    started: str,
    finished: str,
    log: Path,
    request_id: str | None,
) -> None:
    """Append the ledger line of one paid call."""
    log_name = _log_name(booking, log)
    booking.path.parent.mkdir(parents=True, exist_ok=True)
    line = {
        "book": booking.book,
        "part": booking.part,
        "label": label,
        "role": role,
        "model": model,
        "input_tokens": usage.get("input_tokens", 0),
        "cached_input_tokens": usage.get("cached_input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "reasoning_tokens": usage.get("reasoning_tokens"),
        "cost_usd": cost_usd,
        "route": BATCH if batch else DIRECT,
        "queued": booking.queued,
        "started": started,
        "finished": finished,
        "log": log_name,
        "request_id": request_id,
    }
    with _booked_lock:
        append_jsonl(booking.path, line)


def _log_name(booking: Booking, log: Path) -> str:
    try:
        return str(log.resolve().relative_to(booking.private_repo.resolve()))
    except ValueError:
        return str(log)


def _call_key(request_id: str | None, log_name: str, label: str, started: str) -> tuple:
    """What tells one paid call from another: its provider's request id, or where and when it
    was logged for a call without one."""
    return (request_id,) if request_id is not None else (log_name, label, started)


# The calls booked in each ledger as far as it has been read: path -> (bytes read, keys).
_booked: dict[Path, tuple[int, set[tuple]]] = {}
_booked_lock = Lock()


def is_booked(
    booking: Booking, *, request_id: str | None, log: Path, label: str, started: str
) -> bool:
    """Whether the ledger of `booking` already holds this call (any part). Reads only what was
    appended since the last look."""
    key = _call_key(request_id, _log_name(booking, log), label, started)
    path = booking.path
    with _booked_lock:
        offset, keys = _booked.get(path, (0, set()))
        if path.is_file() and path.stat().st_size > offset:
            with path.open("rb") as file:
                file.seek(offset)
                tail = file.read()
            complete = tail[: tail.rfind(b"\n") + 1]  # a line being written is read next time
            for text in complete.decode("utf-8").splitlines():
                if text.strip():
                    line = json.loads(text)
                    keys.add(
                        _call_key(line["request_id"], line["log"], line["label"], line["started"])
                    )
            offset += len(complete)
        _booked[path] = (offset, keys)
        return key in keys


def read_ledger(path: Path) -> list[dict]:
    """The lines of a ledger, in the order they were written (none when it does not exist)."""
    return read_jsonl(path)


def spent(lines: list[dict], part: str | None = None) -> float:
    """US dollars of the ledger lines, of one part or of all."""
    return sum(line["cost_usd"] for line in lines if part is None or line["part"] == part)


# --- direct calls under way --------------------------------------------------

IN_FLIGHT_DIR = "in_flight"


class DirectCallNote:
    """A note, in `rewrites/<book>/in_flight/`, that a direct call of `label` is being sent by
    this process: written just before the request goes, removed once its reply is stored and
    booked or its failure is known. A note left by a process that is gone (killed during the
    call) means the call may have been paid for with nothing kept: the preparation counts it as
    a possibly paid failure (`left_behind`)."""

    def __init__(self, booking: Booking, label: str, log: Path):
        self.booking, self.label, self.log = booking, label, log
        self.path: Path | None = None

    def sending(self) -> None:
        directory = self.booking.private_repo / "rewrites" / self.booking.book / IN_FLIGHT_DIR
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"{uuid4().hex}.json"
        note = {
            "part": self.booking.part,
            "label": self.label,
            "log": _log_name(self.booking, self.log),
            "pid": os.getpid(),
            "started": now(),
        }
        self.path.write_text(json.dumps(note) + "\n", encoding="utf-8")

    def done(self) -> None:
        if self.path is not None:
            self.path.unlink(missing_ok=True)
            self.path = None


def count_left_behind(private_repo: Path, book: str, count: Callable[[dict], None]) -> int:
    """`count(note)` once for every note left behind (`left_behind`), then remove it; returns
    how many. Under a lock on the book's notes: two checks at once (the server's thread and a
    work process that ends) count a note once."""
    directory = private_repo / "rewrites" / book / IN_FLIGHT_DIR
    if not directory.is_dir():
        return 0
    with (directory / ".counting").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # released when the file is closed
        notes = left_behind(private_repo, book)
        for path, note in notes:
            count(note)
            path.unlink(missing_ok=True)
    return len(notes)


def left_behind(private_repo: Path, book: str) -> list[tuple[Path, dict]]:
    """The notes of direct calls whose process is gone (`DirectCallNote`)."""
    directory = private_repo / "rewrites" / book / IN_FLIGHT_DIR
    notes = []
    for path in sorted(directory.glob("*.json")):
        try:
            note = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue  # its call ended (or it was counted) since the listing
        if not _alive(note["pid"]):
            notes.append((path, note))
    return notes


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # another user's process of that number
    return True
