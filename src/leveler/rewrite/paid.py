"""Paid model calls: the function that makes one (`paid_call`; many at once, as one batch, are
`paid_batch.py`'s), and what the calls of one
directory have already paid for, so that a process started again after a crash, a kill or a
reboot asks for nothing twice.

Every single paid call, of every pass (the rewrite loop's `Calls`, and the term list's and
ambiguity passes' attempts), goes through `paid_call`: its full record is appended to its label's
file in its directory's `calls/` as soon as the reply is in hand, and then one line to the book's
ledger (preparation/ledger.py) when the work is booked to a book and a part.

  calls/<label>.jsonl
                 every finished call (roles.py) of one label, the record's `section`: a section
                 id for a retelling, `<book>/<chapter>/words` for a chapter's word meanings (a
                 slash makes a folder). A file ends with its section, so none grows with the
                 book. `request` is a digest of everything that was sent: the same request met
                 again is answered from its record
  batches.jsonl  one line when a call is submitted as a batch ({request, batch}) and one when
                 that batch will not be asked about again ({batch, ended}): a batch without the
                 second line is still owed a reply, which the next process collects

A stored reply answers only a request that is the same in every byte (model settings, system
prompt, messages, schema), so the reply is one the model gave to exactly this question; when
the plan, the prompts or the learner model changed meanwhile the request differs and is asked
anew. A request the code makes twice on purpose to get a second answer (an `ease` pass started
again from the same text) gets the stored replies in the order they were given, one each. A
reply cut off at the output limit is never reused: asking again may give a whole one.

Only what was in the log when this process first looked is reused: the process's own calls are
never played back to it.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock

from leveler.books.glossary.calls import CUT_OFF_REASONS, timed_call
from leveler.preparation.ledger import Booking, book_call, is_booked
from leveler.stored import append_jsonl, complete_lines, read_jsonl, write_whole

from .providers import (
    BatchSlot,
    Completion,
    FaultAfterSending,
    NoListedPrice,
    Provider,
    ProviderError,
)

CALLS_DIRECTORY = "calls"
BATCHES_FILE = "batches.jsonl"
COLLECTED = "collected"  # how a batch ended whose reply is in the call log

# a file name in each part, so that a label can name a file and never one outside `calls/`
_LABEL = re.compile(r"\w[\w.\-]*(/\w[\w.\-]*)*")


def calls_path(directory: Path, label: str) -> Path:
    """The log of the calls made under `label` in `directory`; raises ValueError for a label
    that cannot name a file (an empty one, say)."""
    if not isinstance(label, str) or not _LABEL.fullmatch(label):
        raise ValueError(f"a paid call cannot be logged under the label {label!r}")
    return directory / CALLS_DIRECTORY / f"{label}.jsonl"


def request_digest(settings: dict, system: str, messages: list[dict], schema: dict | None) -> str:
    """A digest of one request: the role's settings (provider, model, effort, thinking, output
    limit), the system prompt, the messages and the reply's schema."""
    request = {"settings": settings, "system": system, "messages": messages, "schema": schema}
    text = json.dumps(request, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


class RecordedBatchSlot(BatchSlot):
    """A call's batch, noted in the directory's `batches.jsonl` (`PaidWork.batch_slot`)."""

    def __init__(self, path: Path, request: str, batch_id: str | None):
        self.path = path
        self.request = request
        self.batch_id = batch_id

    def submitted(self, batch_id: str) -> None:
        self.batch_id = batch_id  # a second try of this call waits for it, and submits nothing
        append_jsonl(self.path, {"time": _now(), "request": self.request, "batch": batch_id})

    def ended(self, batch_id: str, how: str) -> None:
        if self.batch_id == batch_id:
            self.batch_id = None
        append_jsonl(self.path, {"time": _now(), "batch": batch_id, "ended": how})


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class PaidWork:
    """The paid replies and the batches still owed a reply of one directory's calls, as they
    were when this object was made. Safe to use from several threads."""

    def __init__(self, directory: Path):
        self.directory = directory
        # only this much of each log is read: what follows is this process's own
        self._log_bytes = {
            path: path.stat().st_size for path in (directory / CALLS_DIRECTORY).rglob("*.jsonl")
        }
        self._replies: dict[str, dict[str, list[dict]]] = {}  # label -> request -> records left
        self._lock = Lock()
        ended = set()
        self._owed: dict[str, list[str]] = {}  # request -> batches without a reply, oldest first
        for line in read_jsonl(directory / BATCHES_FILE):
            if "ended" in line:
                ended.add(line["batch"])
            else:
                self._owed.setdefault(line["request"], []).append(line["batch"])
        for request, batches in self._owed.items():
            self._owed[request] = [batch for batch in batches if batch not in ended]

    def _load(self, label: str) -> dict[str, list[dict]]:
        """The reusable records of `label`, by request, in the order they were logged."""
        path = calls_path(self.directory, label)
        replies: dict[str, list[dict]] = {}
        if path not in self._log_bytes:
            return replies
        with path.open("rb") as file:
            lines = complete_lines(file.read(self._log_bytes[path]), path)
        for line in lines:
            record = json.loads(line)
            if record["section"] != label:
                raise ValueError(f"{path} holds a call of {record['section']!r}")
            if "request" not in record:  # logged before requests were digested
                continue
            if record["batch"]:
                # its batch needs no collecting, even if the process stopped before noting so
                for batches in self._owed.values():
                    if record["request_id"] in batches:
                        batches.remove(record["request_id"])
            if record["stop_reason"] not in CUT_OFF_REASONS:
                replies.setdefault(record["request"], []).append(record)
        return replies

    def reply(self, label: str, request: str) -> dict | None:
        """The call record of the oldest stored reply to `request` under `label` that this
        process has not used yet; None when there is none."""
        with self._lock:
            if label not in self._replies:
                self._replies[label] = self._load(label)
            left = self._replies[label].get(request)
            return left.pop(0) if left else None

    def batch_slot(self, request: str) -> RecordedBatchSlot:
        """The slot of a call about to be made: it holds the oldest batch submitted for
        `request` that is still owed a reply and that no other call of this process took."""
        with self._lock:
            owed = self._owed.get(request)
            batch_id = owed.pop(0) if owed else None
        return RecordedBatchSlot(self.directory / BATCHES_FILE, request, batch_id)


# While `reusing_paid_work` is active: the paid work of each directory calls are logged to, one
# `PaidWork` per directory for the whole process, so that it is read before any call of the
# process has logged there (the writer of a section and its thread preparing the next section
# log to the same directory). Module-level, like `roles.calling_in_batches`.
_paid_work: dict[Path, PaidWork] | None = None
_paid_work_lock = Lock()


@contextmanager
def reusing_paid_work() -> Iterator[None]:
    """Calls made inside the block answer a request from its directory's call log when the
    same request was answered there before this process started, and collect the batches an
    earlier process submitted and never read. For work that is started again after a crash; a
    command run on purpose to get new answers must stay outside. Inside another such block (a
    command run as a step of the preparation, whose steps run side by side) the outer one
    goes on."""
    global _paid_work
    if _paid_work is not None:
        yield
        return
    _paid_work = {}
    try:
        yield
    finally:
        _paid_work = None


def paid_work_of(directory: Path) -> PaidWork | None:
    """The paid work of `directory` while `reusing_paid_work` is active, else None."""
    if _paid_work is None:
        return None
    with _paid_work_lock:
        key = directory.resolve()
        if key not in _paid_work:
            _paid_work[key] = PaidWork(directory)
        return _paid_work[key]


# One lock for every write to a directory's `prompts/`, shared by all calls of the process.
_prompt_lock = Lock()


def save_prompt(directory: Path, system: str) -> str:
    """Keep the system prompt once, as `prompts/<digest>.txt` in `directory`; its digest."""
    digest = hashlib.sha256(system.encode()).hexdigest()[:12]
    path = directory / "prompts" / f"{digest}.txt"
    with _prompt_lock:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            write_whole(path, system)
    return digest


@dataclass(frozen=True)
class CallLog:
    """Where paid calls are logged (`directory`'s `calls/`) and booked (`booking`, None for
    calls that are no book's work, such as tests)."""

    directory: Path
    booking: Booking | None = None


@dataclass
class PaidReply:
    completion: Completion
    cost_usd: float
    reused: bool  # answered from the log: paid for by an earlier process
    latency_ms: float = 0.0


def completion_of_record(stored: dict) -> Completion:
    """The completion a stored call record holds."""
    return Completion(
        text=stored["reply"],
        model=stored["model"],
        stop_reason=stored["stop_reason"],
        usage=stored["usage"],
        request_id=stored["request_id"],
        reasoning=stored["reasoning"],
        batch=stored["batch"],
    )


def _book_if_unbooked(log: CallLog, stored: dict) -> None:
    """Book a stored reply whose ledger line is missing: the reply reaches the call log before
    the ledger, so a process stopped between the two left it paid for and unbooked."""
    label = stored["section"]
    path = calls_path(log.directory, label)
    if is_booked(
        log.booking, request_id=stored["request_id"], log=path, label=label, started=stored["time"]
    ):
        return
    started = datetime.fromisoformat(stored["time"])
    finished = started + timedelta(milliseconds=stored["latency_ms"])
    book_call(
        log.booking,
        label=label,
        role=stored["role"],
        model=stored["model"],
        usage=stored["usage"],
        cost_usd=stored["cost_usd"],
        batch=stored["batch"],
        started=stored["time"],
        finished=finished.isoformat(timespec="seconds"),
        log=path,
        request_id=stored["request_id"],
    )


def call_record(
    completion: Completion,
    cost_usd: float,
    *,
    label: str,
    role: str,
    settings: dict,
    system: str,
    messages: list[dict],
    has_schema: bool,
    request: str,
    started: datetime,
    latency_ms: float,
) -> dict:
    """The full record of a paid call, as every call log has it. `system` is the digest of the
    system prompt (`save_prompt`), `request` that of the whole request (`request_digest`)."""
    return {
        "time": started.isoformat(timespec="seconds"),
        "section": label,
        "role": role,
        "settings": settings,
        "system": system,
        "messages": messages,
        "schema": has_schema,
        "reply": completion.text,
        "reasoning": completion.reasoning,
        "model": completion.model,
        "stop_reason": completion.stop_reason,
        "usage": completion.usage,
        "batch": completion.batch,
        "cost_usd": cost_usd,
        "latency_ms": round(latency_ms),
        "request_id": completion.request_id,
        "request": request,
    }


def paid_call(
    log: CallLog,
    label: str,
    role: str,
    settings: dict,
    provider: Provider,
    system: str,
    messages: list[dict],
    params: dict,
    cost_of: Callable[[Completion], float],
    before_paying: Callable[[], None] = lambda: None,
) -> PaidReply:
    """One call under `label`: answered from the directory's log when `reusing_paid_work` is
    active and the same request was paid for before, else made once (`calls.timed_call`, which
    raises `ProviderError`; a fault of the code after a direct request went, `FaultAfterSending`)
    after `before_paying()` (a cost ceiling's check). A batch the call submits is noted in
    `batches.jsonl`, so a process stopped while it waits leaves it to be collected. The reply's
    full record is appended to the label's log as soon as it is in hand, then its ledger line.
    `settings` are the role's settings, part of the request's identity."""
    path = calls_path(log.directory, label)  # raises before anything is paid
    request = request_digest(settings, system, messages, params.get("schema"))
    path.parent.mkdir(parents=True, exist_ok=True)
    paid = paid_work_of(log.directory)
    call_params = dict(params)
    slot = None
    if paid is not None:
        stored = paid.reply(label, request)
        if stored is not None:
            if log.booking is not None:
                _book_if_unbooked(log, stored)  # its process may have stopped before booking it
            return PaidReply(completion_of_record(stored), stored["cost_usd"], reused=True)
        call_params["batch_slot"] = slot = paid.batch_slot(request)
    note = None
    if log.booking is not None:
        from leveler.preparation.ledger import DirectCallNote

        call_params["direct_note"] = note = DirectCallNote(log.booking, label, path)
    before_paying()
    started = datetime.now(UTC)
    try:
        result = timed_call(provider, system, messages, call_params)
    except ProviderError as error:
        error.provider = provider.name  # whose network or server to wait for
        if note is not None:
            note.done()  # the failure is noted with its kind (and a possible payment) instead
        raise
    except Exception as error:  # a fault of the code: noted as a permanent failure instead
        sent = note is not None and note.path is not None
        if note is not None:
            note.done()
        if sent:  # its request had gone: it may have been paid for, once
            raise FaultAfterSending(f"{type(error).__name__}: {error}") from error
        raise
    finished = _now()
    completion = result.completion
    try:
        cost = cost_of(completion)
    except NoListedPrice as error:  # a reply that does not say what was billed: paid all the same
        if note is not None:
            note.done()
        raise FaultAfterSending(f"the cost of a reply is not known: {error}") from error
    record = call_record(
        completion,
        cost,
        label=label,
        role=role,
        settings=settings,
        system=save_prompt(log.directory, system),
        messages=messages,
        has_schema=params.get("schema") is not None,
        request=request,
        started=started,
        latency_ms=result.latency_ms,
    )
    append_jsonl(path, record)
    if slot is not None and completion.batch:
        slot.ended(completion.request_id, COLLECTED)  # only now: the reply is in the log
    if log.booking is not None:
        book_call(
            log.booking,
            label=label,
            role=role,
            model=completion.model,
            usage=completion.usage,
            cost_usd=cost,
            batch=completion.batch,
            started=record["time"],
            finished=finished,
            log=path,
            request_id=completion.request_id,
        )
    if note is not None:
        note.done()  # the reply is stored and booked
    return PaidReply(
        completion,
        cost,
        reused=False,
        latency_ms=result.latency_ms,
    )
