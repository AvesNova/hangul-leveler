"""What the calls of one directory have already paid for, so that a writer started again after a
crash, a kill or a reboot asks for nothing twice.

  calls.jsonl    every finished call (roles.py) with `request`, a digest of everything that was
                 sent: the same request met again is answered from its record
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
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock

from leveler.books.glossary.calls import CUT_OFF_REASONS
from leveler.stored import append_jsonl, complete_lines, read_jsonl

from .providers import BatchSlot

CALLS_FILE = "calls.jsonl"
BATCHES_FILE = "batches.jsonl"
COLLECTED = "collected"  # how a batch ended whose reply is in the call log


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
        calls = directory / CALLS_FILE
        # only this much of the log is read: what follows is this process's own
        self._log_bytes = calls.stat().st_size if calls.is_file() else 0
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
        path = self.directory / CALLS_FILE
        replies: dict[str, list[dict]] = {}
        if not self._log_bytes:
            return replies
        with path.open("rb") as file:
            lines = complete_lines(file.read(self._log_bytes), path)
        marker = json.dumps(label, ensure_ascii=False)  # cheap: most lines are other labels'
        for line in lines:
            if marker not in line:
                continue
            record = json.loads(line)
            if record["section"] != label or "request" not in record:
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
