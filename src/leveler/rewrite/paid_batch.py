"""Many paid calls that do not depend on each other, sent as one batch (`PaidBatches`).

A batch is paid for once it is sent, whether or not anybody reads its results, so what was sent is
on disk before it goes and until its replies are in the call log:

  open_batch.json   the one batch of the directory that is not collected yet: when it was sent, its
                    calls (the digest of each request, which is its id in the batch, with its
                    messages) and what a call's record needs besides. Written before the batch is
                    submitted, with `batch` null; `batch` is its id as soon as the answer names it.
                    Deleted when everything it says is in the call log
  calls/<label>.jsonl
                    a record for each reply, as `paid.paid_call` writes them, at the batch price
  batches.jsonl     a line for each batch that will not be asked about again and how it ended

While `open_batch.json` is there nothing else can be sent. `collect` waits for the batch, whichever
process sent it. When its id is not known (the answer to the submission was lost, or the process was
killed before it came), `collect` looks among the account's batches created since for the one with
the same calls. The ids of a batch's requests can be read only from its results, so a batch of the
same size is waited for and then compared. If `collect` has looked for `SETTLED` and found none, it
never arrived, and the calls are free to be sent again.

A call that errored, expired or was cancelled is not billed and leaves no record. These calls are
booked to no book's ledger."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import monotonic

from leveler.errors import Refusal
from leveler.stored import append_jsonl, read_jsonl, write_whole

from .paid import BATCHES_FILE, call_record, calls_path, request_digest, save_prompt
from .providers import (
    BATCH_POLL_SECONDS,
    PERMANENT,
    POSSIBLY_PAID,
    BatchProvider,
    BatchRequest,
    BatchState,
    Completion,
    Provider,
    ProviderError,
    check_price,
    reply_cost,
)
from .roles import RoleSettings, call_params

OPEN_BATCH_FILE = "open_batch.json"
# How long a lost submission is looked for before it counts as never arrived. Counted from the first
# look: the submission itself may have waited 10 minutes for its answer.
SETTLED = timedelta(minutes=10)
# How far before the submission, by this machine's clock, its batch is looked for: more than that
# clock can plausibly be ahead of the provider's.
LOOK_BACK = timedelta(days=3)
LOOKS_PER_LINE = 30  # a line about a batch under way every 5 minutes
FAILED_LOOKS = 90  # in a row, before the wait is given up (15 minutes and more)


class BatchResultsGone(RuntimeError):
    """A batch was paid for and its results can no longer be read."""


@dataclass(frozen=True)
class OpenBatch:
    """The content of `open_batch.json`."""

    time: str  # just before it was submitted
    label: str
    role: str
    settings: dict
    system: str  # the digest of the system prompt
    calls: dict[str, list[dict]]  # request digest -> messages
    batch: str | None = None


@dataclass
class Collected:
    """A batch whose replies are all in the call log."""

    batch: str
    costs: dict[str, float] = field(default_factory=dict)  # of each request with a reply
    failures: dict[str, str] = field(default_factory=dict)  # why each other request has none

    @property
    def cost(self) -> float:
        return sum(self.costs.values())


def _now() -> datetime:
    return datetime.now(UTC)


class PaidBatches:
    """The batches of one directory. Only one process at a time may use it."""

    def __init__(
        self,
        directory: Path,
        provider_factory: Callable[[RoleSettings], Provider],
        tell: Callable[[str], None] = lambda line: None,
    ) -> None:
        self.directory, self.provider_factory, self.tell = directory, provider_factory, tell
        self.path = directory / OPEN_BATCH_FILE

    @property
    def open(self) -> OpenBatch | None:
        """The batch that is sent, or may be, and not collected."""
        if not self.path.exists():
            return None
        return OpenBatch(**json.loads(self.path.read_text(encoding="utf-8")))

    def _write_open(self, batch: OpenBatch) -> None:
        write_whole(self.path, json.dumps(asdict(batch), ensure_ascii=False))

    def _provider(self, settings: RoleSettings) -> BatchProvider:
        check_price(settings.provider, settings.model)
        provider = self.provider_factory(settings)
        if not isinstance(provider, BatchProvider):
            raise Refusal(f"the {provider.name} provider has no batch calls (only anthropic does)")
        return provider

    def submit(
        self,
        label: str,
        role: str,
        settings: RoleSettings,
        system: str,
        conversations: list[list[dict]],
        schema: dict,
        most: float,
    ) -> str:
        """Send one request for each of `conversations` as one batch; its id. `most` is what they
        can cost together in US dollars, for the line that is told: the caller has checked its
        ceiling. A failure raises ProviderError; when the batch may exist all the same,
        `open` still has it."""
        if not conversations:
            raise ValueError("a batch without calls")
        if self.open is not None:
            raise RuntimeError(f"{self.path}: a batch is still to be collected")
        calls_path(self.directory, label)  # raises for a label that names no file
        provider = self._provider(settings)
        calls = {
            request_digest(asdict(settings), system, messages, schema): messages
            for messages in conversations
        }
        if len(calls) != len(conversations):
            raise ValueError("a batch cannot hold the same request twice")
        params = call_params(settings, schema)
        requests = [BatchRequest(id, system, messages, params) for id, messages in calls.items()]
        self.directory.mkdir(parents=True, exist_ok=True)
        batch = OpenBatch(
            time=_now().isoformat(timespec="seconds"),
            label=label,
            role=role,
            settings=asdict(settings),
            system=save_prompt(self.directory, system),
            calls=calls,
        )
        self._write_open(batch)
        try:
            batch_id = provider.submit_batch(requests)
        except ProviderError as error:
            if _surely_not_created(error):
                self.path.unlink()
            raise
        self._write_open(replace(batch, batch=batch_id))
        self.tell(
            f"batch {batch_id} sent: {len(calls)} calls, at most ${most:.4f}. If this command is "
            "stopped, the next run collects it"
        )
        return batch_id

    def collect(self) -> Collected | None:
        """Wait until the open batch has ended, and log its replies. None when there is none, or
        when its submission turns out never to have arrived. A ProviderError leaves it open, and
        so do results that are not one for each call, a ValueError: those that are go to the call
        log first."""
        batch = self.open
        if batch is None:
            return None
        settings = RoleSettings(**batch.settings)
        provider = self._provider(settings)
        if batch.batch is None:
            batch = replace(batch, batch=self._find(provider, batch))
            if batch.batch is None:
                self.tell(f"the batch of {batch.time} never arrived: nothing was paid for it")
                self.path.unlink()
                return None
            self._write_open(batch)
        if self._wait_for_end(provider, batch.batch).results_gone:
            self._close(batch.batch, "its results were gone")
            raise BatchResultsGone(
                f"batch {batch.batch} of {batch.time} ({len(batch.calls)} calls) was paid for, and "
                "its results can no longer be read (they are kept for 29 days). The next run "
                "asks, and pays for, these calls again"
            )
        results = self._patiently(provider, lambda: provider.batch_results(batch.batch))
        times = Counter(request for request, _ in results)
        matching = {
            request: result
            for request, result in results
            if request in batch.calls and times[request] == 1
        }
        collected = self._log(batch, settings, matching)
        if wrong := _mismatches(batch, times):
            raise ValueError(
                f"the results of batch {batch.batch} are not one for each of its calls: {wrong}. "
                f"The {len(matching)} that match are kept; {len(collected.costs)} replies are in "
                f"the call log. To go on without the others, delete {self.path}: the calls "
                "without a logged reply are then asked, and paid for, again"
            )
        self._close(
            batch.batch,
            f"collected: {len(collected.costs)} replies, {len(collected.failures)} without",
        )
        return collected

    def _log(
        self, batch: OpenBatch, settings: RoleSettings, results: dict[str, Completion | str]
    ) -> Collected:
        """Add the replies to the call log."""
        path = calls_path(self.directory, batch.label)
        path.parent.mkdir(parents=True, exist_ok=True)
        # by a process that was stopped before it closed the batch
        logged = {r["request"] for r in read_jsonl(path) if r["request_id"] == batch.batch}
        started = datetime.fromisoformat(batch.time)
        latency_ms = (_now() - started).total_seconds() * 1000  # until collected, not until made
        collected = Collected(batch.batch)
        for request, result in results.items():
            if isinstance(result, str):
                collected.failures[request] = result
                continue
            cost = reply_cost(result, settings.provider, settings.model)
            collected.costs[request] = cost
            if request not in logged:
                record = call_record(
                    result,
                    cost,
                    label=batch.label,
                    role=batch.role,
                    settings=batch.settings,
                    system=batch.system,
                    messages=batch.calls[request],
                    has_schema=True,
                    request=request,
                    started=started,
                    latency_ms=latency_ms,
                )
                append_jsonl(path, record)
        return collected

    def _close(self, batch_id: str, how: str) -> None:
        line = {"time": _now().isoformat(timespec="seconds"), "batch": batch_id, "ended": how}
        append_jsonl(self.directory / BATCHES_FILE, line)
        self.path.unlink()

    def _find(self, provider: BatchProvider, batch: OpenBatch) -> str | None:
        """The id of the batch whose submission got no answer; None when it never arrived."""
        sent = datetime.fromisoformat(batch.time)
        self.tell(f"looking for the batch of {batch.time}: the answer to its submission was lost")
        # an earlier batch may have had the same calls (a second ask)
        other = {line["batch"] for line in read_jsonl(self.directory / BATCHES_FILE)}
        first_look = monotonic()
        while True:
            settled = monotonic() - first_look >= SETTLED.total_seconds()
            for state in self._patiently(
                provider, lambda: provider.batches_since(sent - LOOK_BACK)
            ):
                if state.size != len(batch.calls) or state.id in other:
                    continue
                if self._wait_for_end(provider, state.id).results_gone:
                    return state.id  # it cannot be compared: taken for the one that was paid
                results = self._patiently(provider, lambda id=state.id: provider.batch_results(id))
                # one common request is enough: its id is a digest of all that was asked
                if any(request in batch.calls for request, _ in results):
                    self.tell(f"found: batch {state.id}")
                    return state.id
                other.add(state.id)
            if settled:
                return None
            provider.sleep(BATCH_POLL_SECONDS)

    def _wait_for_end(self, provider: BatchProvider, batch_id: str) -> BatchState:
        looks = 0
        while True:
            state = self._patiently(provider, lambda: provider.batch_state(batch_id))
            if looks % LOOKS_PER_LINE == 0 or state.ended:
                counts = ", ".join(f"{count} {name}" for name, count in state.counts.items())
                minutes = (_now() - state.created).total_seconds() / 60
                self.tell(f"batch {batch_id}, {minutes:.0f} minutes after it was made: {counts}")
            if state.ended:
                return state
            looks += 1
            provider.sleep(BATCH_POLL_SECONDS)

    def _patiently[Answer](self, provider: BatchProvider, ask: Callable[[], Answer]) -> Answer:
        """`ask()`, a question about batches, which costs nothing: asked again while the network
        or the provider is down."""
        failures = 0
        while True:
            try:
                return ask()
            except ProviderError as error:
                failures += 1
                if error.kind == PERMANENT or failures == FAILED_LOOKS:
                    raise
                if failures == 1:
                    self.tell(f"no answer about the batch ({error}); asking again")
                provider.sleep(BATCH_POLL_SECONDS)


def _mismatches(batch: OpenBatch, times: Counter[str]) -> str:
    """Which results of a batch are not one for each of its calls, by request; empty when all
    are. `times`: how many results each request has."""
    kinds = {
        "no result for": [request for request in batch.calls if not times[request]],
        "more than one for": [request for request, count in times.items() if count > 1],
        "not a call of it": [request for request in times if request not in batch.calls],
    }
    return "; ".join(f"{kind} {', '.join(found)}" for kind, found in kinds.items() if found)


def _surely_not_created(error: ProviderError) -> bool:
    """Whether a failed submission made no batch: it never reached the provider, or was refused.
    A server error (5xx) can come after the batch was made."""
    if error.status is not None:
        return error.status < 500
    return error.kind != POSSIBLY_PAID
