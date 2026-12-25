"""When failed work is tried again (docs/preparation.md): by the kind of its failure.

    free           nothing was paid (no connection, 429, 5xx, 529, a failed batch poll): tried
                   again without end at a slowing pace. One probe per provider, shared by all
                   the work that waits for it: the provider is asked a free question
                   (`probe`) after `free_retry_seconds` (1 s, 5 s ... then hourly), each spread
                   at random so that many waiting books do not ask together, and never sooner
                   than a retry-after the server asked for. A page view of a waiting book probes
                   at once (at most every `page_view_probe_seconds`; a failed one leaves the
                   schedule as it was), and after the computer slept the schedule starts again
                   from its fast end. When a probe is answered the waiting work starts again. A
                   probe that fails other than as a request (a missing key, a reply the SDK
                   cannot read) stops the waiting for that provider with its reason, until the
                   owner asks (`leveler prepare retry`).
    possibly_paid  the request was sent and its answer lost (or the process was gone during a
                   direct call, `ledger.DirectCallNote`): counted against the piece's
                   ceiling at the direct price of the part, and tried again on a page view of
                   the book while the ceiling allows.
    permanent      the request is refused (400, 401, 403, 404, 413, billing), the reply could
                   not be used, or the code failed: never tried again by itself. The piece
                   stops with its reason until the code changes or the owner asks
                   (`leveler prepare retry`).
    ceiling        the piece has spent what it may: stopped with the reason until its ceiling
                   is raised (the reader's and the book's ceilings make work wait instead,
                   states.py).

The waiting for a provider is kept in the temporary directory, per private repository
(`network_state`): it ends with a reboot, when the next probe is due at once. Every change of it
holds the file's lock, as the server and the work processes change it.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import random
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from leveler.books.glossary.calls import CostCeilingReached, SpendingStopped
from leveler.preparation.outcomes import NETWORK_BACK, NETWORK_DOWN, note_book
from leveler.preparation.settings import PreparationSettings
from leveler.rewrite.providers import FREE, PERMANENT, POSSIBLY_PAID, ProviderError

CEILING = "ceiling"
PROBE_TIMEOUT_SECONDS = 10.0  # a probe is one small question: a server stop waits for it
KINDS = (FREE, POSSIBLY_PAID, PERMANENT, CEILING)


def causes(error: BaseException | None):
    """`error` and the errors it was raised from or while handling, in that order."""
    while error is not None:
        yield error
        error = error.__cause__ or error.__context__


def failure_kind(error: BaseException) -> str:
    """The kind of a failed piece of work's error: that of the first provider error or ceiling
    in its chain, else permanent."""
    for cause in causes(error):
        if isinstance(cause, ProviderError):
            return cause.kind
        if isinstance(cause, CostCeilingReached | SpendingStopped):
            return CEILING
    return PERMANENT  # a cut-off reply, a reply the step cannot use, a fault of the code


def free_retry_seconds(
    tries: int, retry_after: float | None, settings: PreparationSettings, spread=random.random
) -> float:
    """Seconds until the probe after `tries` failed ones."""
    schedule = settings.free_retry_seconds
    base = schedule[min(tries, len(schedule) - 1)]
    seconds = base * (1 + settings.free_retry_spread * (2 * spread() - 1))
    return max(seconds, retry_after or 0.0)


@dataclass
class NetworkState:
    """A provider whose requests fail: since when, the probes tried, when the next is due, and
    the books whose work waits."""

    provider: str
    since: str
    tries: int = 0
    next_try: str = ""
    books: list[str] = field(default_factory=list)
    fault: str | None = None  # a probe failed other than as a request: no probe until retried

    def due(self, moment: datetime) -> bool:
        return self.fault is None and datetime.fromisoformat(self.next_try) <= moment


def _prefix(private_repo: Path) -> str:
    """The state files of the work on `private_repo` (a copy has states of its own)."""
    digest = hashlib.sha256(str(private_repo.resolve()).encode()).hexdigest()[:16]
    return f"leveler-network-{digest}-"


def _state_path(private_repo: Path, provider: str) -> Path:
    return Path(tempfile.gettempdir()) / f"{_prefix(private_repo)}{provider}.json"


def network_state(private_repo: Path, provider: str) -> NetworkState | None:
    path = _state_path(private_repo, provider)
    if not path.is_file():
        return None
    return NetworkState(**json.loads(path.read_text("utf-8")))


def waiting_providers(private_repo: Path) -> list[NetworkState]:
    """Every provider waited for by the work on `private_repo`."""
    pattern = f"{_prefix(private_repo)}*.json"
    return [
        NetworkState(**json.loads(path.read_text("utf-8")))
        for path in sorted(Path(tempfile.gettempdir()).glob(pattern))
    ]


@contextmanager
def _changing(private_repo: Path, provider: str) -> Iterator[None]:
    """Hold the lock of `provider`'s state file while it is read and written."""
    lock = Path(tempfile.gettempdir()) / f"{_prefix(private_repo)}{provider}.lock"
    with lock.open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(file, fcntl.LOCK_UN)


def _write(private_repo: Path, state: NetworkState) -> None:
    path = _state_path(private_repo, state.provider)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(asdict(state)), "utf-8")
    temporary.replace(path)


def _at(moment: datetime, seconds: float) -> str:
    """`seconds` after `moment`, to the whole second after (never sooner than asked)."""
    return (moment + timedelta(seconds=math.ceil(seconds))).isoformat(timespec="seconds")


def network_failed(
    private_repo: Path,
    book: str,
    provider: str,
    retry_after: float | None,
    settings: PreparationSettings,
    moment: datetime | None = None,
) -> NetworkState:
    """Work of `book` met a free failure of `provider`: the waiting begins (a line in the book's
    outcomes), or the book joins it."""
    moment = moment or datetime.now(UTC)
    with _changing(private_repo, provider):
        state = network_state(private_repo, provider)
        if state is None:
            tries = _recent_tries(private_repo, book, provider, moment, settings)
            state = NetworkState(provider, moment.isoformat(timespec="seconds"), tries)
            state.next_try = _at(moment, free_retry_seconds(tries, retry_after, settings))
        if book not in state.books:
            state.books.append(book)
            note_book(private_repo, book, NETWORK_DOWN, moment, provider=provider)
        _write(private_repo, state)
    return state


def _recent_tries(private_repo, book, provider, moment, settings) -> int:
    """The probes the last waiting for `provider` took, if it ended within
    `free_retry_memory_seconds` before `moment`; else 0."""
    from leveler.preparation.outcomes import read_outcomes

    backs = [
        line
        for line in read_outcomes(private_repo, book)
        if line["outcome"] == NETWORK_BACK and line["provider"] == provider
    ]
    if not backs:
        return 0
    ended = datetime.fromisoformat(backs[-1]["time"])
    recent = (moment - ended).total_seconds() < settings.free_retry_memory_seconds
    return backs[-1]["tries"] if recent else 0


def probed(
    private_repo: Path,
    provider: str,
    answered: bool,
    retry_after: float | None,
    settings: PreparationSettings,
    moment: datetime | None = None,
    page_view: bool = False,
) -> NetworkState | None:
    """A probe of `provider` was answered or not; the state after it (None: the waiting is
    over, and each waiting book has a line saying so). A failed probe of a page view is not
    counted and leaves the schedule as it was."""
    moment = moment or datetime.now(UTC)
    with _changing(private_repo, provider):
        state = network_state(private_repo, provider)
        if state is None:
            return None
        if not answered and page_view:
            return state
        state.tries += 1
        if answered:
            for book in state.books:
                note_book(
                    private_repo, book, NETWORK_BACK, moment, provider=provider, tries=state.tries
                )
            _state_path(private_repo, provider).unlink()
            return None
        state.next_try = _at(moment, free_retry_seconds(state.tries, retry_after, settings))
        _write(private_repo, state)
    return state


def probe_faulted(private_repo: Path, provider: str, reason: str) -> None:
    """A probe of `provider` failed other than as a request: the waiting stops with `reason`."""
    with _changing(private_repo, provider):
        state = network_state(private_repo, provider)
        if state is not None:
            state.fault = " ".join(reason.split())[:300]
            _write(private_repo, state)


def schedule_from_the_start(private_repo: Path, moment: datetime | None = None) -> None:
    """After the computer slept: every provider waited for is probed again at once, its schedule
    from its fast end (the probes before the sleep said nothing of the network now)."""
    moment = moment or datetime.now(UTC)
    for waiting in waiting_providers(private_repo):
        with _changing(private_repo, waiting.provider):
            state = network_state(private_repo, waiting.provider)
            if state is not None and state.fault is None:
                state.tries, state.next_try = 0, _at(moment, 0)
                _write(private_repo, state)


def stop_waiting(private_repo: Path, book: str) -> None:
    """The owner asks to try again (`leveler prepare retry`): the waiting for a provider whose
    probe faulted ends, so that the work waiting for it is tried at the next check."""
    for waiting in waiting_providers(private_repo):
        if waiting.fault is not None and book in waiting.books:
            with _changing(private_repo, waiting.provider):
                _state_path(private_repo, waiting.provider).unlink(missing_ok=True)


def probe(provider: str) -> tuple[bool, float | None]:
    """Ask `provider` a question that costs nothing; whether it was answered, and the
    retry-after it asked for. A refused question (a bad key) is an answer: the network is
    there, and the work's own call will stop for good with the reason."""
    try:
        if provider == "anthropic":
            import anthropic

            from leveler.rewrite.providers import sdk_failure

            try:
                client = anthropic.Anthropic(max_retries=0, timeout=PROBE_TIMEOUT_SECONDS)
                client.models.list(limit=1)
            except Exception as error:
                failure = sdk_failure(error, sent_is_paid=False)
                if failure is None:
                    raise
                raise failure from error
        else:
            from leveler.rewrite.providers import make_provider

            make_provider(provider, "").http("GET", "/models")
    except ProviderError as error:
        return error.kind == PERMANENT, error.retry_after
    return True, None
