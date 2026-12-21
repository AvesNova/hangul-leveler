"""Calling the model: prices, the cost ceiling and the retry rules (docs/glossary.md 3.1).

Network, rate-limit and server errors are retried after 2, 4 ... 64 seconds. When every host
still refuses with 429, the call also waits 30, 60, 120 and 240 seconds before it fails. A
request the API refuses (bad key, unknown model) is not retried.

Inside `waiting_out_outages()` (a writer with no time limit: `leveler rewrite next`) every
retryable error, a 429 too, is instead retried on `providers.OUTAGE_WAITS`: 2, 4 ... 256
seconds, then every 5 minutes, for 6 hours in all, and each wait of a minute or more is
reported on stderr. An internet cut or a server outage then delays the work instead of ending
it.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock

from leveler.rewrite.providers import OUTAGE_WAITS, Completion, Provider, ProviderError

NETWORK_RETRY_DELAYS = (2.0, 4.0, 8.0, 16.0, 32.0, 64.0)  # seconds
RATE_LIMIT_WAITS = (30.0, 60.0, 120.0, 240.0)  # seconds, after the network retries
RATE_LIMITED = 429
CUT_OFF_REASONS = ("length", "max_tokens")
REPORTED_WAIT_SECONDS = 60.0  # a wait at least this long is reported on stderr

# Process-wide, like `roles.calling_in_batches`: `rewrite next` runs its steps as sub-commands
# in one process and in worker threads, and all of them make their calls through this module.
_waiting_out_outages = False


@contextmanager
def waiting_out_outages() -> Iterator[None]:
    """Calls made inside the block wait out a long network or server outage (see above)."""
    global _waiting_out_outages
    previous, _waiting_out_outages = _waiting_out_outages, True
    try:
        yield
    finally:
        _waiting_out_outages = previous


@dataclass(frozen=True)
class Prices:
    """US dollars per million tokens, for calls whose provider reports no billed cost.
    Output includes reasoning tokens (they are billed as output)."""

    input_per_million: float = 0.0
    output_per_million: float = 0.0

    def cost(self, input_tokens: float, output_tokens: float) -> float:
        return (
            input_tokens * self.input_per_million + output_tokens * self.output_per_million
        ) / 1_000_000


class CostCeilingReached(RuntimeError):
    """The next call could pass `max_cost`."""


@dataclass
class Budget:
    """Spending so far against a hard ceiling (None: no ceiling). A call is not made when the
    most expensive call so far could pass the ceiling."""

    max_cost: float | None = None
    spent: float = 0.0
    largest_call: float = 0.0
    _lock: Lock = field(default_factory=Lock, repr=False)  # passes run in several threads

    def check(self) -> None:
        with self._lock:
            if self.max_cost is not None and self.spent + self.largest_call > self.max_cost:
                raise CostCeilingReached(
                    f"spent ${self.spent:.4f}; the next call (up to ${self.largest_call:.4f}) "
                    f"could pass the ceiling of ${self.max_cost:.4f}"
                )

    def charge(self, cost: float) -> None:
        with self._lock:
            self.spent += cost
            self.largest_call = max(self.largest_call, cost)


@dataclass
class CallResult:
    completion: Completion
    network_errors: list[str]  # survived
    rate_limit_waits: list[float]  # seconds slept after a 429
    latency_ms: float  # of the successful call


def _with_network_retries(
    provider: Provider,
    system: str,
    messages: list[dict],
    params: dict,
    sleep: Callable[[float], None],
    errors: list[str],
    delays: tuple[float, ...],
) -> tuple[Completion, float]:
    for delay in (*delays, None):
        started = time.monotonic()
        try:
            completion = provider.complete(system, messages, **params)
        except ProviderError as error:
            errors.append(str(error))
            if not error.retryable or delay is None:
                raise
            if delay >= REPORTED_WAIT_SECONDS:
                print(
                    f"model call failed ({error}); trying again in {delay:.0f} s", file=sys.stderr
                )
            sleep(delay)
            continue
        return completion, (time.monotonic() - started) * 1000
    raise AssertionError("unreachable")


class CallFailed(ProviderError):
    """A call that failed for good, with the rate-limit waits it had already sat out."""

    def __init__(self, message: str, retryable: bool, status: int | None, waits: list[float]):
        super().__init__(message, retryable, status)
        self.rate_limit_waits = waits


def call_with_retries(
    provider: Provider,
    system: str,
    messages: list[dict],
    params: dict,
    sleep: Callable[[float], None] = time.sleep,
) -> CallResult:
    """One completion, with the retry rules above. Raises CallFailed (its message lists every
    error seen) when the call fails for good; `retryable` is as the last error had it."""
    errors: list[str] = []
    waits: list[float] = []
    # waiting out outages: one long schedule for every retryable error, a 429 among them
    delays, rate_limit_waits = (
        (OUTAGE_WAITS, ()) if _waiting_out_outages else (NETWORK_RETRY_DELAYS, RATE_LIMIT_WAITS)
    )
    for wait in (*rate_limit_waits, None):
        try:
            completion, latency = _with_network_retries(
                provider, system, messages, params, sleep, errors, delays
            )
        except ProviderError as error:
            if error.status != RATE_LIMITED or wait is None:
                raise CallFailed("; ".join(errors), error.retryable, error.status, waits) from None
            waits.append(wait)
            sleep(wait)
            continue
        return CallResult(completion, errors, waits, latency)
    raise AssertionError("unreachable")
