"""Calling the model: prices, the cost ceiling, and one timed call (docs/glossary.md 3.1).

A call is made once: a failure raises the provider's `ProviderError`, whose kind says whether it
may be tried again and whether it may have been paid for (rewrite/providers.py). When to try
again is the preparation's decision (preparation/retry.py), so nothing is retried twice over.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from threading import Lock

from leveler.errors import Refusal
from leveler.rewrite.providers import Completion, Provider

CUT_OFF_REASONS = ("length", "max_tokens")


@dataclass(frozen=True)
class Prices:
    """US dollars per million tokens, for calls whose provider reports no billed cost.
    Output includes reasoning tokens (they are billed as output)."""

    input_per_million: float
    output_per_million: float

    def cost(self, input_tokens: float, output_tokens: float) -> float:
        return (
            input_tokens * self.input_per_million + output_tokens * self.output_per_million
        ) / 1_000_000


def stored_prices(prices: Prices | None) -> list[float]:
    """How a run.json names a pass's own prices; zeros when it was given none."""
    return [0.0, 0.0] if prices is None else [prices.input_per_million, prices.output_per_million]


class CostCeilingReached(RuntimeError):
    """The next call could pass `max_cost`."""


class SpendingStopped(Refusal):
    """A command ended by its spending ceiling (`--max-cost`): the command line's exit is raised
    from it, so that the work that ran it knows the stop for a ceiling and not a fault
    (preparation/retry.py)."""

    def __init__(self, reason: str):
        super().__init__(f"stopped: {reason}")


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
                raise self._reached()

    def _reached(self) -> CostCeilingReached:
        return CostCeilingReached(
            f"spent ${self.spent:.4f}; the next call (up to ${self.largest_call:.4f}) "
            f"could pass the ceiling of ${self.max_cost:.4f}"
        )

    def calls_that_fit(self, wanted: int) -> int:
        """How many of `wanted` calls may be sent together, at least one: with every one of them as
        dear as the most expensive call so far, the ceiling holds. Raises CostCeilingReached when
        not even one may."""
        with self._lock:
            if self.max_cost is None or self.spent + wanted * self.largest_call <= self.max_cost:
                return wanted
            fit = max(0, int((self.max_cost - self.spent) / self.largest_call))
            while fit and self.spent + fit * self.largest_call > self.max_cost:  # rounding
                fit -= 1
            if not fit:
                raise self._reached()
            return fit

    def charge(self, cost: float) -> None:
        with self._lock:
            self.spent += cost
            self.largest_call = max(self.largest_call, cost)


@dataclass
class CallResult:
    completion: Completion
    latency_ms: float


def timed_call(provider: Provider, system: str, messages: list[dict], params: dict) -> CallResult:
    """One completion and how long it took; a failure raises `ProviderError`."""
    started = time.monotonic()
    completion = provider.complete(system, messages, **params)
    return CallResult(completion, (time.monotonic() - started) * 1000)
