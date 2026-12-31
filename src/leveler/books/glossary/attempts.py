"""One model call of a glossary pass, recorded whole (shared by the passes).

An attempt record holds the request, the reply, the reasoning, usage, cost, host and finish
reason; `status` is ok, error, cut_off or parse_error. The caller decides whether to try again.

An attempt's call goes through `rewrite.paid.paid_call`: its reply is in the
log's `calls/` as soon as it is in hand (not only once the step or batch it belongs to is
recorded), it is booked in the book's ledger, a batch it submits is noted, and inside
`reusing_paid_work` a reply paid for by an earlier process is reused.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from leveler.books.glossary.calls import (
    CUT_OFF_REASONS,
    Budget,
    CallResult,
    Prices,
)
from leveler.books.glossary.store import now
from leveler.rewrite.paid import CallLog, paid_call
from leveler.rewrite.providers import (
    ANTHROPIC_PRICES,
    Completion,
    Provider,
    check_price,
    reply_cost,
)


def attempt_cost(completion: Completion, provider: Provider, prices: Prices | None) -> float:
    """US dollars of a reply: the provider's billed cost or the Anthropic price table, else the
    pass's own `prices`. Raises NoListedPrice when none of them says it."""
    usage = completion.usage
    if prices is None or "cost_usd" in usage or completion.model in ANTHROPIC_PRICES:
        return reply_cost(completion, provider.name, provider.model)
    return prices.cost(usage.get("input_tokens", 0), usage.get("output_tokens", 0))


def attempt_record(
    kind: str,
    system: str,
    user: str,
    completion: Completion | None,
    extra: dict,
    cost: float,
) -> dict:
    """One call, whole: request, reply, reasoning, usage, `cost`, host, finish reason."""
    record = {"kind": kind, "time": now(), "system": system, "request": user, **extra}
    if completion is None:
        return record
    usage = completion.usage
    input_tokens, output_tokens = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
    billed = usage.get("cost_usd")
    return {
        **record,
        "reply": completion.text,
        "reasoning": completion.reasoning,
        "finish_reason": completion.stop_reason,
        "cut_off": completion.stop_reason in CUT_OFF_REASONS,
        "model": completion.model,
        "provider": completion.provider,
        "request_id": completion.request_id,
        "batch": completion.batch,
        "input_tokens": input_tokens,
        "cached_input_tokens": usage.get("cached_input_tokens", 0),
        "output_tokens": output_tokens,
        "reasoning_tokens": usage.get("reasoning_tokens"),  # None: the reply did not report it
        "cost_usd": cost,
        "cost_source": "billed" if billed is not None else "price table",
    }


def ask(
    kind: str,
    system: str,
    user: str,
    provider: Provider,
    budget: Budget,
    prices: Prices | None,
    parse: Callable[[str], Any],
    params: dict | None,
    *,
    log: CallLog,
    label: str,
    role: str,
) -> dict:
    """One attempt: call the model and `parse` its reply (raising ValueError when it is not the
    answer). `params` are the per-call settings the provider takes (effort, thinking, schema,
    max_tokens). The record's `status` is ok (with the parsed answer under `parsed`), cut_off or
    parse_error. A failed request raises its `ProviderError`, a model whose cost would not be
    known `NoListedPrice`, before the call. The call is logged to `log` under
    `label` and booked as the pass `role` (see the module docstring)."""
    if prices is None:
        check_price(provider.name, provider.model)
    messages = [{"role": "user", "content": user}]
    reply = paid_call(
        log,
        label,
        role,
        {"provider": provider.name, "model": provider.model},
        provider,
        system,
        messages,
        params or {},
        lambda completion: attempt_cost(completion, provider, prices),
    )
    result = CallResult(reply.completion, reply.latency_ms)
    extra = {"latency_ms": round(result.latency_ms)}
    attempt = attempt_record(kind, system, user, result.completion, extra, reply.cost_usd)
    budget.charge(attempt["cost_usd"])  # a reused reply too: the run goes on as it would have
    if attempt["cut_off"]:
        return {**attempt, "status": "cut_off", "problem": "cut off"}
    try:
        parsed = parse(result.completion.text)
    except ValueError as error:
        return {**attempt, "status": "parse_error", "problem": str(error)}
    return {**attempt, "status": "ok", "parsed": parsed}
