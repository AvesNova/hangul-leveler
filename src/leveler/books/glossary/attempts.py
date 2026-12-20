"""One model call of a glossary pass, recorded whole (shared by the terms and words passes).

An attempt record holds the request, the reply, the reasoning, usage, cost, host and finish
reason; `status` is ok, error, cut_off or parse_error. The caller decides whether to try again.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from leveler.books.glossary.calls import (
    CUT_OFF_REASONS,
    Budget,
    CallFailed,
    Prices,
    call_with_retries,
)
from leveler.books.glossary.store import now
from leveler.rewrite.providers import Completion, Provider, cost_usd


def attempt_record(
    kind: str,
    system: str,
    user: str,
    completion: Completion | None,
    extra: dict,
    prices: Prices,
) -> dict:
    """One call, whole: request, reply, reasoning, usage, cost, host, finish reason."""
    record = {"kind": kind, "time": now(), "system": system, "request": user, **extra}
    if completion is None:
        return record
    usage = completion.usage
    input_tokens, output_tokens = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
    billed = usage.get("cost_usd")
    # the provider's billed cost, else the Anthropic price table, else the pass's own prices
    computed = cost_usd(completion.model, usage, completion.batch)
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
        "reasoning_tokens": usage.get("reasoning_tokens", 0),
        "cost_usd": computed if computed is not None else prices.cost(input_tokens, output_tokens),
        "cost_source": "billed" if billed is not None else "price table",
    }


def ask(
    kind: str,
    system: str,
    user: str,
    provider: Provider,
    budget: Budget,
    prices: Prices,
    sleep: Callable[[float], None],
    parse: Callable[[str], Any],
    params: dict | None = None,
) -> dict:
    """One attempt: call the model and `parse` its reply (raising ValueError when it is not the
    answer). `params` are the per-call settings the provider takes (effort, thinking, schema,
    max_tokens). The record's `status` is ok (with the parsed answer under `parsed`), error, cut_off
    or parse_error. A request the API refuses is raised."""
    try:
        result = call_with_retries(
            provider, system, [{"role": "user", "content": user}], params or {}, sleep
        )
    except CallFailed as failure:
        if not failure.retryable:
            raise
        extra = {
            "status": "error",
            "error": str(failure),
            "rate_limit_waits": failure.rate_limit_waits,
        }
        return attempt_record(kind, system, user, None, extra, prices)
    extra = {
        "network_errors": result.network_errors,
        "rate_limit_waits": result.rate_limit_waits,
        "latency_ms": round(result.latency_ms),
    }
    attempt = attempt_record(kind, system, user, result.completion, extra, prices)
    budget.charge(attempt["cost_usd"])
    if attempt["cut_off"]:
        return {**attempt, "status": "cut_off", "problem": "cut off"}
    try:
        parsed = parse(result.completion.text)
    except ValueError as error:
        return {**attempt, "status": "parse_error", "problem": str(error)}
    return {**attempt, "status": "ok", "parsed": parsed}
