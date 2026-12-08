"""The run loop shared by annotation tasks (docs/glossary.md sections 6.6, 8, 10 and 12).

For each step in reading order: the task prepares the user message and the items it sends from
the records before the step; the model is called; the reply is checked. A reply that does not
parse or was cut off (finish reason `length`) gets one full retry; a reply with invalid or missing
items gets one targeted repair in the same conversation. Network and rate-limit failures are
retried with backoff, separately. Every attempt is saved whole in the step record.

A run resumes at the first step without a record. `--from-step K --base RUN` copies the base
run's records before K while their input hashes still match. A step with no valid item is
`failed`; the run goes on. `max_cost` is a hard stop before the call that would pass it; a
request the API refuses (bad key, unknown model) stops the run too.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from leveler.books.annotation.reply import (
    AddedCheck,
    ItemCheck,
    ReplyCheck,
    SentItem,
    check_reply,
    merge_repair,
    repair_message,
)
from leveler.books.annotation.steps import Step
from leveler.books.annotation.store import RunStore, now, sha256_json
from leveler.rewrite.providers import Completion, Provider, ProviderError

NETWORK_RETRY_DELAYS = (2.0, 4.0, 8.0, 16.0, 32.0, 64.0)  # seconds between tries
CUT_OFF_REASONS = ("length", "max_tokens")
DEFAULT_OUTPUT_TOKENS_GUESS = 1500  # for the cost-ceiling check before the first call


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


@dataclass
class PreparedStep:
    """A task's request for one step and the checks of its reply."""

    step: Step
    user_message: str
    sent: list[SentItem]
    record: dict  # task fields stored in the step record (candidates, known terms, term set)
    state_hash: str  # the annotation state as of the previous step
    check_item: Callable[[SentItem, dict], ItemCheck]
    check_added: Callable[[dict], AddedCheck]
    estimated_input_tokens: float = 0.0


class Task(Protocol):
    name: str
    prompt_version: str
    system_prompt: str

    def prepare(self, step: Step, records: list[dict]) -> PreparedStep: ...

    def accept(self, prepared: PreparedStep, check: ReplyCheck, records: list[dict]) -> dict: ...


class CostCeilingReached(RuntimeError):
    """The next call could pass `max_cost`."""


@dataclass
class Budget:
    """Spending so far against the hard ceiling (None: no ceiling)."""

    max_cost: float | None
    prices: Prices
    spent: float = 0.0
    output_tokens_seen: list[float] = field(default_factory=list)
    stopped: str | None = None  # set when a step was cut short by the ceiling

    def check(self, input_tokens: float) -> None:
        if self.max_cost is None:
            return
        seen = self.output_tokens_seen
        output_tokens = max(seen) if seen else DEFAULT_OUTPUT_TOKENS_GUESS
        expected = self.prices.cost(input_tokens, output_tokens)
        if self.spent + expected > self.max_cost:
            raise CostCeilingReached(
                f"spent ${self.spent:.4f}; the next call (about ${expected:.4f}) could pass "
                f"the ceiling of ${self.max_cost:.4f}"
            )


@dataclass
class RunOutcome:
    run_id: str
    steps_done: int = 0
    failed_steps: list[int] = field(default_factory=list)
    copied_steps: list[int] = field(default_factory=list)
    stopped: str | None = None  # why the run stopped early (cost ceiling)


def input_hash(prepared: PreparedStep, task: Task, settings: dict) -> str:
    """Hash of everything a step's answer depends on: the state as of the previous step, the
    term set and items sent (both in the user message), the step text, the prompts, the model,
    the provider and the settings."""
    return sha256_json(
        {
            "state": prepared.state_hash,
            "term_set": prepared.record.get("term_set"),
            "step_text": prepared.step.text,
            "prompt_version": task.prompt_version,
            "system_prompt": task.system_prompt,
            "user_message": prepared.user_message,
            "settings": settings,
        }
    )


def call_with_retries(
    provider: Provider,
    system: str,
    messages: list[dict],
    params: dict,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[Completion, list[str], float]:
    """(completion, network errors survived, latency in ms of the successful call)."""
    errors: list[str] = []
    for delay in (*NETWORK_RETRY_DELAYS, None):
        started = time.monotonic()
        try:
            completion = provider.complete(system, messages, **params)
        except ProviderError as error:
            if not error.retryable or delay is None:
                errors.append(str(error))
                # retryable stays as it was: a request that kept failing for network reasons
                # fails its step; one the API refuses (key, model id) stops the run
                raise ProviderError("; ".join(errors), error.retryable, error.status) from None
            errors.append(str(error))
            sleep(delay)
            continue
        return completion, errors, (time.monotonic() - started) * 1000
    raise AssertionError("unreachable")


def _attempt(
    kind: str,
    request: str,
    completion: Completion,
    errors: list[str],
    latency_ms: float,
    prices: Prices,
) -> dict:
    usage = completion.usage
    input_tokens = usage.get("input_tokens", 0)
    output_tokens = usage.get("output_tokens", 0)
    billed = usage.get("cost_usd")
    cost = billed if billed is not None else prices.cost(input_tokens, output_tokens)
    return {
        "kind": kind,
        "request": request,
        "reply": completion.text,
        "reasoning": completion.reasoning,
        "finish_reason": completion.stop_reason,
        "cut_off": completion.stop_reason in CUT_OFF_REASONS,
        "model": completion.model,
        "provider": completion.provider,
        "request_id": completion.request_id,
        "input_tokens": input_tokens,
        "cached_input_tokens": usage.get(
            "cached_input_tokens", usage.get("cache_read_input_tokens", 0)
        ),
        "output_tokens": output_tokens,
        "reasoning_tokens": usage.get("reasoning_tokens", 0),
        "cost_usd": cost,
        "cost_source": "billed" if billed is not None else "price table",
        "latency_ms": round(latency_ms),
        "network_errors": errors,
        "problems": [],
    }


def annotate_step(
    prepared: PreparedStep,
    task: Task,
    provider: Provider,
    params: dict,
    budget: Budget,
    records: list[dict],
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """Ask, check, retry or repair once, and build the step's record."""
    system = task.system_prompt
    messages = [{"role": "user", "content": prepared.user_message}]
    attempts: list[dict] = []
    terms = {item.key: item.term for item in prepared.sent}
    error = None

    def ask(kind: str, conversation: list[dict]) -> Completion | None:
        nonlocal error
        estimate = sum(len(m["content"]) for m in conversation) * 0.7 + len(system) * 0.25
        try:
            budget.check(max(estimate, prepared.estimated_input_tokens))
        except CostCeilingReached as stop:
            if not attempts:
                raise  # nothing spent on this step yet: stop before it
            budget.stopped = str(stop)  # keep what this step already paid for
            return None
        try:
            completion, errors, latency = call_with_retries(
                provider, system, conversation, params, sleep
            )
        except ProviderError as failure:
            if not failure.retryable:
                raise
            error = str(failure)
            attempts.append(
                {
                    "kind": kind,
                    "request": conversation[-1]["content"],
                    "error": error,
                    "time": now(),
                }
            )
            return None
        attempt = _attempt(
            kind, conversation[-1]["content"], completion, errors, latency, budget.prices
        )
        budget.spent += attempt["cost_usd"]
        budget.output_tokens_seen.append(attempt["output_tokens"])
        attempts.append(attempt)
        return completion

    def checked(completion: Completion | None) -> ReplyCheck | None:
        if completion is None or completion.stop_reason in CUT_OFF_REASONS:
            if completion is not None:
                attempts[-1]["problems"].append("cut off: the step may be too large")
            return None
        result = check_reply(
            completion.text, prepared.sent, prepared.check_item, prepared.check_added
        )
        attempts[-1]["problems"] += result.problems if result else ["reply does not parse"]
        return result

    first = ask("first", messages)
    result = checked(first)
    last = first
    if result is None and error is None:
        last = ask("full_retry", messages)
        result = checked(last)
    if result is not None and result.needs_repair and last is not None:
        conversation = [
            *messages,
            {"role": "assistant", "content": last.text},
            {"role": "user", "content": repair_message(result, terms)},
        ]
        repaired = ask("repair", conversation)
        result = merge_repair(result, checked(repaired))
    record = {
        "step": prepared.step.number,
        "chapter": prepared.step.chapter,
        "blocks": prepared.step.blocks,
        "characters": prepared.step.characters,
        "time": now(),
        "task": task.name,
        "prompt_version": task.prompt_version,
        **prepared.record,
        "system_prompt": system,
        "user_message": prepared.user_message,
        "attempts": attempts,
    }
    if result is None:
        record |= {
            "accepted": {},
            "unanswered": [i.key for i in prepared.sent],
            "misaligned": [],
            "dropped": [],
            "status": "failed",
        }
        if error:
            record["error"] = error
        return record
    accepted = task.accept(prepared, result, records)
    any_valid = bool(result.accepted or result.added)
    record |= {
        **accepted,
        "unanswered": list(result.retry_keys),
        "unanswered_added": list(result.retry_added),
        "misaligned": result.misaligned,
        "whitespace_echoes": result.whitespace_echoes,
        "dropped": result.dropped,
        "status": "ok" if any_valid or not prepared.sent else "failed",
    }
    return record


def run_steps(
    store: RunStore,
    steps: list[Step],
    task: Task,
    provider: Provider,
    settings: dict,
    params: dict,
    budget: Budget,
    *,
    from_step: int | None = None,
    base: RunStore | None = None,
    sleep: Callable[[float], None] = time.sleep,
    on_step: Callable[[dict], None] | None = None,
) -> RunOutcome:
    """Process every step without a record, in order (resume), appending each record."""
    records = store.records()
    outcome = RunOutcome(store.run_id)
    budget.spent += sum(
        attempt.get("cost_usd", 0)
        for record in records
        for attempt in record["attempts"]
        if not record.get("copied_from")
    )
    done = {record["step"] for record in records}
    base_records = {r["step"]: r for r in base.records()} if base is not None else {}
    copying = base is not None and from_step is not None
    for step in steps:
        if step.number in done:
            continue
        prepared = task.prepare(step, records)
        hash_value = input_hash(prepared, task, settings)
        base_record = base_records.get(step.number)
        if copying and step.number < from_step:
            if base_record is not None and base_record.get("input_hash") == hash_value:
                record = {**base_record, "copied_from": base.run_id}
                store.append(record)
                records.append(record)
                outcome.copied_steps.append(step.number)
                continue
            copying = False  # inputs changed: everything from here is re-run
        try:
            record = annotate_step(prepared, task, provider, params, budget, records, sleep)
        except CostCeilingReached as stop:
            outcome.stopped = f"cost ceiling before step {step.number}: {stop}"
            break
        except ProviderError as refused:
            outcome.stopped = f"request refused at step {step.number}: {refused}"
            break
        record = {**record, "input_hash": hash_value}
        store.append(record)
        records.append(record)
        outcome.steps_done += 1
        if on_step is not None:
            on_step(record)
        if budget.stopped:
            outcome.stopped = f"cost ceiling during step {step.number}: {budget.stopped}"
            break
    outcome.failed_steps = [r["step"] for r in records if r["status"] == "failed"]
    return outcome
