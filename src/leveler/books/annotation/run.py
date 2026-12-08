"""The run loop shared by annotation tasks (docs/glossary.md sections 3, 6.6, 8, 10 and 12).

A run has one or more **passes**, each a task with its own provider, call parameters and
prices. For each step in reading order, every pass in turn: the task prepares the user message
and the items it sends from the records so far (earlier steps, and this step's earlier passes);
the model is called; the reply is checked. A reply that does not parse or was cut off (finish
reason `length`) gets one full retry; a reply with invalid or missing items gets one targeted
repair in the same conversation. Network and rate-limit failures are retried with backoff,
separately. One record per step holds every pass under `passes`, each with every attempt whole.

A run resumes at the first step without a record (a step is recorded once all its passes are
done). `--from-step K --base RUN` copies the base run's records before K while the input hashes
of all their passes still match. A pass with no valid item is `failed`, and so is its step; the
run goes on. `max_cost` is a hard stop before the call that would pass it; a request the API
refuses (bad key, unknown model) stops the run too.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Protocol

from leveler.books.annotation.reply import (
    KEYED_SECTIONS,
    AddedCheck,
    ItemCheck,
    ReplyCheck,
    SentItem,
    check_reply,
    merge_repair,
    repair_message,
)
from leveler.books.annotation.steps import Step
from leveler.books.annotation.store import RunStore, now, record_passes, sha256_json
from leveler.rewrite.providers import Completion, Provider, ProviderError

NETWORK_RETRY_DELAYS = (2.0, 4.0, 8.0, 16.0, 32.0, 64.0)  # seconds between tries
CUT_OFF_REASONS = ("length", "max_tokens")
DEFAULT_OUTPUT_TOKENS_GUESS = 1500  # for the cost-ceiling check before the first call
DEFAULT_PARALLEL = 8  # concurrent calls of an isolated run
BATCH_PRICE_FACTOR = 0.5  # batch calls without a billed cost: this share of the price table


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
    check_unkeyed: dict[str, Callable[[dict], AddedCheck]]  # unkeyed section -> its check
    estimated_input_tokens: float = 0.0
    keyed_sections: tuple[str, ...] = KEYED_SECTIONS


class Task(Protocol):
    name: str
    prompt_version: str
    system_prompt: str

    def prepare(self, step: Step, records: list[dict]) -> PreparedStep:
        """`records` are the earlier steps' records and, last, this step's record so far
        (its earlier passes)."""
        ...

    def accept(self, prepared: PreparedStep, check: ReplyCheck, records: list[dict]) -> dict: ...


@dataclass
class Pass:
    """One task of a run with what its calls are made with."""

    task: Task
    provider: Provider
    settings: dict  # covered by the input hash
    params: dict  # call parameters (max_tokens, temperature)
    prices: Prices = Prices()


class CostCeilingReached(RuntimeError):
    """The next call could pass `max_cost`."""


@dataclass
class Budget:
    """Spending so far against the hard ceiling (None: no ceiling)."""

    max_cost: float | None
    spent: float = 0.0
    output_tokens_seen: list[float] = field(default_factory=list)
    stopped: str | None = None  # set when a step was cut short by the ceiling
    # concurrent calls (isolated runs) charge and check under this lock
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def output_guess(self) -> float:
        seen = self.output_tokens_seen
        return max(seen) if seen else DEFAULT_OUTPUT_TOKENS_GUESS

    def check(self, input_tokens: float, prices: Prices) -> None:
        self.check_cost(prices.cost(input_tokens, self.output_guess()), "the next call")

    def check_cost(self, expected: float, what: str) -> None:
        """Raise when `expected` more dollars could pass the ceiling."""
        if self.max_cost is None:
            return
        with self.lock:
            if self.spent + expected > self.max_cost:
                raise CostCeilingReached(
                    f"spent ${self.spent:.4f}; {what} (about ${expected:.4f}) could pass "
                    f"the ceiling of ${self.max_cost:.4f}"
                )

    def charge(self, cost: float, output_tokens: float) -> None:
        with self.lock:
            self.spent += cost
            self.output_tokens_seen.append(output_tokens)


@dataclass(frozen=True)
class BatchAnswer:
    """A pass's first call for one step, answered by a batch job: the completion, or the
    error the batch gave for this request (the call is then made synchronously)."""

    batch_id: str
    custom_id: str
    completion: Completion | None = None
    error: str | None = None


@dataclass
class RunOutcome:
    run_id: str
    steps_done: int = 0
    failed_steps: list[int] = field(default_factory=list)
    copied_steps: list[int] = field(default_factory=list)
    stopped: str | None = None  # why the run stopped early (cost ceiling)


def input_hash(prepared: PreparedStep, task: Task, settings: dict) -> str:
    """Hash of everything a pass's answer depends on: the state as of the previous step (and
    this step's earlier passes), the term set and items sent (both in the user message), the
    step text, the prompts, the model, the provider and the settings."""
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
    batch: BatchAnswer | None = None,
) -> dict:
    usage = completion.usage
    input_tokens = usage.get("input_tokens", 0)
    output_tokens = usage.get("output_tokens", 0)
    billed = usage.get("cost_usd")
    if billed is not None:
        cost, source = billed, "billed"
    elif batch is not None:
        cost = prices.cost(input_tokens, output_tokens) * BATCH_PRICE_FACTOR
        source = f"price table x{BATCH_PRICE_FACTOR} (batch)"
    else:
        cost, source = prices.cost(input_tokens, output_tokens), "price table"
    marks = {"batch": {"id": batch.batch_id, "custom_id": batch.custom_id}} if batch else {}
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
        "cost_source": source,
        "latency_ms": round(latency_ms),
        "network_errors": errors,
        "problems": [],
        **marks,
    }


def annotate_step(
    prepared: PreparedStep,
    one_pass: Pass,
    budget: Budget,
    records: list[dict],
    sleep: Callable[[float], None] = time.sleep,
    first_answer: BatchAnswer | None = None,
) -> dict:
    """Ask, check, retry or repair once, and build the pass's part of the step record. With
    `first_answer` the first call was made by a batch job; a batch error for this request is
    kept and the first call is made synchronously."""
    task, provider, params = one_pass.task, one_pass.provider, one_pass.params
    system = task.system_prompt
    messages = [{"role": "user", "content": prepared.user_message}]
    attempts: list[dict] = []
    terms = {item.key: item.term for item in prepared.sent}
    error = None

    def ask(kind: str, conversation: list[dict]) -> Completion | None:
        nonlocal error
        batch = first_answer if kind == "first" else None
        if batch is not None and batch.completion is not None:
            attempt = _attempt(
                kind, conversation[-1]["content"], batch.completion, [], 0, one_pass.prices, batch
            )
            budget.charge(attempt["cost_usd"], attempt["output_tokens"])
            attempts.append(attempt)
            return batch.completion
        estimate = sum(len(m["content"]) for m in conversation) * 0.7 + len(system) * 0.25
        try:
            budget.check(max(estimate, prepared.estimated_input_tokens), one_pass.prices)
        except CostCeilingReached as stop:
            if not attempts:
                raise  # nothing spent on this step yet: stop before it
            budget.stopped = str(stop)  # keep what this step already paid for
            return None
        batch_errors = [f"batch {batch.batch_id}: {batch.error}"] if batch else []
        try:
            completion, errors, latency = call_with_retries(
                provider, system, conversation, params, sleep
            )
        except ProviderError as failure:
            if not failure.retryable:
                raise
            error = "; ".join([*batch_errors, str(failure)])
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
            kind,
            conversation[-1]["content"],
            completion,
            batch_errors + errors,
            latency,
            one_pass.prices,
        )
        budget.charge(attempt["cost_usd"], attempt["output_tokens"])
        attempts.append(attempt)
        return completion

    def checked(completion: Completion | None) -> ReplyCheck | None:
        if completion is None or completion.stop_reason in CUT_OFF_REASONS:
            if completion is not None:
                attempts[-1]["problems"].append("cut off: the step may be too large")
            return None
        result = check_reply(
            completion.text,
            prepared.sent,
            prepared.check_item,
            prepared.check_unkeyed,
            prepared.keyed_sections,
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
    any_valid = bool(result.accepted or any(result.added.values()))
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


def _step_record(step: Step, passes: dict[str, dict]) -> dict:
    return {
        "step": step.number,
        "chapter": step.chapter,
        "blocks": step.blocks,
        "characters": step.characters,
        "time": now(),
        "passes": passes,
        "status": "ok" if all(p["status"] == "ok" for p in passes.values()) else "failed",
        "input_hash": sha256_json({name: p["input_hash"] for name, p in passes.items()}),
    }


def _stopped_pass(task: Task, prepared: PreparedStep, reason: str) -> dict:
    """The part of a pass the cost ceiling kept from being called."""
    return {
        "task": task.name,
        "prompt_version": task.prompt_version,
        **prepared.record,
        "system_prompt": task.system_prompt,
        "user_message": prepared.user_message,
        "attempts": [],
        "accepted": {},
        "unanswered": [i.key for i in prepared.sent],
        "misaligned": [],
        "dropped": [],
        "status": "failed",
        "error": reason,
    }


def run_steps(
    store: RunStore,
    steps: list[Step],
    passes: list[Pass],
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
        if not record.get("copied_from")
        for part in record_passes(record).values()
        for attempt in part["attempts"]
    )
    done = {record["step"] for record in records}
    base_records = {r["step"]: r for r in base.records()} if base is not None else {}
    copying = base is not None and from_step is not None
    for step in steps:
        if step.number in done:
            continue
        base_record = base_records.get(step.number)
        if copying and step.number < from_step:
            if base_record is not None and _inputs_match(step, base_record, passes, records):
                record = {**base_record, "copied_from": base.run_id}
                store.append(record)
                records.append(record)
                outcome.copied_steps.append(step.number)
                continue
            copying = False  # inputs changed: everything from here is re-run
        parts: dict[str, dict] = {}
        try:
            for one_pass in passes:
                partial = {"step": step.number, "chapter": step.chapter, "passes": parts}
                prepared = one_pass.task.prepare(step, [*records, partial])
                hash_value = input_hash(prepared, one_pass.task, one_pass.settings)
                if budget.stopped:  # an earlier pass of this step reached the ceiling
                    part = _stopped_pass(one_pass.task, prepared, budget.stopped)
                else:
                    try:
                        part = annotate_step(prepared, one_pass, budget, records, sleep)
                    except CostCeilingReached as stop:
                        if not parts:
                            raise
                        budget.stopped = str(stop)  # keep the passes this step paid for
                        part = _stopped_pass(one_pass.task, prepared, str(stop))
                parts[one_pass.task.name] = {**part, "input_hash": hash_value}
        except CostCeilingReached as stop:
            outcome.stopped = f"cost ceiling before step {step.number}: {stop}"
            break
        except ProviderError as refused:
            outcome.stopped = f"request refused at step {step.number}: {refused}"
            break
        record = _step_record(step, parts)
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


def _inputs_match(step: Step, base_record: dict, passes: list[Pass], records: list[dict]) -> bool:
    """Every pass of the base record has the input hash this run would give it."""
    base_parts = record_passes(base_record)
    parts: dict[str, dict] = {}
    for one_pass in passes:
        name = one_pass.task.name
        if name not in base_parts:
            return False
        partial = {"step": step.number, "chapter": step.chapter, "passes": parts}
        prepared = one_pass.task.prepare(step, [*records, partial])
        if base_parts[name].get("input_hash") != input_hash(
            prepared, one_pass.task, one_pass.settings
        ):
            return False
        parts[name] = base_parts[name]
    return True


# --- isolated runs (docs/glossary.md section 13.4) ----------------------------------------


class BatchCalls(Protocol):
    def first_answers(
        self, one_pass: Pass, requests: dict[str, PreparedStep], budget: Budget
    ) -> dict[str, BatchAnswer]:
        """The first call of every request (by custom id), made as one batch job."""
        ...


def isolated_context(base_records: list[dict], step_number: int) -> list[dict]:
    """The records an isolated step is prepared from: the base run's records before it."""
    return [record for record in base_records if record["step"] < step_number]


def batch_custom_id(pass_name: str, step_number: int) -> str:
    return f"{pass_name}-step-{step_number}"


def run_isolated(
    store: RunStore,
    steps: list[Step],
    passes: list[Pass],
    base_records: list[dict],
    budget: Budget,
    *,
    parallel: int = DEFAULT_PARALLEL,
    batch: BatchCalls | None = None,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
    on_step: Callable[[dict], None] | None = None,
) -> RunOutcome:
    """Every step from the base run's state before it, not from this run's earlier steps:
    each pass's calls for all steps at once (`parallel` at a time, or the first calls as one
    batch job), the names pass before the words pass, which also sees its own step's names.

    Each pass's part is kept in parts.jsonl as it is done; a step's record is appended once
    all its passes are done. A resume skips the parts already there."""
    outcome = RunOutcome(store.run_id)
    records = store.records()
    done = {record["step"] for record in records}
    parts = store.parts()
    budget.spent += sum(
        attempt.get("cost_usd", 0) for part in parts.values() for attempt in part["attempts"]
    )
    todo = [step for step in steps if step.number not in done]
    stops: list[str] = []
    for index, one_pass in enumerate(passes):
        name = one_pass.task.name
        jobs: dict[str, tuple[Step, PreparedStep, list[dict], str]] = {}
        for step in todo:
            if (step.number, name) in parts:
                continue
            earlier = {p.task.name: parts.get((step.number, p.task.name)) for p in passes[:index]}
            if any(part is None for part in earlier.values()):
                continue  # an earlier pass of this step was not done
            context = isolated_context(base_records, step.number)
            partial = {"step": step.number, "chapter": step.chapter, "passes": earlier}
            prepared = one_pass.task.prepare(step, [*context, partial])
            hash_value = input_hash(prepared, one_pass.task, one_pass.settings)
            jobs[batch_custom_id(name, step.number)] = (step, prepared, context, hash_value)
        if not jobs:
            continue
        log(
            f"{name} pass: {len(jobs)} steps" + (" (batch)" if batch else f", {parallel} at a time")
        )
        answers: dict[str, BatchAnswer] = {}
        if batch is not None:
            try:
                prepared_steps = {custom_id: job[1] for custom_id, job in jobs.items()}
                answers = batch.first_answers(one_pass, prepared_steps, budget)
            except CostCeilingReached as stop:
                outcome.stopped = f"cost ceiling before the {name} batch: {stop}"
                break
            except ProviderError as refused:
                outcome.stopped = f"{name} batch: {refused}"
                break

        stops += _call_pass(store, one_pass, jobs, answers, budget, parts, parallel, sleep, log)
        if stops:
            outcome.stopped = stops[0]
            break
    for step in todo:
        step_parts = {p.task.name: parts.get((step.number, p.task.name)) for p in passes}
        if any(part is None for part in step_parts.values()):
            continue
        record = _step_record(step, step_parts)
        store.append(record)
        records.append(record)
        outcome.steps_done += 1
        if on_step is not None:
            on_step(record)
    outcome.failed_steps = sorted(r["step"] for r in records if r["status"] == "failed")
    return outcome


def _call_pass(
    store: RunStore,
    one_pass: Pass,
    jobs: dict[str, tuple[Step, PreparedStep, list[dict], str]],
    answers: dict[str, BatchAnswer],
    budget: Budget,
    parts: dict[tuple[int, str], dict],
    parallel: int,
    sleep: Callable[[float], None],
    log: Callable[[str], None],
) -> list[str]:
    """One pass of an isolated run over its steps, `parallel` calls at a time; each part is
    kept as it is done. Returns why it stopped early (cost ceiling, refused request), if so."""
    name = one_pass.task.name
    write_lock = threading.Lock()
    stops: list[str] = []

    def work(item: tuple[str, tuple[Step, PreparedStep, list[dict], str]]) -> None:
        custom_id, (step, prepared, context, hash_value) = item
        if stops:
            return
        try:
            part = annotate_step(prepared, one_pass, budget, context, sleep, answers.get(custom_id))
        except CostCeilingReached as stop:
            stops.append(f"cost ceiling before step {step.number} ({name}): {stop}")
            return
        except ProviderError as refused:
            stops.append(f"request refused at step {step.number} ({name}): {refused}")
            return
        part = {**part, "input_hash": hash_value}
        with write_lock:
            store.append_part(step.number, name, part)
            parts[(step.number, name)] = part
        if budget.stopped:
            stops.append(f"cost ceiling during step {step.number}: {budget.stopped}")
        cost = sum(attempt.get("cost_usd") or 0 for attempt in part["attempts"])
        log(
            f"step {step.number} {name}: {part['status']}, "
            f"{len(part['attempts'])} calls, ${cost:.5f}"
        )

    with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
        list(pool.map(work, jobs.items()))
    return stops
