"""The terms pass over a book (docs/glossary.md section 3.1).

For each step in reading order, one call: the running list and the passage go in, the new and
changed terms come out. A reply that is cut off, does not parse or fails (after the retries of
`calls.py`) gets one more try; then the step is marked failed and the run goes on, with the
list as it was. The record of a step holds every request and reply whole.

A run resumes at the first step without a record (a failed step has one). `steps` limits the
run to a range of steps and `through_chapter` stops it after a chapter, so production can run
chapter by chapter; the same run continues where it stopped. `max_cost` stops the run before
the call that could pass it.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from leveler.books.annotation.steps import DEFAULT_STEP_CHARACTERS, Step, book_steps
from leveler.books.glossary.calls import (
    CUT_OFF_REASONS,
    Budget,
    CallFailed,
    CostCeilingReached,
    Prices,
    call_with_retries,
)
from leveler.books.glossary.occurrences import terms_in_step
from leveler.books.glossary.prompt import PROMPT_VERSION, SYSTEM_PROMPT, user_message
from leveler.books.glossary.reply import ReplyError, check_proposals, new_terms, parse_reply
from leveler.books.glossary.report import format_report
from leveler.books.glossary.store import (
    RunStore,
    active_run,
    code_version,
    glossary_dir,
    identity_differences,
    new_run_id,
    now,
    set_active,
    sha256_text,
)
from leveler.books.glossary.terms import Proposal, TermList
from leveler.rewrite.providers import Completion, Provider
from leveler.text.names import normalise
from leveler.text.resolver import Resolver

ATTEMPTS_PER_STEP = 2  # the first call and one retry


class ResumeRefused(RuntimeError):
    """The run to continue was made with other settings, prompt or book text."""


@dataclass
class RunRequest:
    book_path: Path
    model: str
    settings: dict = field(default_factory=dict)  # sent with every call; part of the identity
    step_characters: int = DEFAULT_STEP_CHARACTERS
    prices: Prices = field(default_factory=Prices)  # for calls with no billed cost
    max_cost: float | None = None
    steps: tuple[int, int] | None = None  # first and last step number to run
    through_chapter: int | None = None  # stop after this chapter (0-based, as in the reader)
    resume: str | None = None  # run id to continue
    activate: bool = False
    directory: Path | None = None  # default: glossary/ next to the book


@dataclass
class RunOutcome:
    run_id: str
    steps_done: int = 0  # recorded in this call, failed ones included
    failed_steps: list[int] = field(default_factory=list)
    stopped: str | None = None  # why the run stopped early (cost ceiling)


def _attempt_record(
    kind: str, user: str, completion: Completion | None, extra: dict, prices: Prices
) -> dict:
    """One call, whole: request, reply, reasoning, usage, cost, host, finish reason."""
    record = {"kind": kind, "time": now(), "system": SYSTEM_PROMPT, "request": user, **extra}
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
        "input_tokens": input_tokens,
        "cached_input_tokens": usage.get("cached_input_tokens", 0),
        "output_tokens": output_tokens,
        "reasoning_tokens": usage.get("reasoning_tokens", 0),
        "cost_usd": billed if billed is not None else prices.cost(input_tokens, output_tokens),
        "cost_source": "billed" if billed is not None else "price table",
    }


def _ask(
    kind: str,
    user: str,
    provider: Provider,
    budget: Budget,
    prices: Prices,
    sleep: Callable[[float], None],
) -> dict:
    """One attempt: call the model; `status` is ok, error, cut_off or parse_error (with the
    parsed `proposals` when ok). A request the API refuses is raised."""
    try:
        result = call_with_retries(
            provider, SYSTEM_PROMPT, [{"role": "user", "content": user}], {}, sleep
        )
    except CallFailed as failure:
        if not failure.retryable:
            raise
        extra = {
            "status": "error",
            "error": str(failure),
            "rate_limit_waits": failure.rate_limit_waits,
        }
        return _attempt_record(kind, user, None, extra, prices)
    extra = {
        "network_errors": result.network_errors,
        "rate_limit_waits": result.rate_limit_waits,
        "latency_ms": round(result.latency_ms),
    }
    attempt = _attempt_record(kind, user, result.completion, extra, prices)
    budget.charge(attempt["cost_usd"])
    if attempt["cut_off"]:
        return {**attempt, "status": "cut_off", "problem": "cut off"}
    try:
        proposals = parse_reply(result.completion.text)
    except ReplyError as error:
        return {**attempt, "status": "parse_error", "problem": str(error)}
    return {**attempt, "status": "ok", "proposals": proposals}


def run_step(
    step: Step,
    terms: TermList,
    base: Resolver,
    provider: Provider,
    budget: Budget,
    prices: Prices,
    sleep: Callable[[float], None],
) -> dict:
    """The record of one step: its attempts and, when one succeeded, what was accepted and
    dropped. Raises CostCeilingReached before the first call when the ceiling could be passed
    (the retry of a step may pass it by one call)."""
    budget.check()
    user = user_message(terms, step.text)
    attempts: list[dict] = []
    for number in range(ATTEMPTS_PER_STEP):
        attempt = _ask("first" if number == 0 else "retry", user, provider, budget, prices, sleep)
        attempts.append(attempt)
        if attempt["status"] == "ok":
            break
    record = {
        "step": step.number,
        "chapter": step.chapter,
        "characters": step.characters,
        "prompt_version": PROMPT_VERSION,
        "time": now(),
        "listed_before": len(terms),
        "status": "failed",
        "accepted": [],
        "problems": [],
        "warnings": {},
    }
    last = attempts[-1]
    if last["status"] == "ok":
        proposals = last.pop("proposals")
        candidates = new_terms(proposals)
        found = terms_in_step(step, base, candidates)
        checked = check_proposals(proposals, terms, found)
        record.update(status="ok", problems=checked.problems, warnings=checked.warnings)
        record["accepted"] = [proposal.to_json() for proposal in checked.accepted]
    for attempt in attempts:
        attempt.pop("proposals", None)
    return {**record, "attempts": attempts}


def _run_settings(request: RunRequest, markdown: str) -> dict:
    return {
        "book": request.book_path.parent.name,
        "book_sha256": sha256_text(markdown),
        "model": request.model,
        "settings": {**request.settings, "step_characters": request.step_characters},
        "prompt_version": PROMPT_VERSION,
        "system_prompt_sha256": sha256_text(SYSTEM_PROMPT),
        "prices": [request.prices.input_per_million, request.prices.output_per_million],
        "max_cost": request.max_cost,
        "code": code_version(),
    }


def _open_store(request: RunRequest, directory: Path, run: dict) -> RunStore:
    if request.resume is None:
        store = RunStore(directory / new_run_id(request.model, directory))
        store.create({"run_id": store.run_id, "started": now(), **run})
        return store
    store = RunStore(directory / request.resume)
    if not store.exists():
        raise ResumeRefused(f"no run at {store.directory}")
    differences = identity_differences(store.run(), run)
    if differences:
        raise ResumeRefused(f"{request.resume} was made with other {', '.join(differences)}")
    return store


def selected_steps(steps: list[Step], request: RunRequest) -> list[Step]:
    first, last = request.steps or (1, len(steps))
    through = request.through_chapter
    return [
        step
        for step in steps
        if first <= step.number <= last and (through is None or step.chapter <= through)
    ]


def run_terms_pass(
    request: RunRequest,
    base: Resolver,
    provider: Provider,
    sleep: Callable[[float], None] = time.sleep,
    progress: Callable[[str], None] = print,
) -> RunOutcome:
    """Run (or continue) the terms pass over the selected steps; see the module docstring."""
    markdown = normalise(request.book_path.read_text(encoding="utf-8"))
    steps = selected_steps(book_steps(markdown, request.step_characters), request)
    directory = request.directory or glossary_dir(request.book_path)
    store = _open_store(request, directory, _run_settings(request, markdown))
    terms = store.replay()
    done = {record["step"] for record in store.records()}
    budget = Budget(request.max_cost)
    outcome = RunOutcome(store.run_id)
    for step in steps:
        if step.number in done:
            continue
        try:
            record = run_step(step, terms, base, provider, budget, request.prices, sleep)
        except CostCeilingReached as stop:
            outcome.stopped = str(stop)
            break
        store.append(record)
        terms.fold(
            [Proposal.from_json(item) for item in record["accepted"]], step.number, step.chapter
        )
        store.write_terms(terms)
        outcome.steps_done += 1
        if record["status"] == "failed":
            outcome.failed_steps.append(step.number)
        progress(
            f"step {step.number} (chapter {step.chapter}): {record['status']}, "
            f"{len(record['accepted'])} items, {len(terms)} terms listed"
        )
    if not store.terms_path.exists():
        store.write_terms(terms)
    store.update_run(updated=now(), stopped=outcome.stopped)
    store.report_path.write_text(format_report(store) + "\n", encoding="utf-8")
    if request.activate or active_run(directory) is None:
        set_active(directory, store.run_id)
    return outcome
