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
from leveler.books.glossary.attempts import ask
from leveler.books.glossary.calls import Budget, CostCeilingReached, Prices
from leveler.books.glossary.occurrences import terms_in_step
from leveler.books.glossary.prompt import PROMPT_VERSION, SYSTEM_PROMPT, user_message
from leveler.books.glossary.reply import check_proposals, new_terms, parse_reply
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
from leveler.rewrite.providers import Provider
from leveler.text.names import normalise
from leveler.text.resolver import Resolver

ATTEMPTS_PER_STEP = 2  # the first call and one retry


class ResumeRefused(RuntimeError):
    """The run to continue was made with other settings, prompt or book text."""


@dataclass
class RunRequest:
    book_path: Path
    model: str
    settings: dict = field(default_factory=dict)  # the role settings; part of the identity
    params: dict = field(default_factory=dict)  # per-call settings of the provider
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
    spent: float = 0.0  # US dollars, in this call


def existing_run_store(book_path: Path, run: str | None, directory: Path | None) -> RunStore:
    """The store of run `run` (default: the active run), which must have a terms list; shared by
    the passes that follow the terms pass."""
    directory = directory or glossary_dir(book_path)
    run_id = run or active_run(directory)
    if run_id is None:
        raise ResumeRefused(f"no --run given and no active run in {directory}")
    store = RunStore(directory / run_id)
    if not store.exists() or not store.terms_path.is_file():
        raise ResumeRefused(f"no run with a terms list at {store.directory}")
    return store


def claim_pass_identity(store: RunStore, section: str, identity: dict) -> None:
    """Record a later pass's identity in run.json under `section` the first time; afterwards
    refuse to continue with another one."""
    stored = store.run().get(section)
    if stored is None:
        store.update_run(**{section: {"started": now(), **identity}})
        return
    differences = identity_differences(stored, identity)
    if differences:
        raise ResumeRefused(
            f"{store.run_id} {section} were made with other {', '.join(differences)}"
        )


def run_step(
    step: Step,
    terms: TermList,
    base: Resolver,
    provider: Provider,
    budget: Budget,
    prices: Prices,
    sleep: Callable[[float], None],
    params: dict | None = None,
) -> dict:
    """The record of one step: its attempts and, when one succeeded, what was accepted and
    dropped. `params` are the per-call settings of the provider. Raises CostCeilingReached before
    the first call when the ceiling could be passed (a retry may pass it by one call)."""
    budget.check()
    user = user_message(terms, step.text)
    attempts: list[dict] = []
    for number in range(ATTEMPTS_PER_STEP):
        attempt = ask(
            "first" if number == 0 else "retry",
            SYSTEM_PROMPT,
            user,
            provider,
            budget,
            prices,
            sleep,
            parse_reply,
            params,
        )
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
        proposals = last.pop("parsed")
        candidates = new_terms(proposals)
        found = terms_in_step(step, base, candidates)
        checked = check_proposals(proposals, terms, found)
        record.update(status="ok", problems=checked.problems, warnings=checked.warnings)
        record["accepted"] = [proposal.to_json() for proposal in checked.accepted]
    for attempt in attempts:
        attempt.pop("parsed", None)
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
            record = run_step(
                step, terms, base, provider, budget, request.prices, sleep, request.params
            )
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
    outcome.spent = budget.spent
    if not store.terms_path.exists():
        store.write_terms(terms)
    store.update_run(updated=now(), stopped=outcome.stopped)
    store.report_path.write_text(format_report(store) + "\n", encoding="utf-8")
    if request.activate or active_run(directory) is None:
        set_active(directory, store.run_id)
    return outcome
