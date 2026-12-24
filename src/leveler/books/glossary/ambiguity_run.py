"""The ambiguity pass over a run's book (docs/glossary.md section 3.3).

It runs after the terms pass and before the words pass. The flagged words of each step (ㄹ pairs
and homograph terms, `ambiguity.py`) are cut into batches of `BATCH_SIZE` items, each sent with
its sentence and a little context, and the model chooses one of two readings per item. Batches
are independent: they run in a thread pool in any order, and the pass resumes at the batches
without a record (a batch is its step and its number in the step; the items follow from the
terms alone, so they are the same on every run of a run id). A reply that is cut off, does not
parse or fails gets one more try; then the batch is marked failed and the run goes on. The
records are in the run's `ambiguity.jsonl`, every request and reply whole, and the decisions are
what `reader.py` applies.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

from leveler.books.annotation.steps import DEFAULT_STEP_CHARACTERS, Step, book_steps
from leveler.books.glossary.ambiguity import (
    CONTEXT_AFTER,
    CONTEXT_BEFORE,
    AmbiguityItem,
    step_items,
)
from leveler.books.glossary.ambiguity_prompt import (
    AMBIGUITY_PROMPT_VERSION,
    SYSTEM_PROMPT,
    item_label,
    user_message,
)
from leveler.books.glossary.ambiguity_reply import check_ambiguity_reply, parse_ambiguity_reply
from leveler.books.glossary.attempts import ask
from leveler.books.glossary.calls import Budget, CostCeilingReached, Prices
from leveler.books.glossary.report import format_report
from leveler.books.glossary.run import claim_pass_identity, existing_run_store
from leveler.books.glossary.store import RunStore, code_version, now, sha256_text
from leveler.books.glossary.terms import TermList
from leveler.rewrite.providers import Provider
from leveler.text.names import normalise
from leveler.text.resolver import Resolver

BATCH_SIZE = 7  # items per call: measured with no loss against single items, far cheaper
ATTEMPTS_PER_BATCH = 2  # the first call and one retry
DEFAULT_CONCURRENCY = 8


@dataclass
class AmbiguityRequest:
    book_path: Path
    model: str
    settings: dict = field(default_factory=dict)  # the role settings; part of the identity
    params: dict = field(default_factory=dict)  # per-call settings of the provider
    concurrency: int = DEFAULT_CONCURRENCY
    prices: Prices = field(default_factory=Prices)
    max_cost: float | None = None
    steps: tuple[int, int] | None = None  # first and last step number to run
    run: str | None = None  # run id whose terms are used (default: the active run)
    directory: Path | None = None  # default: glossary/ next to the book


@dataclass
class AmbiguityOutcome:
    run_id: str
    batches_done: int = 0  # recorded in this call, failed ones included
    failed_batches: list[tuple[int, int]] = field(default_factory=list)  # (step, batch)
    stopped: str | None = None  # why the pass stopped early (cost ceiling)
    spent: float = 0.0  # US dollars, in this call


@dataclass(frozen=True)
class Batch:
    step: Step
    index: int  # in its step, from 1
    items: tuple[AmbiguityItem, ...]


def pending_batches(
    steps: list[Step], terms: TermList, base: Resolver, done: set[tuple[int, int]]
) -> list[Batch]:
    """The batches of the steps without a record (`done`: their (step, batch) numbers): each
    step's items in reading order, `BATCH_SIZE` at a time."""
    batches = []
    for step in steps:
        items = step_items(step, terms, base)
        for index, first in enumerate(range(0, len(items), BATCH_SIZE), start=1):
            if (step.number, index) not in done:
                batches.append(Batch(step, index, tuple(items[first : first + BATCH_SIZE])))
    return batches


def run_batch(
    batch: Batch,
    provider: Provider,
    budget: Budget,
    prices: Prices,
    sleep: Callable[[float], None],
    is_word: Callable[[str], bool],
    params: dict | None = None,
) -> dict:
    """The record of one batch: its attempts and, when one succeeded, what was accepted and
    dropped. `params` are the per-call settings of the provider. Raises CostCeilingReached before
    the first call when the ceiling could be passed."""
    budget.check()
    user = user_message(batch.items)
    attempts: list[dict] = []
    for number in range(ATTEMPTS_PER_BATCH):
        attempt = ask(
            "first" if number == 0 else "retry",
            SYSTEM_PROMPT,
            user,
            provider,
            budget,
            prices,
            sleep,
            parse_ambiguity_reply,
            params,
        )
        attempts.append(attempt)
        if attempt["status"] == "ok":
            break
    record = {
        "step": batch.step.number,
        "batch": batch.index,
        "chapter": batch.step.chapter,
        "prompt_version": AMBIGUITY_PROMPT_VERSION,
        "time": now(),
        "status": "failed",
        "items": [
            {"id": item_label(number), **item.to_json()}
            for number, item in enumerate(batch.items, start=1)
        ],
        "accepted": [],
        "problems": [],
        "choices": {},
        "unanswered": len(batch.items),
    }
    last = attempts[-1]
    if last["status"] == "ok":
        checked = check_ambiguity_reply(last.pop("parsed"), batch.items, is_word)
        record.update(
            status="ok",
            accepted=checked.accepted,
            problems=checked.problems,
            choices=dict(checked.choices),
            unanswered=checked.unanswered,
        )
    for attempt in attempts:
        attempt.pop("parsed", None)
    return {**record, "attempts": attempts}


def _identity(request: AmbiguityRequest, markdown: str, step_characters: int) -> dict:
    return {
        "book_sha256": sha256_text(markdown),
        "model": request.model,
        "settings": {
            **request.settings,
            "step_characters": step_characters,
            "batch_size": BATCH_SIZE,
            "context_before": CONTEXT_BEFORE,
            "context_after": CONTEXT_AFTER,
        },
        "prompt_version": AMBIGUITY_PROMPT_VERSION,
        "system_prompt_sha256": sha256_text(SYSTEM_PROMPT),
        "prices": [request.prices.input_per_million, request.prices.output_per_million],
        "max_cost": request.max_cost,
        "code": code_version(),
    }


def steps_with_terms(store: RunStore) -> tuple[int, int] | None:
    """The steps the ambiguity pass can ask about after the terms pass: from the first to the
    last step whose own and earlier steps all have a successful terms record (None: not even
    step 1)."""
    recorded = {record["step"] for record in store.records() if record["status"] == "ok"}
    last = 0
    while last + 1 in recorded:
        last += 1
    return (1, last) if last else None


def run_ambiguity_pass(
    request: AmbiguityRequest,
    base: Resolver,
    provider: Provider,
    sleep: Callable[[float], None] = time.sleep,
    progress: Callable[[str], None] = print,
) -> AmbiguityOutcome:
    """Run (or continue) the ambiguity pass over the selected steps of a run; see the module
    docstring. The steps are cut with the size the run's terms pass used."""
    store = existing_run_store(request.book_path, request.run, request.directory)
    step_characters = (
        store.run().get("settings", {}).get("step_characters") or DEFAULT_STEP_CHARACTERS
    )
    markdown = normalise(request.book_path.read_text(encoding="utf-8"))
    claim_pass_identity(store, "ambiguity", _identity(request, markdown, step_characters))
    first, last = request.steps or (1, 10**9)
    steps = [s for s in book_steps(markdown, step_characters) if first <= s.number <= last]
    done = {(record["step"], record["batch"]) for record in store.ambiguity_records()}
    batches = pending_batches(steps, store.terms(), base, done)
    budget = Budget(request.max_cost)
    outcome = AmbiguityOutcome(store.run_id)
    with ThreadPoolExecutor(max_workers=max(request.concurrency, 1)) as pool:
        futures = [
            pool.submit(
                run_batch,
                batch,
                provider,
                budget,
                request.prices,
                sleep,
                base.lexicon.is_word,
                request.params,
            )
            for batch in batches
        ]
        for future in as_completed(futures):
            try:
                record = future.result()
            except CostCeilingReached as stop:
                outcome.stopped = str(stop)
                continue
            store.append_ambiguity_record(record)
            outcome.batches_done += 1
            if record["status"] == "failed":
                outcome.failed_batches.append((record["step"], record["batch"]))
            progress(
                f"step {record['step']} batch {record['batch']}: {record['status']}, "
                f"{len(record['accepted'])} decisions"
            )
    outcome.spent = budget.spent
    store.update_run(
        ambiguity={**store.run()["ambiguity"], "updated": now(), "stopped": outcome.stopped}
    )
    store.report_path.write_text(format_report(store) + "\n", encoding="utf-8")
    return outcome
