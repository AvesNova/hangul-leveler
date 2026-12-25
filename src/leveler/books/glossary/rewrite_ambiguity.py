"""The ambiguity pass over a rewritten book (docs/glossary.md section 3.3, `rewrite_view.py`).

A rewrite says its sentences in new words, so few of the source run's decisions reach it (they
are keyed by sentence). Each published section is asked the same questions the source's steps
are (a term that is also a word, ㄹ-irregular readings), with the terms listed by the end of its
source chapter, in batches of `BATCH_SIZE`. A batch is its section id and its number in the
section; a section id holds a hash of the section's text, so a section written anew is asked
again. Records are appended to the rewrite's own `glossary/ambiguity.jsonl` with the source run
they were made with: the reader uses those made with the source run now active.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

from leveler.books.glossary.ambiguity_run import (
    DEFAULT_CONCURRENCY,
    Batch,
    pending_batches,
    run_batch,
)
from leveler.books.glossary.calls import Budget, CostCeilingReached, Prices
from leveler.books.glossary.reader import GlossaryRun
from leveler.books.glossary.rewrite_view import (
    own_ambiguity_records,
    rewrite_ambiguity_path,
    rewrite_sections,
    source_run_id,
)
from leveler.books.rewritten import rewrite_source
from leveler.errors import Refusal
from leveler.preparation.ledger import Booking
from leveler.rewrite.paid import CallLog
from leveler.rewrite.providers import Provider
from leveler.stored import append_jsonl
from leveler.text.resolver import Resolver


@dataclass
class RewriteAmbiguityRequest:
    book_path: Path  # the rewritten book's book.md
    model: str
    settings: dict = field(default_factory=dict)  # stored with every record
    params: dict = field(default_factory=dict)  # per-call settings of the provider
    concurrency: int = DEFAULT_CONCURRENCY
    prices: Prices = field(default_factory=Prices)
    max_cost: float | None = None
    sections: frozenset[str] | None = None  # only these section ids (None: every section)
    booking: Booking | None = None  # the ledger the calls are booked in; None: not booked


@dataclass
class RewriteAmbiguityOutcome:
    source_run: str
    batches_done: int = 0  # recorded in this call, failed ones included
    failed_batches: list[tuple[str, int]] = field(default_factory=list)  # (section id, batch)
    stopped: str | None = None  # why the pass stopped early (cost ceiling)
    # chosen sections with no batch to ask and none recorded: nothing in them is ambiguous
    without_batches: list[str] = field(default_factory=list)
    spent: float = 0.0  # US dollars, in this call


def rewrite_batches(
    book_path: Path,
    source: GlossaryRun,
    base: Resolver,
    sections: Iterable[str] | None = None,
) -> list[tuple[str, Batch]]:
    """(section id, batch) of every batch without a record for the active source run, of the
    chosen sections (default: all), in reading order."""
    chosen = None if sections is None else set(sections)
    done = {(record["section"], record["batch"]) for record in own_ambiguity_records(book_path)}
    batches = []
    for section in rewrite_sections(book_path, source):
        if chosen is not None and section.id not in chosen:
            continue
        recorded = {(section.step.number, batch) for sid, batch in done if sid == section.id}
        for batch in pending_batches([section.step], source.terms, base, recorded):
            batches.append((section.id, batch))
    return batches


def run_rewrite_ambiguity_pass(
    request: RewriteAmbiguityRequest,
    base: Resolver,
    provider: Provider,
    progress: Callable[[str], None] = print,
) -> RewriteAmbiguityOutcome:
    """Ask the open batches of the rewritten book's sections (see the module docstring)."""
    source_path = rewrite_source(request.book_path)
    source = GlossaryRun.load(source_path) if source_path else None
    run_id = source_run_id(request.book_path)
    if source is None or run_id is None:
        raise Refusal(f"{request.book_path} is not a rewritten book with a glossary run")
    batches = rewrite_batches(request.book_path, source, base, request.sections)
    budget = Budget(request.max_cost)
    outcome = RewriteAmbiguityOutcome(run_id)
    asked = {section_id for section_id, _ in batches}
    asked |= {record["section"] for record in own_ambiguity_records(request.book_path)}
    outcome.without_batches = [
        section.id
        for section in rewrite_sections(request.book_path, source)
        if (request.sections is None or section.id in request.sections) and section.id not in asked
    ]
    path = rewrite_ambiguity_path(request.book_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    log = CallLog(path.parent, request.booking)  # with its batches, beside the records
    with ThreadPoolExecutor(max_workers=max(request.concurrency, 1)) as pool:
        futures = {
            pool.submit(
                run_batch,
                batch,
                provider,
                budget,
                request.prices,
                base.lexicon.is_word,
                request.params,
                log,
                f"{section_id}/{batch.index}",
            ): section_id
            for section_id, batch in batches
        }
        for future in as_completed(futures):
            section_id = futures[future]
            try:
                record = future.result()
            except CostCeilingReached as stop:
                outcome.stopped = str(stop)
                continue
            record = {
                "section": section_id,
                "source_run": run_id,
                "model": request.model,
                "settings": request.settings,
                **record,
            }
            append_jsonl(path, record)
            outcome.batches_done += 1
            if record["status"] == "failed":
                outcome.failed_batches.append((section_id, record["batch"]))
            progress(
                f"{section_id} batch {record['batch']}: {record['status']}, "
                f"{len(record['accepted'])} decisions"
            )
    outcome.spent = budget.spent
    return outcome
