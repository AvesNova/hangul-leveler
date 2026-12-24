"""The whole making of a book's term list (docs/glossary.md section 3.1), as one function.

`list_book_terms` runs, in order: the terms pass; once the list covers the book, the recall
check (`recall.py`), which shares the cost ceiling (it gets what the terms pass left); then it
judges the run (`acceptance.py`), writes the report again and makes the run the book's active
run when it is accepted: the book's first accepted run, or any with `activate`. It either
finishes or raises or returns a clear state, and never prompts, so a screen that uploads a book
can call it. A run that stops early (cost ceiling) or does not cover the book yet is neither
judged nor activated; a run that fails acceptance raises `RunNotAccepted` and stays on disk,
inactive.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from leveler.books.glossary.acceptance import RunNotAccepted, acceptance_line, judge_run
from leveler.books.glossary.recall import RecallOutcome, RecallRequest, run_recall_check
from leveler.books.glossary.report import format_report
from leveler.books.glossary.run import RunOutcome, RunRequest, run_terms_pass
from leveler.books.glossary.store import RunStore, active_run, glossary_dir, set_active
from leveler.rewrite.providers import Provider
from leveler.text.resolver import Resolver


@dataclass(frozen=True)
class RecallModel:
    """What the recall check calls the model with: its name, the role settings (part of the run's
    identity) and the per-call parameters of the provider."""

    model: str
    settings: dict
    params: dict


@dataclass
class ListingOutcome:
    terms: RunOutcome
    recall: RecallOutcome | None = None  # asked once the list covers the book
    acceptance: dict | None = None  # judged once the list covers the book
    activated: bool = False  # made the book's active run by this call


def list_book_terms(
    terms_request: RunRequest,
    recall_model: RecallModel,
    base: Resolver,
    terms_provider: Provider,
    recall_provider: Provider,
    activate: bool = False,
    sleep: Callable[[float], None] = time.sleep,
    progress: Callable[[str], None] = print,
) -> ListingOutcome:
    """Make (or continue) a book's term list; see the module docstring. Raises StepFailed,
    RecallFailed, ResumeRefused or RunNotAccepted."""
    terms = run_terms_pass(terms_request, base, terms_provider, sleep, progress)
    outcome = ListingOutcome(terms)
    if terms.stopped or not terms.covers_book:
        return outcome
    left = None if terms_request.max_cost is None else max(terms_request.max_cost - terms.spent, 0)
    recall_request = RecallRequest(
        book_path=terms_request.book_path,
        model=recall_model.model,
        settings=recall_model.settings,
        params=recall_model.params,
        prices=terms_request.prices,
        max_cost=left,
        run=terms.run_id,
        directory=terms_request.directory,
    )
    outcome.recall = run_recall_check(recall_request, base, recall_provider, sleep, progress)
    if outcome.recall.stopped:
        return outcome
    directory = terms_request.directory or glossary_dir(terms_request.book_path)
    store = RunStore(directory / terms.run_id)
    outcome.acceptance = judge_run(store, terms_request.book_path, base)
    store.report_path.write_text(format_report(store) + "\n", encoding="utf-8")
    if not outcome.acceptance["passed"]:
        raise RunNotAccepted(f"{store.run_id}: {acceptance_line(outcome.acceptance)}")
    if activate or active_run(directory) is None:
        set_active(directory, store.run_id)
        outcome.activated = True
    return outcome
