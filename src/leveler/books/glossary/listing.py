"""The whole making of a book's term list (docs/glossary.md section 3.1), as one function.

`list_book_terms` runs the terms pass; once the list covers the book it judges the run
(`acceptance.py`) and makes it the book's active run when it is accepted: the book's first
accepted run, or any with `activate`. It either finishes or raises or returns a clear state, and
never prompts, so a screen that uploads a book can call it. A run that stops early (cost
ceiling) or does not cover the book yet is neither judged nor activated; a run that fails
acceptance raises `RunNotAccepted` and stays on disk, inactive.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from leveler.books.glossary.acceptance import RunNotAccepted, acceptance_line, judge_run
from leveler.books.glossary.report import format_report
from leveler.books.glossary.run import RunOutcome, RunRequest, run_terms_pass
from leveler.books.glossary.store import RunStore, active_run, glossary_dir, set_active
from leveler.rewrite.providers import Provider
from leveler.text.resolver import Resolver


@dataclass
class ListingOutcome:
    terms: RunOutcome
    acceptance: dict | None = None  # judged once the list covers the book
    activated: bool = False  # made the book's active run by this call


def list_book_terms(
    terms_request: RunRequest,
    base: Resolver,
    terms_provider: Provider,
    activate: bool = False,
    sleep: Callable[[float], None] = time.sleep,
    progress: Callable[[str], None] = print,
) -> ListingOutcome:
    """Make (or continue) a book's term list; see the module docstring. Raises StepFailed,
    ResumeRefused or RunNotAccepted."""
    terms = run_terms_pass(terms_request, base, terms_provider, sleep, progress)
    outcome = ListingOutcome(terms)
    if terms.stopped or not terms.covers_book:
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
