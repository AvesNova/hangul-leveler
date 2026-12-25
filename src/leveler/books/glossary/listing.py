"""The making of a book's term list (docs/glossary.md section 3.1), as one function.

A list is made, checked and used a chapter at a time: `list_book_terms` runs the terms pass as
far as the request says (`through_chapter`; a run that exists is continued, and earlier chapters
are not asked again), then the recall check through the last chapter the run now covers
(`recall.py`), which shares the cost ceiling (it gets what the terms pass left); then it judges
the run through that chapter (`acceptance.py`), writes the report again and, when the run is
accepted, makes it the book's active list through that chapter. It either finishes, raises or
returns a clear state, and never prompts, so a step of automatic preparation can call it.

Which run becomes active is a rule of the code: a book's first accepted run, and from then on
that same run as it is accepted through later chapters. An accepted run of a book whose active
list is another run is kept and not activated (`ListingOutcome.not_activated`): replacing a
list that readers use changes sections they have read, which is not automatic yet. A run that
stops early (cost ceiling) or covers no whole chapter yet is neither judged nor activated; a run
that fails acceptance raises `RunNotAccepted`, stays on disk, and the active list stays as it
was (still usable through the chapter it was accepted through).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from leveler.books.glossary.acceptance import RunNotAccepted, acceptance_line, judge_run
from leveler.books.glossary.recall import RecallOutcome, RecallRequest, run_recall_check
from leveler.books.glossary.report import format_report
from leveler.books.glossary.run import RunOutcome, RunRequest, run_terms_pass
from leveler.books.glossary.store import (
    RunStore,
    active_list,
    glossary_dir,
    set_active,
    sha256_text,
)
from leveler.rewrite.providers import Provider
from leveler.text.names import normalise
from leveler.text.resolver import Resolver


@dataclass(frozen=True)
class RecallModel:
    """What the recall check calls the model with: its name, the role settings (stored with
    every record) and the per-call parameters of the provider."""

    model: str
    settings: dict
    params: dict


@dataclass
class ListingOutcome:
    terms: RunOutcome
    recall: RecallOutcome | None = None  # asked once the run covers a whole chapter
    acceptance: dict | None = None  # judged after the recall check
    activated: bool = False  # the book's active list is this run, through the chapter judged
    not_activated: str | None = None  # why an accepted run was not made the active list


def run_in_progress(
    book_path: Path, step_characters: int, directory: Path | None = None
) -> str | None:
    """The id of the run a book's list is continued in: the newest run made from the book's
    present text with this step size, or None when there is none and a new run is to be
    started. Run ids start with their time, so the newest is the last by name."""
    directory = directory or glossary_dir(book_path)
    text = sha256_text(normalise(book_path.read_text(encoding="utf-8")))
    found = None
    for path in sorted(directory.glob("*/run.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        settings = run.get("settings", {})
        if run.get("book_sha256") == text and settings.get("step_characters") == step_characters:
            found = path.parent.name
    return found


def list_book_terms(
    terms_request: RunRequest,
    recall_model: RecallModel,
    base: Resolver,
    terms_provider: Provider,
    recall_provider: Provider,
    sleep: Callable[[float], None] = time.sleep,
    progress: Callable[[str], None] = print,
) -> ListingOutcome:
    """Make, or extend by chapters, a book's term list; see the module docstring. Raises
    StepFailed, RecallFailed, ResumeRefused or RunNotAccepted."""
    terms = run_terms_pass(terms_request, base, terms_provider, sleep, progress)
    outcome = ListingOutcome(terms)
    through = terms.listed_through_chapter
    if terms.stopped or through < 0:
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
        through_chapter=through,
        booking=terms_request.booking,
    )
    outcome.recall = run_recall_check(recall_request, base, recall_provider, sleep, progress)
    if outcome.recall.stopped:
        return outcome
    directory = terms_request.directory or glossary_dir(terms_request.book_path)
    store = RunStore(directory / terms.run_id)
    outcome.acceptance = judge_run(
        store, terms_request.book_path, base, through, outcome.recall.walk
    )
    store.report_path.write_text(format_report(store) + "\n", encoding="utf-8")
    if not outcome.acceptance["passed"]:
        raise RunNotAccepted(f"{store.run_id}: {acceptance_line(outcome.acceptance)}")
    active = active_list(directory)
    if active is None or active.run_id == store.run_id:
        set_active(directory, store.run_id, through)
        outcome.activated = True
    else:
        outcome.not_activated = (
            f"the book's active list is run {active.run_id}; replacing a list in use is not "
            "automatic"
        )
    return outcome
