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
list is another run of the present text is kept and not activated
(`ListingOutcome.not_activated`). A list made from another text of the book
(`store.list_of_another_text`) is replaced, by a run the preparation could have made itself:
of the present text, started with the terms role's default settings and the present prompt
(`pipeline_terms_settings`, `run.made_like`), with no hole. The run continued is the newest
accepted such run, else the newest such run, else a new one; once it is accepted it becomes the
active list, with a line in the book's replacements log (`store.record_replacement`). A run
started with other settings (an experiment's: `--role`) is never continued or activated in its
place. A replacement applies to the sections prepared from then on: the published sections
keep what was made for them (their per-word records are frozen). A run that stops early (cost
ceiling) or covers no whole chapter yet is neither judged nor activated; a run that fails
acceptance raises `RunNotAccepted`, stays on disk, and the active list stays as it was (still
usable through the chapter it was accepted through).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from leveler.books.glossary.acceptance import RunNotAccepted, acceptance_line, judge_run
from leveler.books.glossary.recall import RecallOutcome, RecallRequest, run_recall_check
from leveler.books.glossary.report import format_report
from leveler.books.glossary.run import RunOutcome, RunRequest, hole, made_like, run_terms_pass
from leveler.books.glossary.store import (
    RunStore,
    active_list,
    book_text_sha256,
    glossary_dir,
    list_of_another_text,
    record_replacement,
    replacements,
    set_active,
)
from leveler.rewrite.providers import Provider
from leveler.rewrite.roles import TERMS, TERMS_DEFAULT, roles_with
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


def pipeline_terms_settings() -> dict:
    """The role settings the preparation's term-list piece makes and extends lists with: the
    terms role's defaults (`books glossary run` with no `--role`)."""
    return asdict(roles_with({}, {TERMS: TERMS_DEFAULT})[TERMS])


def run_in_progress(
    book_path: Path,
    step_characters: int,
    settings: dict | None = None,
    directory: Path | None = None,
) -> str | None:
    """The id of the run a book's list is continued in, of the book's present text and with this
    step size: the active run; when the active list is of another text (or there is none), of
    the runs a call with role settings `settings` (default: the preparation's,
    `pipeline_terms_settings`) could have started itself and that have no hole, the newest
    accepted one, else the newest; None when there is none and a new run is to be started. Run
    ids start with their time, so the newest is the last by name."""
    directory = directory or glossary_dir(book_path)
    settings = pipeline_terms_settings() if settings is None else settings
    text = book_text_sha256(book_path)
    runs = {}
    for path in sorted(directory.glob("*/run.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        found = run.get("settings", {}).get("step_characters")
        if run.get("book_sha256") == text and found == step_characters:
            runs[path.parent.name] = run
    active = active_list(directory)
    if active is not None and active.run_id in runs:
        return active.run_id
    own = [
        run_id
        for run_id, run in runs.items()
        if made_like(run, settings) and hole(RunStore(directory / run_id).records()) is None
    ]
    accepted = [run_id for run_id in own if runs[run_id].get("acceptance", {}).get("passed")]
    return (accepted or own or [None])[-1]


def list_book_terms(
    terms_request: RunRequest,
    recall_model: RecallModel,
    base: Resolver,
    terms_provider: Provider,
    recall_provider: Provider,
    progress: Callable[[str], None] = print,
) -> ListingOutcome:
    """Make, or extend by chapters, a book's term list; see the module docstring. Raises
    StepFailed, RecallFailed, ResumeRefused or RunNotAccepted."""
    terms = run_terms_pass(terms_request, base, terms_provider, progress)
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
    outcome.recall = run_recall_check(recall_request, base, recall_provider, progress)
    if outcome.recall.stopped:
        return outcome
    directory = terms_request.directory or glossary_dir(terms_request.book_path)
    store = RunStore(directory / terms.run_id)
    outcome.acceptance = judge_run(
        store, terms_request.book_path, base, through, outcome.recall.walk
    )
    store.report_path.write_text(format_report(store) + "\n", encoding="utf-8")
    if not outcome.acceptance["passed"]:
        raise RunNotAccepted(
            f"{store.run_id}: {acceptance_line(outcome.acceptance)}. The active list stays as it "
            "was; the run is tried again only by other code, so what lets the list go on is a "
            "change to the terms pass (its prompt or the terms role's settings, which starts a "
            "new run) or to the acceptance limits (acceptance.py)"
        )
    outcome.not_activated = activate(terms_request.book_path, directory, store.run_id, through)
    outcome.activated = outcome.not_activated is None
    return outcome


def activate(book_path: Path, directory: Path, run_id: str, through: int) -> str | None:
    """Make accepted run `run_id` the book's active list through chapter `through` when the rule
    of the module says so: the book has no list, the list is this run, or the list was made
    from another text of the book and this run is one the preparation could have made itself
    (it is then replaced, and the replacement logged). Returns why it was not made active, or
    None when it was.

    The log line is written before the pointer: a process stopped between the two leaves the
    line and the old pointer, so the call that activates the run again finds its line already
    there (the last one, of the same two runs) and does not write it twice."""
    active = active_list(directory)
    replaced = None if active is None else list_of_another_text(book_path, directory)
    if active is not None and active.run_id != run_id:
        if replaced is None:
            return (
                f"the book's active list is run {active.run_id}, of the present text; an "
                "accepted run of the same text does not replace it"
            )
        if not made_like(RunStore(directory / run_id).run(), pipeline_terms_settings()):
            return (
                f"{replaced}; run {run_id} was not made with the preparation's settings and "
                "prompt, so it does not replace it by itself"
            )
    if active is None or active.run_id != run_id:
        old_run = None if active is None else active.run_id
        logged = replacements(directory)
        if not logged or (logged[-1]["old_run"], logged[-1]["new_run"]) != (old_run, run_id):
            reason = replaced or "the book's first accepted list"
            record_replacement(directory, old_run, run_id, published_sections(book_path), reason)
    set_active(directory, run_id, through)
    return None


def published_sections(book_path: Path) -> int | None:
    """How many sections the reader's book of source book `book_path` has published (None: it
    has no reader's book): the first section a list activated now is used for."""
    from leveler.books.rewritten import REWRITE_FILE, rewritten_slug

    info = book_path.parent.parent / rewritten_slug(book_path.parent.name) / REWRITE_FILE
    if not info.is_file():
        return None
    return len(json.loads(info.read_text(encoding="utf-8"))["sections"])
