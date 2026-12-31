"""The making of a book's term list (docs/glossary.md section 3.1), as one function.

A list is made, checked and used a chapter at a time: `list_book_terms` runs the terms pass as
far as the request says (`through_chapter`; a run that exists is continued, and earlier chapters
are not asked again), then the recall check through the last chapter the run now covers
(`recall.py`), which shares the cost ceiling (it gets what the terms pass left); then it judges
the run through that chapter (`acceptance.py`), writes the report again and, when the run is
accepted, makes it the book's active list through that chapter. It either finishes, raises or
returns a clear state, and never prompts, so a step of automatic preparation can call it.

Which run is active is one rule of the code (`activate`). A run becomes the active list when it
is of the book's present text, was made with the preparation's step size and its present
settings and prompts of both passes, terms and recall (`pipeline_terms_settings`,
`pipeline_recall_settings`, `run.made_like`), and is accepted at least as far as the active list
reaches; a list made from another text of the book (`store.list_of_another_text`) reaches no
chapter of the present one. Each change of the active run is a line in the book's replacements
log (`store.record_replacement`). A run made with other settings of either pass (an
experiment's: `--role`) is never made active. The active run itself stays active as it is
extended, whatever settings a later call has.

Which run is continued is `run_in_progress`: the active one, unless its text is not the present
one, or it failed acceptance and the settings or the prompt have changed since. Then it is a run
that could replace it, a new one when there is none. A new run starts from the first chapter; the
preparation makes one that is to replace a list of the present text a chapter a piece
(`replacement_chapter`), so that each piece stays under its ceiling.

A replacement applies to the sections prepared from then on: the published sections keep what
was made for them (their per-word records are frozen). A run that stops early (cost ceiling) or
covers no whole chapter yet is neither judged nor activated; a run that fails acceptance raises
`RunNotAccepted`, stays on disk, and the active list stays as it was (still usable through the
chapter it was accepted through).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from leveler.books.annotation.steps import DEFAULT_STEP_CHARACTERS
from leveler.books.glossary.acceptance import RunNotAccepted, acceptance_line, judge_run
from leveler.books.glossary.recall import RecallOutcome, RecallRequest, run_recall_check
from leveler.books.glossary.report import format_report
from leveler.books.glossary.run import (
    RunOutcome,
    RunRequest,
    hole,
    made_like,
    made_like_present,
    run_terms_pass,
)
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
from leveler.rewrite.roles import RECALL, TERMS
from leveler.rewrite.step_settings import settings_for_book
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


def pipeline_terms_settings(book_path: Path) -> dict:
    """The role settings the preparation's term-list piece makes and extends the book's list
    with: the terms role's as they are set now (`rewrite/step_settings.py`; `books glossary run`
    with no `--role`)."""
    return asdict(settings_for_book(book_path).roles[TERMS])


def pipeline_recall_settings(book_path: Path) -> dict:
    """The same of the recall check that follows: the recall role's."""
    return asdict(settings_for_book(book_path).roles[RECALL])


def run_in_progress(
    book_path: Path,
    step_characters: int,
    settings: dict | None = None,
    recall_settings: dict | None = None,
    directory: Path | None = None,
) -> str | None:
    """The id of the run a book's list is continued in, of the book's present text and with this
    step size: the active run, unless it failed acceptance and `settings` or the prompt are not
    those of its last step any more. Else (or when the active list is of another text, or there
    is none), of the runs made with the terms role's `settings`, the recall role's
    `recall_settings` (default of both: the preparation's, `pipeline_terms_settings`,
    `pipeline_recall_settings`) and the present prompts that have no hole, the newest accepted
    one, else the newest; None when there is none and a new run is to be started. A run that
    failed is still one of them, so each change of the settings or prompt starts one run at
    most. Run ids start with their time, so the newest is the last by name."""
    directory = directory or glossary_dir(book_path)
    settings = pipeline_terms_settings(book_path) if settings is None else settings
    if recall_settings is None:
        recall_settings = pipeline_recall_settings(book_path)
    text = book_text_sha256(book_path)
    runs = {}
    for path in sorted(directory.glob("*/run.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        found = run.get("settings", {}).get("step_characters")
        if run.get("book_sha256") == text and found == step_characters:
            runs[path.parent.name] = run
    active = active_list(directory)
    if active is not None and active.run_id in runs:
        failed = not runs[active.run_id].get("acceptance", {"passed": True})["passed"]
        last_step = RunStore(directory / active.run_id).records()[-1:]
        if not failed or all(made_like_present(step, settings) for step in last_step):
            return active.run_id
    own = [
        run_id
        for run_id in runs
        if made_like(RunStore(directory / run_id), settings, recall_settings)
        and hole(RunStore(directory / run_id).records()) is None
    ]
    accepted = [run_id for run_id in own if runs[run_id].get("acceptance", {}).get("passed")]
    return (accepted or own or [None])[-1]


def replacement_chapter(book_path: Path, step_characters: int) -> int | None:
    """The chapter through which the preparation's next piece makes the run that is to replace
    the book's active list of the present text: the first one the run is not accepted through (0
    for a run to be started; the chapter of its last step when it was stopped before it was
    judged there, `recall.py` having dropped the judgement before). None when no such
    replacement is under way."""
    directory = glossary_dir(book_path)
    active = active_list(directory)
    if active is None or list_of_another_text(book_path, directory) is not None:
        return None
    run_id = run_in_progress(book_path, step_characters)
    if run_id == active.run_id:
        return None
    if run_id is None:
        return 0
    store = RunStore(directory / run_id)
    acceptance = store.run().get("acceptance")
    if acceptance is None:
        return max((record["chapter"] for record in store.records()), default=0)
    return acceptance["through_chapter"] + (1 if acceptance["passed"] else 0)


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
            "was; what lets the list go on is a change to the terms pass (its prompt, or the terms "
            "role's settings and `leveler prepare retry`: a new run then starts from the first "
            "chapter, and replaces the active list once it is accepted as far) or to the "
            "acceptance limits (acceptance.py: this run is then judged again)"
        )
    outcome.not_activated = activate(terms_request.book_path, directory, store.run_id, through)
    outcome.activated = outcome.not_activated is None
    return outcome


def activate(book_path: Path, directory: Path, run_id: str, through: int) -> str | None:
    """Make run `run_id`, of the book's present text and accepted through chapter `through`, the
    book's active list that far when it is so already or the rule of the module says so; a
    change of the active run is logged. Returns why it was not made active, or None when it was.

    The log line is written before the pointer: a process stopped between the two leaves the
    line and the old pointer, so the call that activates the run again finds its line already
    there (the last one, of the same two runs) and does not write it twice."""
    active = active_list(directory)
    if active is None or active.run_id != run_id:
        store = RunStore(directory / run_id)
        present = pipeline_terms_settings(book_path), pipeline_recall_settings(book_path)
        if not made_like(store, *present):
            return (
                f"run {run_id} was not made with the preparation's present settings and prompts "
                "(an experiment's run is never made the active list)"
            )
        step_characters = store.run()["settings"]["step_characters"]
        if step_characters != DEFAULT_STEP_CHARACTERS:  # the preparation could not extend it
            return (
                f"run {run_id} was made with steps of {step_characters} characters, not the "
                f"preparation's {DEFAULT_STEP_CHARACTERS}"
            )
        old_run, reason = None, "the book's first accepted list"
        if active is not None:
            old_run, reason = active.run_id, list_of_another_text(book_path, directory)
            if reason is None and through < active.through_chapter:
                return (
                    f"the active list, run {old_run}, reaches chapter {active.through_chapter} "
                    f"and run {run_id} is accepted through chapter {through} so far"
                )
            reason = reason or (
                f"the new run, made with the present settings and prompt, is accepted through "
                f"chapter {through}; the old one reached chapter {active.through_chapter}"
            )
        logged = replacements(directory)
        if not logged or (logged[-1]["old_run"], logged[-1]["new_run"]) != (old_run, run_id):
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
