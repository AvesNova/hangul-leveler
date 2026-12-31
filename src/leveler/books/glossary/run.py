"""The terms pass over a book (docs/glossary.md section 3.1).

For each step in reading order, one call: the running list and the passage go in, the new and
changed terms come out. A reply that is cut off, does not parse or fails (after the retries of
`calls.py`) gets one more try. If the whole step still fails, it is cut in two (`step_pieces`, at
block boundaries, about half its characters each) and each part is asked in order with the same
two tries; the list sent with a part holds what the parts before it were accepted (a copy: the
caller's list is not changed). A step that still fails stops the run: its record is written with
status `failed`, nothing accepted (a step is taken whole or not at all), `failure` saying why,
and `run_terms_pass` raises `StepFailed`, so intake never goes on with a silent hole. The record of
a step holds every request and reply whole, in `attempts`, whose `kind` is `first` and `retry`
for the whole step, then `part 1 of 2` and `part 1 of 2 retry`, and so on. `parts` is the number
of parts asked; the key is absent when the step was not cut.

A step counts as done only when it has a record with status `ok`, so `--resume` asks a failed step
again (its failed record stays in `steps.jsonl`, with its attempts and their cost). A run in
which a failed step is followed by records of later steps (made before this rule) cannot be
continued.

A run is one text of a book cut into steps of one size: that is its identity, and a run of
another text or step size cannot be continued. The model, its role settings and the prompt are
not part of it. A book's list is made over weeks, a chapter at a time, and the settings change
meanwhile; a run then goes on with the new ones, every step record names the model, settings,
prompt version and prompt hash it was made with, and earlier steps stay as made. `run.json`
keeps the settings the run was started with.

`steps` limits the run to a range of steps and `through_chapter` stops it after a chapter, so
production can run chapter by chapter; the same run continues where it stopped.
`max_cost` stops the run before every call that could pass it; a step stopped in the middle is
recorded as failed with its paid attempts and asked again on resume.

The outcome says through which chapter every step now has a successful record
(`listed_through_chapter`). Judging a run through that chapter and making it the book's active
list is `listing.py`'s job, after the recall check.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from leveler.books.annotation.steps import (
    DEFAULT_STEP_CHARACTERS,
    Step,
    book_steps,
    last_chapter,
    listed_through_chapter,
    step_pieces,
)
from leveler.books.glossary.attempts import ask
from leveler.books.glossary.calls import Budget, CostCeilingReached, Prices
from leveler.books.glossary.occurrences import terms_in_step
from leveler.books.glossary.prompt import PROMPT_VERSION, SYSTEM_PROMPT, user_message
from leveler.books.glossary.recall_prompt import RECALL_PROMPT_VERSION, RECALL_SYSTEM_PROMPT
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
    run_identity_differences,
    sha256_text,
)
from leveler.books.glossary.terms import Proposal, TermList
from leveler.preparation.ledger import Booking
from leveler.rewrite.paid import CallLog
from leveler.rewrite.providers import Provider
from leveler.text.names import normalise
from leveler.text.resolver import Resolver

ATTEMPTS_PER_STEP = 2  # the first call and one retry
TERMS_ROLE = "terms"  # the role of the terms pass's calls in the call log and the ledger


class ResumeRefused(RuntimeError):
    """The run to continue was made from another text of the book or with another step size, or
    went on past a failed step."""


class StepFailed(RuntimeError):
    """A step failed whole and in parts; the run is stopped (its record is in `steps.jsonl`)."""


class StepStopped(CostCeilingReached):
    """The cost ceiling was reached in the middle of a step; `record` holds its paid attempts."""

    def __init__(self, message: str, record: dict):
        super().__init__(message)
        self.record = record


@dataclass
class RunRequest:
    book_path: Path
    model: str
    settings: dict = field(default_factory=dict)  # the role settings; stored with every step
    params: dict = field(default_factory=dict)  # per-call settings of the provider
    step_characters: int = DEFAULT_STEP_CHARACTERS
    prices: Prices = field(default_factory=Prices)  # for calls with no billed cost
    max_cost: float | None = None
    steps: tuple[int, int] | None = None  # first and last step number to run
    through_chapter: int | None = None  # stop after this chapter (0-based, as in the reader)
    resume: str | None = None  # run id to continue
    directory: Path | None = None  # default: glossary/ next to the book
    booking: Booking | None = None  # the ledger the calls are booked in; None: not booked


@dataclass
class RunOutcome:
    run_id: str
    steps_done: int = 0  # recorded in this call
    stopped: str | None = None  # why the run stopped early (cost ceiling)
    spent: float = 0.0  # US dollars, in this call
    # the last chapter (0-based) through which every step has a successful record; -1: none
    listed_through_chapter: int = -1
    last_chapter: int = 0  # of the book

    @property
    def covers_book(self) -> bool:
        """Every step of the book has a successful record."""
        return self.listed_through_chapter == self.last_chapter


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


def _ask_until_ok(
    kinds: tuple[str, str],
    user: str,
    attempts: list[dict],
    provider: Provider,
    budget: Budget,
    prices: Prices,
    params: dict | None,
    log: CallLog,
    label: str,
) -> dict | None:
    """Up to `ATTEMPTS_PER_STEP` attempts (their `kinds`), appended to `attempts`; the
    successful one (its parsed proposals under `parsed`), or None when every attempt failed.
    Each attempt's call is logged under `label` as soon as it returns (`attempts.ask`)."""
    for number in range(ATTEMPTS_PER_STEP):
        attempt = ask(
            kinds[number],
            SYSTEM_PROMPT,
            user,
            provider,
            budget,
            prices,
            parse_reply,
            params,
            log=log,
            label=label,
            role=TERMS_ROLE,
        )
        attempts.append(attempt)
        if attempt["status"] == "ok":
            return attempt
    return None


def last_reason(attempts: list[dict]) -> str:
    """Why the last of `attempts` failed, in a few words."""
    last = attempts[-1]
    return f"{last['status']}: {last.get('problem') or last.get('error') or ''}".rstrip(": ")


def run_step(
    step: Step,
    terms: TermList,
    base: Resolver,
    provider: Provider,
    budget: Budget,
    prices: Prices,
    params: dict | None,
    log: CallLog,
) -> dict:
    """The record of one step: its attempts and what was accepted and dropped, or status
    `failed` with `failure` when the whole step and its halves all failed. `params` are the
    per-call settings of the provider; `terms` is not changed. Raises CostCeilingReached before
    the first call when the ceiling could be passed, and StepStopped (with the record) when it
    could be passed before a later call of the step."""
    budget.check()
    attempts: list[dict] = []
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
    asking = (attempts, provider, budget, prices, params, log, f"step-{step.number}")
    try:
        record.update(_ask_step(step, terms, base, asking))
    except CostCeilingReached as stop:
        record["failure"] = f"stopped by the cost ceiling: {stop}"
        for attempt in attempts:
            attempt.pop("parsed", None)
        raise StepStopped(str(stop), {**record, "attempts": attempts}) from None
    for attempt in attempts:
        attempt.pop("parsed", None)
    return {**record, "attempts": attempts}


def _ask_step(step: Step, terms: TermList, base: Resolver, asking: tuple) -> dict:
    """The record fields from the whole step's attempts, else from its parts' (see run_step)."""
    attempts = asking[0]
    attempt = _ask_until_ok(("first", "retry"), user_message(terms, step.text), *asking)
    if attempt is not None:
        return _accepted(step, terms, base, attempt)
    parts = step_pieces(step, -(-step.characters // 2))
    if len(parts) < 2:
        return {"failure": f"the whole step failed twice ({last_reason(attempts)}), one block"}
    working = TermList.from_json(terms.to_json())  # the list as the parts before the next left it
    fields: dict = {"status": "ok", "parts": len(parts), "accepted": [], "problems": []}
    warnings: Counter = Counter()
    for index, part in enumerate(parts, start=1):
        asking[2].check()
        kind = f"part {index} of {len(parts)}"
        first_of_part = len(attempts)
        attempt = _ask_until_ok((kind, f"{kind} retry"), user_message(working, part.text), *asking)
        if attempt is None:
            reason = last_reason(attempts[first_of_part:])
            return {"parts": len(parts), "failure": f"{kind} failed twice ({reason})"}
        found = _accepted(part, working, base, attempt)
        working.fold(
            [Proposal.from_json(item) for item in found["accepted"]], step.number, step.chapter
        )
        fields["accepted"] += found["accepted"]
        fields["problems"] += found["problems"]
        warnings.update(found["warnings"])
    return {**fields, "warnings": dict(warnings)}


def _accepted(step: Step, listed: TermList, base: Resolver, attempt: dict) -> dict:
    """The record fields of a successful attempt: what was accepted, dropped and warned about."""
    proposals = attempt.pop("parsed")
    found = terms_in_step(step, base, new_terms(proposals))
    checked = check_proposals(proposals, listed, found)
    return {
        "status": "ok",
        "accepted": [proposal.to_json() for proposal in checked.accepted],
        "problems": checked.problems,
        "warnings": checked.warnings,
    }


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
    differences = run_identity_differences(store.run(), run)
    if differences:
        raise ResumeRefused(
            f"{request.resume} was made with another {' and '.join(differences)}: a new run is "
            "needed"
        )
    return store


def _made_so(made: dict, settings: dict, prompt_version: str, prompt: str) -> bool:
    """Whether what `made` describes (a run.json or a record) was made with these role settings
    and this prompt. The records of the oldest runs do not name their settings: not made so."""
    named = {k: v for k, v in made.get("settings", {}).items() if k != "step_characters"}
    return (
        named == settings
        and made.get("prompt_version") == prompt_version
        and made.get("system_prompt_sha256") == sha256_text(prompt)
    )


def made_like_present(made: dict, settings: dict) -> bool:
    """Whether what `made` describes (a run.json or a step record) was made with the terms
    role's settings `settings` and the present terms prompt."""
    return _made_so(made, settings, PROMPT_VERSION, SYSTEM_PROMPT)


def made_like(store: RunStore, settings: dict, recall_settings: dict) -> bool:
    """Whether run `store` was started, and every step and recall batch of it made, with the
    role settings `settings` (terms) and `recall_settings` and the present prompts: a run that
    calls with these settings could have made."""
    return all(
        made_like_present(made, settings) for made in (store.run(), *store.records())
    ) and all(
        _made_so(record, recall_settings, RECALL_PROMPT_VERSION, RECALL_SYSTEM_PROMPT)
        for record in store.recall_records()
    )


def made_with(request: RunRequest) -> dict:
    """What a step record says about how it was made, beside its prompt version: the model
    asked, its role settings and the hash of the prompt's text."""
    return {
        "model": request.model,
        "settings": request.settings,
        "system_prompt_sha256": sha256_text(SYSTEM_PROMPT),
    }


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
    progress: Callable[[str], None] = print,
) -> RunOutcome:
    """Run (or continue) the terms pass over the selected steps; see the module docstring."""
    markdown = normalise(request.book_path.read_text(encoding="utf-8"))
    steps = selected_steps(book_steps(markdown, request.step_characters), request)
    directory = request.directory or glossary_dir(request.book_path)
    store = _open_store(request, directory, _run_settings(request, markdown))
    terms = store.replay()
    records = store.records()
    _refuse_a_hole(store, records)
    done = {record["step"] for record in records if record["status"] == "ok"}
    budget = Budget(request.max_cost)
    log = CallLog(store.directory, request.booking)  # every paid reply, as soon as it is in hand
    outcome = RunOutcome(store.run_id)
    failure: str | None = None
    for step in steps:
        if step.number in done:
            continue
        try:
            record = run_step(
                step, terms, base, provider, budget, request.prices, request.params, log
            )
        except StepStopped as stop:
            # its paid attempts are kept; the step is asked again
            store.append({**stop.record, **made_with(request)})
            outcome.stopped = str(stop)
            break
        except CostCeilingReached as stop:
            outcome.stopped = str(stop)
            break
        record = {**record, **made_with(request)}
        store.append(record)
        if record["status"] == "failed":
            failure = f"step {step.number} (chapter {step.chapter}) failed: {record['failure']}"
            break
        terms.fold(
            [Proposal.from_json(item) for item in record["accepted"]], step.number, step.chapter
        )
        store.write_terms(terms)
        outcome.steps_done += 1
        progress(
            f"step {step.number} (chapter {step.chapter}): ok, "
            f"{len(record['accepted'])} items, {len(terms)} terms listed"
            + (f", in {record['parts']} parts" if "parts" in record else "")
        )
    outcome.spent = budget.spent
    if not store.terms_path.exists():
        store.write_terms(terms)
    store.update_run(updated=now(), stopped=failure or outcome.stopped)
    done = {record["step"] for record in store.records() if record["status"] == "ok"}
    outcome.last_chapter = last_chapter(markdown)
    outcome.listed_through_chapter = listed_through_chapter(
        book_steps(markdown, request.step_characters), done, outcome.last_chapter + 1
    )
    store.report_path.write_text(format_report(store) + "\n", encoding="utf-8")
    if failure:
        raise StepFailed(failure)
    return outcome


def hole(records: list[dict]) -> int | None:
    """The first step of a run that failed while later steps were recorded after it (made before
    a failed step stopped the run): the run cannot be continued. None when there is none."""
    ok = {record["step"] for record in records if record["status"] == "ok"}
    failed = [record["step"] for record in records if record["status"] == "failed"]
    return next(
        (
            step
            for step in failed
            if step not in ok and any(record["step"] > step for record in records)
        ),
        None,
    )


def _refuse_a_hole(store: RunStore, records: list[dict]) -> None:
    step = hole(records)
    if step is not None:
        raise ResumeRefused(f"{store.run_id} went on past failed step {step}: a new run is needed")
