"""`leveler books glossary run | report`, registered from `leveler.books.cli`.

The book is a slug in the books directory or the path of any book markdown file; runs are
stored in `glossary/` next to it.

    leveler books glossary run my-book --through-chapter 2   # list chapters 0 to 2
    leveler books glossary run my-book --through-chapter 3   # later: the same run, one more
    leveler books glossary run my-book                       # to the end of the book
    leveler books glossary run my-book --new-run             # a run of its own
    leveler books glossary run my-book --role terms.provider=openrouter --role terms.model=MODEL
    leveler books glossary report my-book                    # the active run

`run` makes or extends a book's term list (`listing.list_book_terms`): the terms pass as far as
asked, the recall check through the last chapter the run covers, then acceptance through that
chapter; an accepted run becomes, or stays, the book's active list through that chapter by the
rule in `listing.py`. It continues the book's run in progress (`listing.run_in_progress`), or the
one `--resume` names; `--new-run` starts another, which replaces the active list once it is
accepted as far, unless it was made with another step size or other settings, of either pass,
than the preparation's. Each
pass takes its model from role settings (`terms`, `recall`; `leveler.rewrite.step_settings`),
changed for one command with `--role ROLE.SETTING=VALUE` (provider, model, effort,
thinking, max_tokens); a run continues with whatever settings a later call has. The ambiguity
questions (name or word, ㄹ-irregular readings) are asked of the retold sections, not of the
book (`leveler rewrite ambiguity`).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from leveler.books.annotation.steps import DEFAULT_STEP_CHARACTERS
from leveler.books.glossary.acceptance import RunNotAccepted, acceptance_line
from leveler.books.glossary.calls import Prices, SpendingStopped
from leveler.books.glossary.listing import RecallModel, list_book_terms, run_in_progress
from leveler.books.glossary.prompt import SCHEMA
from leveler.books.glossary.recall import RecallFailed, RecallOutcome
from leveler.books.glossary.recall_prompt import RECALL_SCHEMA
from leveler.books.glossary.report import format_report
from leveler.books.glossary.run import ResumeRefused, RunRequest, StepFailed
from leveler.books.glossary.store import RunStore, active_run, glossary_dir
from leveler.rewrite.paid import reusing_paid_work
from leveler.rewrite.providers import ProviderError, check_price
from leveler.rewrite.roles import (
    RECALL,
    TERMS,
    call_params,
    provider_for,
    role_argument,
    role_overrides,
    roles_with,
)
from leveler.rewrite.step_settings import (
    holding_step_settings,
    private_repo_of,
    settings_for_book,
)


def _book_path(args: argparse.Namespace) -> Path:
    if args.book.suffix == ".md":
        path = args.book
    else:
        from leveler.books.cli import _books_dir

        path = _books_dir(args) / str(args.book) / "book.md"
    if not path.is_file():
        raise SystemExit(f"{path} does not exist")
    return path


def _booking(book_path: Path):
    """The ledger a book's term-list calls are booked in: that of a book stored in a private
    repository's `books/`, else none (a text given by its path)."""
    from leveler.preparation.ledger import Booking
    from leveler.preparation.parts import TERM_LIST

    private_repo = private_repo_of(book_path)
    if private_repo is None:
        return None
    return Booking(private_repo, book_path.parent.name, TERM_LIST)


def _own_prices(args: argparse.Namespace) -> Prices | None:
    given = (args.price_input, args.price_output)
    if None not in given:
        return Prices(*given)
    if given != (None, None):
        raise SystemExit("give both --price-input and --price-output, or neither")
    return None


def _resolver(args: argparse.Namespace):
    from leveler.app.settings import AppSettings
    from leveler.cli import load_lexicon
    from leveler.text.analyser import READER_MODEL, shared_analyser
    from leveler.text.resolver import Resolver

    settings = AppSettings()
    lexicon = load_lexicon(args.lexicon or settings.lexicon, args.data_dir or settings.data_dir)
    return Resolver(shared_analyser(READER_MODEL), lexicon)


def step_range(text: str) -> tuple[int, int]:
    """`4` or `1-4` as (first, last)."""
    first, _, last = text.partition("-")
    try:
        bounds = (int(first), int(last or first))
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a step range: {text!r} (e.g. 1-4)") from None
    if bounds[0] < 1 or bounds[1] < bounds[0]:
        raise argparse.ArgumentTypeError(f"not a step range: {text!r}")
    return bounds


def _run(args: argparse.Namespace) -> None:
    book_path = _book_path(args)
    # the run is judged at its end by the settings it started with (`listing.activate`)
    with holding_step_settings(private_repo_of(book_path)):
        _list(args, book_path)


def _list(args: argparse.Namespace, book_path: Path) -> None:
    present = settings_for_book(book_path).roles
    roles = roles_with(role_overrides(args.role), {name: present[name] for name in (TERMS, RECALL)})
    prices = _own_prices(args)
    if prices is None:  # before a run is started for them
        for role in roles.values():
            check_price(role.provider, role.model)
    settings = roles[TERMS]
    provider = provider_for(settings)
    recall_provider = provider_for(roles[RECALL])
    recall_model = RecallModel(
        recall_provider.model, asdict(roles[RECALL]), call_params(roles[RECALL], RECALL_SCHEMA)
    )
    resume = args.resume
    if resume is None and not args.new_run:
        resume = run_in_progress(
            book_path, args.step_characters, asdict(settings), asdict(roles[RECALL])
        )
    request = RunRequest(
        book_path=book_path,
        model=provider.model,
        settings=asdict(settings),
        params=call_params(settings, SCHEMA),
        step_characters=args.step_characters,
        prices=prices,
        max_cost=args.max_cost,
        steps=args.steps,
        through_chapter=args.through_chapter,
        resume=resume,
        booking=_booking(book_path),
    )
    resolver = _resolver(args)
    try:
        with reusing_paid_work():  # a run continued after a crash pays for no reply twice
            listing = list_book_terms(request, recall_model, resolver, provider, recall_provider)
    except (ResumeRefused, StepFailed, RecallFailed, RunNotAccepted) as refused:
        raise SystemExit(str(refused)) from None
    except ProviderError as failure:  # not tried again here: run the command again to go on
        raise SystemExit(
            f"a request failed ({failure.kind}): {failure}. The run goes on where it stopped "
            "when the command is run again, every reply paid for reused; the preparation "
            "(`leveler prepare`) tries again by itself."
        ) from failure
    outcome = listing.terms
    print(f"run {outcome.run_id}: {outcome.steps_done} steps recorded")
    if outcome.stopped:
        raise SpendingStopped(outcome.stopped)
    if listing.recall is not None:
        print(_recall_line(listing.recall))
        if listing.recall.stopped:
            raise SpendingStopped(listing.recall.stopped)
    if listing.acceptance is None:
        print("not judged or activated: the run covers no whole chapter from the book's start")
        return
    print(acceptance_line(listing.acceptance))
    if listing.activated:
        through = listing.acceptance["through_chapter"]
        print(f"the book's active list, usable through chapter {through}")
    else:
        print(f"not the book's active list: {listing.not_activated}")


def _recall_line(outcome: RecallOutcome) -> str:
    return (
        f"recall check of run {outcome.run_id} through chapter {outcome.through_chapter}: "
        f"{outcome.rounds} rounds, "
        f"{outcome.forms_judged} forms judged, {outcome.terms_added} terms added"
    )


def _store(args: argparse.Namespace) -> RunStore:
    directory = glossary_dir(_book_path(args))
    run_id = getattr(args, "run", None) or active_run(directory)
    if run_id is None:
        raise SystemExit(f"no --run given and no active run in {directory}")
    store = RunStore(directory / run_id)
    if not store.exists():
        raise SystemExit(f"no run at {store.directory}")
    return store


def _report(args: argparse.Namespace) -> None:
    print(format_report(_store(args)))


def _book_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("book", type=Path, help="A book slug, or the path of a book markdown file")
    parser.add_argument("--books-dir", type=Path, help="Default: the private checkout's books/")


def add_parser(books_sub) -> None:
    from leveler.books.cli import lexicon_options

    glossary = books_sub.add_parser(
        "glossary", help="A book's glossary of names and invented terms (terms pass)"
    )
    sub = glossary.add_subparsers(dest="glossary_command", required=True, metavar="<action>")

    p = sub.add_parser("run", help="Make a book's term list, or extend it by chapters")
    _book_options(p)
    # and recall.SETTING, for the recall check that follows
    role_argument(p, "terms")
    p.add_argument("--step-characters", type=int, default=DEFAULT_STEP_CHARACTERS)
    p.add_argument("--steps", type=step_range, help="Only these steps, e.g. 1-4")
    p.add_argument(
        "--through-chapter",
        type=int,
        help="List chapters 0 to this one (0-based, as in the reader's URL); default: the "
        "whole book",
    )
    which = p.add_mutually_exclusive_group()
    which.add_argument(
        "--resume",
        metavar="RUN",
        help="Run id to continue (default: the run in progress of the book's present text)",
    )
    which.add_argument(
        "--new-run",
        action="store_true",
        help="Start a run of its own; one made with other --role settings "
        "(terms or recall) or another step size is never made the active list",
    )
    p.add_argument("--max-cost", type=float, help="Hard stop in US dollars")
    p.add_argument(
        "--price-input",
        type=float,
        help="$ per million input tokens, of a model with no listed price",
    )
    p.add_argument("--price-output", type=float, help="$ per million output tokens")
    lexicon_options(p)
    p.set_defaults(handler=_run)

    p = sub.add_parser("report", help="The report of a run (default: the active run)")
    _book_options(p)
    p.add_argument("--run", help="Run id")
    p.set_defaults(handler=_report)
