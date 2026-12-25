"""`leveler books glossary run | words | report`, registered from `leveler.books.cli`.

The book is a slug in the books directory or the path of any book markdown file; runs are
stored in `glossary/` next to it.

    leveler books glossary run my-book --through-chapter 2   # list chapters 0 to 2
    leveler books glossary run my-book --through-chapter 3   # later: the same run, one more
    leveler books glossary run my-book                       # to the end of the book
    leveler books glossary run my-book --new-run             # a run of its own (an experiment)
    leveler books glossary run my-book --role terms.provider=openrouter --role terms.model=MODEL
    leveler books glossary words my-book --steps 1-4         # the words pass
    leveler books glossary report my-book                    # the active run

`run` makes or extends a book's term list (`listing.list_book_terms`): the terms pass as far as
asked, the recall check through the last chapter the run covers, then acceptance through that
chapter; an accepted run becomes, or stays, the book's active list through that chapter by the
rule in `listing.py`. It continues the book's run in progress (`listing.run_in_progress`: the
newest run of the present text), or the one `--resume` names; `--new-run` starts another. Each
pass takes its model from role settings (`terms`, `recall`, `words`; defaults in
`leveler.rewrite.roles`), changed with `--role ROLE.SETTING=VALUE` (provider, model, effort,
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
from leveler.books.glossary.calls import Prices
from leveler.books.glossary.listing import RecallModel, list_book_terms, run_in_progress
from leveler.books.glossary.prompt import SCHEMA
from leveler.books.glossary.recall import RecallFailed, RecallOutcome
from leveler.books.glossary.recall_prompt import RECALL_SCHEMA
from leveler.books.glossary.report import format_report
from leveler.books.glossary.run import ResumeRefused, RunRequest, StepFailed
from leveler.books.glossary.store import RunStore, active_run, glossary_dir
from leveler.books.glossary.words_prompt import WORDS_SCHEMA
from leveler.books.glossary.words_run import DEFAULT_CONCURRENCY, WordsRequest, run_words_pass
from leveler.rewrite.roles import (
    RECALL,
    RECALL_DEFAULT,
    TERMS,
    TERMS_DEFAULT,
    WORDS,
    WORDS_DEFAULT,
    call_params,
    provider_for,
    role_argument,
    role_overrides,
    roles_with,
)

TERMS_DEFAULT_TEXT = "anthropic claude-haiku-5-5, thinking, xhigh effort, 32000 tokens"
RECALL_DEFAULT_TEXT = "anthropic claude-haiku-5-5, thinking, high effort, 16000 tokens"
WORDS_DEFAULT_TEXT = "anthropic claude-haiku-5-5, no thinking, 4000 tokens"


def _book_path(args: argparse.Namespace) -> Path:
    if args.book.suffix == ".md":
        path = args.book
    else:
        from leveler.books.cli import _books_dir

        path = _books_dir(args) / str(args.book) / "book.md"
    if not path.is_file():
        raise SystemExit(f"{path} does not exist")
    return path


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
    roles = roles_with(role_overrides(args.role), {TERMS: TERMS_DEFAULT, RECALL: RECALL_DEFAULT})
    settings = roles[TERMS]
    provider = provider_for(settings)
    recall_provider = provider_for(roles[RECALL])
    recall_model = RecallModel(
        recall_provider.model, asdict(roles[RECALL]), call_params(roles[RECALL], RECALL_SCHEMA)
    )
    resume = args.resume
    if resume is None and not args.new_run:
        resume = run_in_progress(book_path, args.step_characters)
    request = RunRequest(
        book_path=book_path,
        model=provider.model,
        settings=asdict(settings),
        params=call_params(settings, SCHEMA),
        step_characters=args.step_characters,
        prices=Prices(args.price_input or 0.0, args.price_output or 0.0),
        max_cost=args.max_cost,
        steps=args.steps,
        through_chapter=args.through_chapter,
        resume=resume,
    )
    resolver = _resolver(args)
    try:
        listing = list_book_terms(request, recall_model, resolver, provider, recall_provider)
    except (ResumeRefused, StepFailed, RecallFailed, RunNotAccepted) as refused:
        raise SystemExit(str(refused)) from None
    outcome = listing.terms
    print(f"run {outcome.run_id}: {outcome.steps_done} steps recorded")
    if outcome.stopped:
        raise SystemExit(f"stopped: {outcome.stopped}")
    if listing.recall is not None:
        print(_recall_line(listing.recall))
        if listing.recall.stopped:
            raise SystemExit(f"stopped: {listing.recall.stopped}")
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


def _words(args: argparse.Namespace) -> None:
    roles = roles_with(role_overrides(args.role), {WORDS: WORDS_DEFAULT})
    settings = roles[WORDS]
    provider = provider_for(settings)
    request = WordsRequest(
        book_path=_book_path(args),
        model=provider.model,
        settings=asdict(settings),
        params=call_params(settings, WORDS_SCHEMA),
        concurrency=args.concurrency,
        prices=Prices(args.price_input or 0.0, args.price_output or 0.0),
        max_cost=args.max_cost,
        steps=args.steps,
        run=args.run,
    )
    try:
        outcome = run_words_pass(request, _resolver(args), provider)
    except ResumeRefused as refused:
        raise SystemExit(str(refused)) from None
    print(
        f"run {outcome.run_id}: {outcome.pieces_done} pieces recorded, "
        f"{len(outcome.failed_pieces)} failed {outcome.failed_pieces or ''}".rstrip()
    )
    if outcome.stopped:
        raise SystemExit(f"stopped: {outcome.stopped}")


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
    from leveler.books.cli import _report_options

    glossary = books_sub.add_parser(
        "glossary", help="A book's glossary of names and invented terms (terms pass)"
    )
    sub = glossary.add_subparsers(dest="glossary_command", required=True, metavar="<action>")

    p = sub.add_parser("run", help="Make a book's term list, or extend it by chapters")
    _book_options(p)
    # and recall.SETTING, for the recall check that follows
    role_argument(p, "terms", TERMS_DEFAULT_TEXT)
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
        help="Run id to continue (default: the newest run of the book's present text)",
    )
    which.add_argument(
        "--new-run", action="store_true", help="Start a run of its own, for an experiment"
    )
    p.add_argument("--max-cost", type=float, help="Hard stop in US dollars")
    p.add_argument("--price-input", type=float, help="$ per million input tokens (no billed cost)")
    p.add_argument("--price-output", type=float, help="$ per million output tokens")
    _report_options(p)
    p.set_defaults(handler=_run)

    p = sub.add_parser("words", help="Run the words pass (reader-view corrections) on a run")
    _book_options(p)
    p.add_argument("--run", help="Run id whose terms to use (default: the active run)")
    role_argument(p, "words", WORDS_DEFAULT_TEXT)
    p.add_argument("--steps", type=step_range, help="Only the pieces of these steps, e.g. 1-4")
    p.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY, help="Parallel calls")
    p.add_argument("--max-cost", type=float, help="Hard stop in US dollars")
    p.add_argument("--price-input", type=float, help="$ per million input tokens (no billed cost)")
    p.add_argument("--price-output", type=float, help="$ per million output tokens")
    _report_options(p)
    p.set_defaults(handler=_words)

    p = sub.add_parser("report", help="The report of a run (default: the active run)")
    _book_options(p)
    p.add_argument("--run", help="Run id")
    p.set_defaults(handler=_report)
