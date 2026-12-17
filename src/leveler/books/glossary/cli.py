"""`leveler books glossary run | ambiguity | words | report | activate`, registered from
`leveler.books.cli`.

The book is a slug in the books directory or the path of any book markdown file; runs are
stored in `glossary/` next to it.

    leveler books glossary run my-book --model deepseek/deepseek-v4.1-flash --reasoning-effort low
    leveler books glossary run my-book --model ... --through-chapter 2   # chapters 0 to 2 only
    leveler books glossary run my-book --model ... --resume RUN_ID       # continue it
    leveler books glossary ambiguity my-book --model ... --steps 1-4      # the ambiguity pass alone

`run` runs the ambiguity pass after the terms pass (name or word, ㄹ-irregular readings) over
the steps listed so far, unless `--no-ambiguity`.
    leveler books glossary words my-book --model ... --steps 1-4          # the words pass
    leveler books glossary report my-book                                # the active run
"""

from __future__ import annotations

import argparse
from pathlib import Path

from leveler.books.annotation.steps import DEFAULT_STEP_CHARACTERS
from leveler.books.glossary.ambiguity_prompt import AMBIGUITY_RESPONSE_FORMAT
from leveler.books.glossary.ambiguity_run import (
    AmbiguityRequest,
    run_ambiguity_pass,
    steps_with_terms,
)
from leveler.books.glossary.calls import Prices
from leveler.books.glossary.prompt import RESPONSE_FORMAT
from leveler.books.glossary.report import format_report
from leveler.books.glossary.run import ResumeRefused, RunRequest, run_terms_pass
from leveler.books.glossary.store import RunStore, active_run, glossary_dir, set_active
from leveler.books.glossary.words_prompt import WORDS_RESPONSE_FORMAT
from leveler.books.glossary.words_run import DEFAULT_CONCURRENCY, WordsRequest, run_words_pass
from leveler.rewrite.providers import make_provider

# Precisions (as hosts state them) the terms pass is routed to; measured in docs/glossary.md
# section 5. Other OpenRouter callers route to any precision unless told otherwise.
DEFAULT_QUANTIZATIONS = ["fp8"]
# A words-pass reply lists a few items per piece: about 1,000 tokens when nothing goes wrong.
WORDS_MAX_OUTPUT_TOKENS = 4_000
# An ambiguity batch thinks a little per item (100–200 tokens in the trial): room for a long one.
AMBIGUITY_MAX_OUTPUT_TOKENS = 16_000

REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high")
PROVIDER_CHOICES = ("openrouter", "fake")
ANY_PRECISION = "any"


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


def _list(text: str) -> list[str]:
    return [item for item in text.split(",") if item]


def _quantizations(text: str | None) -> list[str]:
    """The precisions to route to: the default, or those given (`any`: no restriction)."""
    if text is None:
        return list(DEFAULT_QUANTIZATIONS)
    return [] if text == ANY_PRECISION else _list(text)


def _run(args: argparse.Namespace) -> None:
    if args.provider != "fake" and not args.model:
        raise SystemExit("--model is required")
    book_path = _book_path(args)
    quantizations = _quantizations(args.quantizations)
    # reasoning models ignore temperature; without reasoning it is fixed at 0
    reasoning = args.reasoning_effort not in (None, "none")
    temperature = None if reasoning else 0.0
    provider = make_provider(
        args.provider,
        args.model,
        max_tokens=args.max_output_tokens,
        temperature=temperature,
        # sent even when "none": without it the model thinks at its default effort
        effort=args.reasoning_effort,
        response_format=RESPONSE_FORMAT,
        ignore=args.ignore,
        quantizations=quantizations,
        fake_script=args.fake_script,
    )
    request = RunRequest(
        book_path=book_path,
        model=provider.model,
        settings={
            "provider": args.provider,
            "reasoning_effort": args.reasoning_effort,
            "temperature": temperature,
            "max_output_tokens": args.max_output_tokens,
            "quantizations": quantizations,
            "ignore": args.ignore or [],
        },
        step_characters=args.step_characters,
        prices=Prices(args.price_input or 0.0, args.price_output or 0.0),
        max_cost=args.max_cost,
        steps=args.steps,
        through_chapter=args.through_chapter,
        resume=args.resume,
        activate=args.activate,
    )
    resolver = _resolver(args)
    try:
        outcome = run_terms_pass(request, resolver, provider)
    except ResumeRefused as refused:
        raise SystemExit(str(refused)) from None
    print(
        f"run {outcome.run_id}: {outcome.steps_done} steps recorded, "
        f"{len(outcome.failed_steps)} failed {outcome.failed_steps or ''}".rstrip()
    )
    if outcome.stopped:
        raise SystemExit(f"stopped: {outcome.stopped}")
    if args.ambiguity:
        # the name-or-word questions of the steps listed so far, as part of every run
        store = RunStore(glossary_dir(book_path) / outcome.run_id)
        steps = steps_with_terms(store)
        left = None if args.max_cost is None else args.max_cost - outcome.spent
        if steps is not None:
            _run_ambiguity(args, book_path, outcome.run_id, steps, left, resolver)


def _words(args: argparse.Namespace) -> None:
    if args.provider != "fake" and not args.model:
        raise SystemExit("--model is required")
    quantizations = _quantizations(args.quantizations)
    reasoning = args.reasoning_effort != "none"
    temperature = None if reasoning else 0.0
    provider = make_provider(
        args.provider,
        args.model,
        max_tokens=args.max_output_tokens,
        temperature=temperature,
        # sent even when "none": without it the model thinks at its default effort
        effort=args.reasoning_effort,
        response_format=WORDS_RESPONSE_FORMAT,
        ignore=args.ignore,
        quantizations=quantizations,
        fake_script=args.fake_script,
    )
    request = WordsRequest(
        book_path=_book_path(args),
        model=provider.model,
        settings={
            "provider": args.provider,
            "reasoning_effort": args.reasoning_effort,
            "temperature": temperature,
            "max_output_tokens": args.max_output_tokens,
            "quantizations": quantizations,
            "ignore": args.ignore or [],
        },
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


def _ambiguity(args: argparse.Namespace) -> None:
    _run_ambiguity(args, _book_path(args), args.run, args.steps, args.max_cost, _resolver(args))


def _run_ambiguity(
    args: argparse.Namespace,
    book_path: Path,
    run: str | None,
    steps: tuple[int, int] | None,
    max_cost: float | None,
    resolver,
) -> None:
    """The ambiguity pass over `steps` of run `run`, with the provider options of `args` (of
    `ambiguity`, or of `run` that chains it: its own reasoning effort and output limit)."""
    if args.provider != "fake" and not args.model:
        raise SystemExit("--model is required")
    quantizations = _quantizations(args.quantizations)
    effort = args.ambiguity_reasoning_effort
    max_output_tokens = args.ambiguity_max_output_tokens
    temperature = None if effort != "none" else 0.0
    provider = make_provider(
        args.provider,
        args.model,
        max_tokens=max_output_tokens,
        temperature=temperature,
        effort=effort,
        response_format=AMBIGUITY_RESPONSE_FORMAT,
        ignore=args.ignore,
        quantizations=quantizations,
        fake_script=args.fake_script,
    )
    request = AmbiguityRequest(
        book_path=book_path,
        model=provider.model,
        settings={
            "provider": args.provider,
            "reasoning_effort": effort,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
            "quantizations": quantizations,
            "ignore": args.ignore or [],
        },
        concurrency=args.concurrency,
        prices=Prices(args.price_input or 0.0, args.price_output or 0.0),
        max_cost=max_cost,
        steps=steps,
        run=run,
    )
    try:
        outcome = run_ambiguity_pass(request, resolver, provider)
    except ResumeRefused as refused:
        raise SystemExit(str(refused)) from None
    print(
        f"ambiguity pass of run {outcome.run_id}: {outcome.batches_done} batches recorded, "
        f"{len(outcome.failed_batches)} failed {outcome.failed_batches or ''}".rstrip()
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


def _activate(args: argparse.Namespace) -> None:
    store = _store(args)
    set_active(store.directory.parent, store.run_id)
    print(f"active run: {store.run_id}")


def _book_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("book", type=Path, help="A book slug, or the path of a book markdown file")
    parser.add_argument("--books-dir", type=Path, help="Default: the private checkout's books/")


def _ambiguity_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ambiguity-reasoning-effort", choices=REASONING_EFFORTS, default="low")
    parser.add_argument(
        "--ambiguity-max-output-tokens",
        type=int,
        default=AMBIGUITY_MAX_OUTPUT_TOKENS,
        help="Reply plus reasoning, per ambiguity batch",
    )


def add_parser(books_sub) -> None:
    from leveler.books.cli import _report_options

    glossary = books_sub.add_parser(
        "glossary", help="A book's glossary of names and invented terms (terms pass)"
    )
    sub = glossary.add_subparsers(dest="glossary_command", required=True, metavar="<action>")

    p = sub.add_parser("run", help="Run the terms pass over a book, or continue a run")
    _book_options(p)
    p.add_argument("--provider", choices=PROVIDER_CHOICES, default="openrouter")
    p.add_argument("--model", help="A pinned model id (e.g. an OpenRouter id with a snapshot)")
    p.add_argument("--reasoning-effort", choices=REASONING_EFFORTS)
    p.add_argument("--max-output-tokens", type=int, default=16_000, help="Reply plus reasoning")
    p.add_argument(
        "--quantizations",
        help=f"Hosts' stated precisions to use, comma-separated, or {ANY_PRECISION!r} "
        f"(default: {','.join(DEFAULT_QUANTIZATIONS)})",
    )
    p.add_argument("--ignore", type=_list, help="OpenRouter hosts to avoid, comma-separated")
    p.add_argument("--step-characters", type=int, default=DEFAULT_STEP_CHARACTERS)
    p.add_argument("--steps", type=step_range, help="Only these steps, e.g. 1-4")
    p.add_argument(
        "--through-chapter",
        type=int,
        help="Stop after this chapter (0-based, as in the reader's URL)",
    )
    p.add_argument("--resume", metavar="RUN", help="Run id to continue")
    p.add_argument(
        "--activate",
        action="store_true",
        help="Make this run the book's active run (the first run of a book always is)",
    )
    p.add_argument("--max-cost", type=float, help="Hard stop in US dollars")
    p.add_argument("--price-input", type=float, help="$ per million input tokens (no billed cost)")
    p.add_argument("--price-output", type=float, help="$ per million output tokens")
    p.add_argument("--fake-script", help="fake provider: a JSON list of replies")
    p.add_argument(
        "--ambiguity",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Then run the ambiguity pass over the steps listed so far (default), sharing "
        "--max-cost",
    )
    p.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY, help="Parallel calls")
    _ambiguity_options(p)
    _report_options(p)
    p.set_defaults(handler=_run)

    p = sub.add_parser(
        "ambiguity",
        help="Run the ambiguity pass (ㄹ-irregular and homograph questions) on a run",
    )
    _book_options(p)
    p.add_argument("--run", help="Run id whose terms to use (default: the active run)")
    p.add_argument("--provider", choices=PROVIDER_CHOICES, default="openrouter")
    p.add_argument("--model", help="A pinned model id (e.g. an OpenRouter id with a snapshot)")
    _ambiguity_options(p)
    p.add_argument(
        "--quantizations",
        help=f"Hosts' stated precisions to use, comma-separated, or {ANY_PRECISION!r} "
        f"(default: {','.join(DEFAULT_QUANTIZATIONS)})",
    )
    p.add_argument("--ignore", type=_list, help="OpenRouter hosts to avoid, comma-separated")
    p.add_argument("--steps", type=step_range, help="Only the items of these steps, e.g. 1-4")
    p.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY, help="Parallel calls")
    p.add_argument("--max-cost", type=float, help="Hard stop in US dollars")
    p.add_argument("--price-input", type=float, help="$ per million input tokens (no billed cost)")
    p.add_argument("--price-output", type=float, help="$ per million output tokens")
    p.add_argument("--fake-script", help="fake provider: a JSON list of replies")
    _report_options(p)
    p.set_defaults(handler=_ambiguity)

    p = sub.add_parser("words", help="Run the words pass (reader-view corrections) on a run")
    _book_options(p)
    p.add_argument("--run", help="Run id whose terms to use (default: the active run)")
    p.add_argument("--provider", choices=PROVIDER_CHOICES, default="openrouter")
    p.add_argument("--model", help="A pinned model id (e.g. an OpenRouter id with a snapshot)")
    p.add_argument("--reasoning-effort", choices=REASONING_EFFORTS, default="none")
    p.add_argument(
        "--max-output-tokens",
        type=int,
        default=WORDS_MAX_OUTPUT_TOKENS,
        help="Reply plus reasoning (small: the pass runs without reasoning, so a runaway reply "
        "fails cheaply)",
    )
    p.add_argument(
        "--quantizations",
        help=f"Hosts' stated precisions to use, comma-separated, or {ANY_PRECISION!r} "
        f"(default: {','.join(DEFAULT_QUANTIZATIONS)})",
    )
    p.add_argument("--ignore", type=_list, help="OpenRouter hosts to avoid, comma-separated")
    p.add_argument("--steps", type=step_range, help="Only the pieces of these steps, e.g. 1-4")
    p.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY, help="Parallel calls")
    p.add_argument("--max-cost", type=float, help="Hard stop in US dollars")
    p.add_argument("--price-input", type=float, help="$ per million input tokens (no billed cost)")
    p.add_argument("--price-output", type=float, help="$ per million output tokens")
    p.add_argument("--fake-script", help="fake provider: a JSON list of replies")
    _report_options(p)
    p.set_defaults(handler=_words)

    p = sub.add_parser("report", help="The report of a run (default: the active run)")
    _book_options(p)
    p.add_argument("--run", help="Run id")
    p.set_defaults(handler=_report)

    p = sub.add_parser("activate", help="Make a run the book's active run")
    _book_options(p)
    p.add_argument("--run", required=True, help="Run id")
    p.set_defaults(handler=_activate)
