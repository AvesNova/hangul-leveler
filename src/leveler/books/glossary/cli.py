"""`leveler books glossary`, `glossary-report` and `glossary-compare`. Registered from
`leveler.books.cli`.

The book is a slug in the books directory or the path of any book markdown file; runs are
stored in `glossary/` next to it unless `--glossary-dir` says otherwise.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

from leveler.books.annotation.run import DEFAULT_PARALLEL, Prices
from leveler.books.annotation.steps import DEFAULT_STEP_CHARACTERS
from leveler.books.annotation.store import RunStore, active_run, default_glossary_dir
from leveler.books.glossary.candidates import DEFAULT_RANK_THRESHOLD
from leveler.books.glossary.prompt import OCCURRENCE_VARIANTS, placeholder_reply
from leveler.rewrite.providers import OPENROUTER_BASE_URL, PROVIDERS, FakeProvider, make_provider

KIWI_MODEL_TYPE = "cong-global"  # the reader's analyser, so positions index the same units
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high")


def _book_path(args: argparse.Namespace) -> Path:
    if args.book.suffix == ".md":
        path = args.book
    else:
        from leveler.books.cli import _books_dir

        path = _books_dir(args) / str(args.book) / "book.md"
    if not path.is_file():
        raise SystemExit(f"{path} does not exist")
    return path


def _glossary_dir(args: argparse.Namespace, book_path: Path) -> Path:
    return args.glossary_dir or default_glossary_dir(book_path)


def openrouter_prices(model: str) -> Prices | None:
    """List prices of a model from OpenRouter's public model list (no key, no cost); None
    when it cannot be read. A pinned provider may charge differently: billed costs are
    recorded per call."""
    try:
        with urllib.request.urlopen(f"{OPENROUTER_BASE_URL}/models", timeout=30) as response:
            models = json.loads(response.read().decode("utf-8"))["data"]
    except (OSError, ValueError, KeyError):
        return None
    for listed in models:
        if listed.get("id") == model:
            pricing = listed.get("pricing") or {}
            # prices are US dollars per token, as strings
            return Prices(
                float(pricing.get("prompt", 0)) * 1_000_000,
                float(pricing.get("completion", 0)) * 1_000_000,
            )
    return None


def _resolver(args: argparse.Namespace):
    from kiwipiepy import Kiwi

    from leveler.app.settings import AppSettings
    from leveler.cli import load_lexicon
    from leveler.text.analyser import Analyser
    from leveler.text.resolver import Resolver

    settings = AppSettings()
    lexicon = load_lexicon(args.lexicon or settings.lexicon, args.data_dir or settings.data_dir)
    return Resolver(Analyser(Kiwi(model_type=KIWI_MODEL_TYPE)), lexicon)


def kiwi_settings() -> dict:
    import kiwipiepy

    return {"kiwipiepy": kiwipiepy.__version__, "model_type": KIWI_MODEL_TYPE, "typos": None}


def _prices(args: argparse.Namespace, model: str | None, given: tuple) -> Prices:
    """Prices of a pass: as given, else the model's OpenRouter list prices."""
    if any(price is not None for price in given):
        return Prices(given[0] or 0.0, given[1] or 0.0)
    if args.provider == "openrouter" and model:
        prices = openrouter_prices(model)
        if prices is None and args.max_cost is None and not args.dry_run:
            raise SystemExit(
                f"could not read the price of {model} from OpenRouter: pass the --price "
                "options, or --max-cost"
            )
        return prices or Prices()
    return Prices()


def _provider(args: argparse.Namespace, request, pass_name: str):
    if args.provider == "fake" and not args.fake_script:
        return FakeProvider("fake-placeholder", fn=placeholder_reply)
    return make_provider(
        args.provider,
        request.pass_model(pass_name),
        max_tokens=args.max_output_tokens,
        temperature=request.effective_temperature(pass_name),
        effort=request.pass_reasoning_effort(pass_name),
        seed=args.seed,
        provider_order=args.provider_order,
        json_output=not args.no_json_mode,
        fake_script=args.fake_script,
        base_url=args.base_url,
    )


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


def _glossary(args: argparse.Namespace) -> None:
    from leveler.books.glossary.build import GlossaryBuilder, GlossaryRequest, ResumeRefused
    from leveler.books.glossary.dry_run import estimate_run, format_estimate

    book_path = _book_path(args)
    if bool(args.from_step) != bool(args.base):
        raise SystemExit("--from-step and --base go together")
    if not args.dry_run and not args.model and args.provider != "fake":
        raise SystemExit("--model is required")
    if args.isolated_from and (args.from_step or args.activate):
        raise SystemExit("an isolated run takes no --from-step, --base or --activate")
    if args.batch and args.provider != "openrouter":
        raise SystemExit("--batch uses OpenRouter's batch API: --provider openrouter")
    if args.batch and not (args.isolated_from or args.resume):
        raise SystemExit("--batch is for isolated runs (--isolated-from)")
    request = GlossaryRequest(
        book_path=book_path,
        glossary_dir=_glossary_dir(args, book_path),
        provider=args.provider,
        model=args.model or "fake",
        provider_order=args.provider_order or [],
        reasoning_effort=args.reasoning_effort,
        temperature=args.temperature,
        seed=args.seed,
        max_output_tokens=args.max_output_tokens,
        json_output=not args.no_json_mode,
        occurrences=args.occurrences,
        step_characters=args.step_characters,
        rank_threshold=args.rank_threshold,
        initial_glossary=args.initial_glossary,
        prices=_prices(args, args.model, (args.price_input, args.price_output)),
        words_model=args.words_model,
        words_reasoning_effort=args.words_reasoning_effort,
        words_temperature=args.words_temperature,
        words_prices=(
            _prices(args, args.words_model, (args.words_price_input, args.words_price_output))
            if args.words_model
            or args.words_price_input is not None
            or args.words_price_output is not None
            else None
        ),
        max_cost=args.max_cost,
        from_step=args.from_step,
        base_run=args.base,
        resume_run=args.resume,
        activate=args.activate,
        steps=args.steps,
        isolated_from=args.isolated_from,
        parallel=args.parallel,
        batch=args.batch,
    )
    resolver = _resolver(args)
    providers = (
        None
        if args.dry_run
        else {name: _provider(args, request, name) for name in ("names", "words")}
    )
    builder = GlossaryBuilder(request, resolver, providers, kiwi_settings())
    if args.dry_run:
        estimate = estimate_run(builder.steps, builder.names_task, builder.words_task)
        prices = {
            name: (each.input_per_million, each.output_per_million)
            for name in ("names", "words")
            for each in [request.pass_prices(name)]
        }
        print(format_estimate(estimate, prices if any(sum(prices.values(), ())) else None))
        return
    try:
        builder.build()
    except ResumeRefused as refused:
        raise SystemExit(str(refused)) from None


def _report(args: argparse.Namespace) -> None:
    from leveler.books.glossary.build import format_report

    book_path = _book_path(args)
    glossary_dir = _glossary_dir(args, book_path)
    run_id = args.run or active_run(glossary_dir)
    if run_id is None:
        raise SystemExit(f"no --run given and no active run in {glossary_dir}")
    store = RunStore(glossary_dir / run_id)
    if not store.exists():
        raise SystemExit(f"no run at {store.directory}")
    print(format_report(store))


def _compare(args: argparse.Namespace) -> None:
    from leveler.books.glossary.compare import compare_runs

    print(compare_runs(args.expected, args.runs, args.book, _resolver(args)))


def _adjudicate(args: argparse.Namespace) -> None:
    from leveler.books.glossary.adjudication import make_sheet

    book_path = _book_path(args)
    _, lines = make_sheet(
        _glossary_dir(args, book_path),
        args.base,
        args.references,
        args.candidates or [],
        _resolver(args),
        seed=args.seed,
        checks=args.checks,
        book_path=book_path,
    )
    print("\n".join(lines))


def _adjudication_import(args: argparse.Namespace) -> None:
    from leveler.books.glossary.adjudication import import_sheet

    print("\n".join(import_sheet(args.sheet_dir, args.date)))


def _score(args: argparse.Namespace) -> None:
    from leveler.books.glossary.scoring import score_runs

    book_path = _book_path(args)
    compare = tuple(args.compare) if args.compare else None
    print(
        score_runs(_glossary_dir(args, book_path), args.sheet, args.runs, _resolver(args), compare)
    )


def add_parser(books_sub) -> None:
    from leveler.books.cli import _report_options

    p = books_sub.add_parser(
        "glossary", help="Build a book's glossary of names, invented terms and unusual words"
    )
    p.add_argument("book", type=Path, help="A book slug, or the path of a book markdown file")
    p.add_argument("--books-dir", type=Path, help="Default: the private checkout's books/")
    p.add_argument("--glossary-dir", type=Path, help="Default: glossary/ next to the book")
    p.add_argument("--provider", choices=PROVIDERS, default="openrouter")
    p.add_argument("--model", help="A pinned model id (e.g. an OpenRouter id with a snapshot)")
    p.add_argument(
        "--provider-order",
        type=lambda v: [s for s in v.split(",") if s],
        help="OpenRouter hosts to use, comma-separated; no fallback to others",
    )
    p.add_argument("--base-url", help="openai-compatible endpoint")
    p.add_argument("--reasoning-effort", choices=REASONING_EFFORTS)
    p.add_argument(
        "--temperature",
        type=float,
        help="Default: 0 without reasoning; with reasoning, not sent (the vendor default)",
    )
    p.add_argument("--seed", type=int)
    p.add_argument(
        "--max-output-tokens", type=int, default=16_000, help="Reply plus reasoning tokens per call"
    )
    p.add_argument(
        "--no-json-mode", action="store_true", help="Do not send response_format json_object"
    )
    p.add_argument("--occurrences", choices=OCCURRENCE_VARIANTS, default="markers")
    p.add_argument("--step-characters", type=int, default=DEFAULT_STEP_CHARACTERS)
    p.add_argument("--rank-threshold", type=int, default=DEFAULT_RANK_THRESHOLD)
    p.add_argument(
        "--initial-glossary",
        type=Path,
        help='Start from a glossary file: {"entries": [{"term", "type", ...}]}',
    )
    p.add_argument("--price-input", type=float, help="$ per million input tokens")
    p.add_argument("--price-output", type=float, help="$ per million output tokens")
    p.add_argument("--words-model", help="The words pass's model (default: --model)")
    p.add_argument(
        "--words-reasoning-effort",
        choices=REASONING_EFFORTS,
        help="The words pass's reasoning effort (default: --reasoning-effort)",
    )
    p.add_argument(
        "--words-temperature",
        type=float,
        help="The words pass's temperature (default: --temperature, then the same rule)",
    )
    p.add_argument("--words-price-input", type=float, help="Words pass: $ per million input")
    p.add_argument("--words-price-output", type=float, help="Words pass: $ per million output")
    p.add_argument(
        "--max-cost", type=float, help="Hard stop in US dollars (default: 10x the dry-run estimate)"
    )
    p.add_argument("--dry-run", action="store_true", help="No calls: token and cost estimate")
    p.add_argument("--from-step", type=int, help="Re-run from this step (with --base)")
    p.add_argument("--base", help="Run id whose records before --from-step are reused")
    p.add_argument("--resume", help="Run id to continue")
    p.add_argument("--activate", action="store_true", help="Make the finished run active")
    p.add_argument("--steps", type=step_range, help="Only these steps, e.g. 1-4")
    p.add_argument(
        "--isolated-from",
        metavar="RUN",
        help="An isolated run: every step from this sequential run's state before it",
    )
    p.add_argument(
        "--parallel",
        type=int,
        default=DEFAULT_PARALLEL,
        help=f"Isolated runs: concurrent calls (default {DEFAULT_PARALLEL})",
    )
    p.add_argument(
        "--batch",
        action="store_true",
        help="Isolated runs: each pass's first calls as one OpenRouter batch job",
    )
    p.add_argument("--fake-script", help="fake provider: a JSON list of replies")
    _report_options(p)
    p.set_defaults(handler=_glossary)

    p = books_sub.add_parser("glossary-report", help="The report of a glossary run")
    p.add_argument("book", type=Path, help="A book slug, or the path of a book markdown file")
    p.add_argument("--books-dir", type=Path)
    p.add_argument("--glossary-dir", type=Path, help="Default: glossary/ next to the book")
    p.add_argument("--run", help="Run id (default: the active run)")
    p.set_defaults(handler=_report)

    p = books_sub.add_parser(
        "glossary-compare", help="Compare glossary runs with an expected file (stress test)"
    )
    p.add_argument("expected", type=Path, help="e.g. tests/data/glossary_stress/expected.json")
    p.add_argument("runs", type=Path, nargs="+", help="Run directories")
    p.add_argument("--book", type=Path, help="Default: the book recorded in the first run")
    _report_options(p)
    p.set_defaults(handler=_compare)

    p = books_sub.add_parser(
        "glossary-adjudicate",
        help="Reference agreement and the native speaker's adjudication sheet (section 13.3)",
    )
    p.add_argument("book", type=Path, help="A book slug, or the path of a book markdown file")
    p.add_argument("--books-dir", type=Path)
    p.add_argument("--glossary-dir", type=Path, help="Default: glossary/ next to the book")
    p.add_argument("--base", required=True, help="The base run of the isolated runs")
    p.add_argument("--references", nargs=3, required=True, help="Three isolated reference runs")
    p.add_argument(
        "--candidates", nargs="*", help="Isolated runs whose notes join the quality sample"
    )
    p.add_argument("--seed", type=int, default=1, help="For the 3-0 checks and option order")
    p.add_argument("--checks", type=int, default=30, help="3-0 decisions she checks")
    _report_options(p)
    p.set_defaults(handler=_adjudicate)

    p = books_sub.add_parser(
        "glossary-adjudication-import", help="Store the answers of a filled adjudication sheet"
    )
    p.add_argument("sheet_dir", type=Path, help="The sheet's directory (holding sheet.md)")
    p.add_argument("--date", help="The date she answered (default: today)")
    p.set_defaults(handler=_adjudication_import)

    p = books_sub.add_parser(
        "glossary-score", help="Score isolated runs against the reference labels (section 13.7)"
    )
    p.add_argument("book", type=Path, help="A book slug, or the path of a book markdown file")
    p.add_argument("--books-dir", type=Path)
    p.add_argument("--glossary-dir", type=Path, help="Default: glossary/ next to the book")
    p.add_argument("--sheet", type=Path, required=True, help="The adjudication sheet directory")
    p.add_argument("--runs", nargs="+", required=True, help="Isolated runs to score")
    p.add_argument(
        "--compare",
        nargs=2,
        metavar=("CONFIGURATION", "CONFIGURATION"),
        help="McNemar between two configurations (a unique part of their names)",
    )
    _report_options(p)
    p.set_defaults(handler=_score)
