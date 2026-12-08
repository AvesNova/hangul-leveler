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

from leveler.books.annotation.run import Prices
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


def _prices(args: argparse.Namespace) -> Prices:
    if args.price_input is not None or args.price_output is not None:
        return Prices(args.price_input or 0.0, args.price_output or 0.0)
    if args.provider == "openrouter" and args.model:
        prices = openrouter_prices(args.model)
        if prices is None and args.max_cost is None and not args.dry_run:
            raise SystemExit(
                "could not read the model's price from OpenRouter: pass --price-input and "
                "--price-output, or --max-cost"
            )
        return prices or Prices()
    return Prices()


def _provider(args: argparse.Namespace):
    if args.provider == "fake" and not args.fake_script:
        return FakeProvider("fake-placeholder", fn=placeholder_reply)
    return make_provider(
        args.provider,
        args.model,
        max_tokens=args.max_output_tokens,
        temperature=args.temperature,
        effort=args.reasoning_effort,
        seed=args.seed,
        provider_order=args.provider_order,
        json_output=not args.no_json_mode,
        fake_script=args.fake_script,
        base_url=args.base_url,
    )


def _glossary(args: argparse.Namespace) -> None:
    from leveler.books.glossary.build import GlossaryBuilder, GlossaryRequest, ResumeRefused
    from leveler.books.glossary.dry_run import estimate_run, format_estimate

    book_path = _book_path(args)
    if bool(args.from_step) != bool(args.base):
        raise SystemExit("--from-step and --base go together")
    if not args.dry_run and not args.model and args.provider != "fake":
        raise SystemExit("--model is required")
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
        prices=_prices(args),
        max_cost=args.max_cost,
        from_step=args.from_step,
        base_run=args.base,
        resume_run=args.resume,
        activate=args.activate,
    )
    resolver = _resolver(args)
    provider = None if args.dry_run else _provider(args)
    builder = GlossaryBuilder(request, resolver, provider, kiwi_settings())
    if args.dry_run:
        estimate = estimate_run(builder.steps, builder.task)
        prices = request.prices
        shown = (
            (prices.input_per_million, prices.output_per_million)
            if any((prices.input_per_million, prices.output_per_million))
            else None
        )
        print(format_estimate(estimate, shown))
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
    p.add_argument(
        "--max-cost", type=float, help="Hard stop in US dollars (default: 10x the dry-run estimate)"
    )
    p.add_argument("--dry-run", action="store_true", help="No calls: token and cost estimate")
    p.add_argument("--from-step", type=int, help="Re-run from this step (with --base)")
    p.add_argument("--base", help="Run id whose records before --from-step are reused")
    p.add_argument("--resume", help="Run id to continue")
    p.add_argument("--activate", action="store_true", help="Make the finished run active")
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
