"""`leveler learner check`. Registered from leveler.cli via `add_parser`."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from leveler.learner.current import DEFAULT_CACHE_DIR, DEFAULT_FACTS
from leveler.learner.observations import observation_log_path
from leveler.paths import DATA_DIR


def _check(args: argparse.Namespace) -> None:
    from leveler import cli as base
    from leveler.learner.check_report import format_report, run_checks
    from leveler.learner.features import WordFeatureSource
    from leveler.learner.observations import read_observations

    lexicon = base.load_lexicon(args.lexicon)
    source = WordFeatureSource(lexicon, json.loads(args.facts.read_text(encoding="utf-8")))
    results = run_checks(
        read_observations(args.observations), source, args.bootstrap, args.jobs, args.seed
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(format_report(results), encoding="utf-8")
    print(f"report written to {args.report}")


def _chronological_check(args: argparse.Namespace) -> None:
    from leveler.app.reader import Reader, revision
    from leveler.app.settings import AppSettings
    from leveler.learner.chronological_check import compare, format_report
    from leveler.learner.event_replay import occasions
    from leveler.learner.features import WordFeatureSource
    from leveler.learner.observations import read_log

    if args.cutoff.utcoffset() is None:
        raise SystemExit("--cutoff must include a UTC offset")
    reader = Reader(
        AppSettings(
            private_repo=args.private_repo,
            observations=args.observations,
            lexicon=args.lexicon,
            facts=args.facts,
        )
    )
    facts = json.loads(args.facts.read_text(encoding="utf-8")) if args.facts.exists() else {}
    source = WordFeatureSource(reader.lexicon(revision(args.lexicon)), facts)
    reading = reader.measurements(args.book)
    # Use the answers recorded at the time. Later corrections cannot enter earlier histories.
    quizzes = read_log(args.observations, apply_corrections=False).observations
    try:
        scores = compare(occasions(reading, quizzes), args.cutoff, source)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    report = format_report(scores, args.cutoff, reading, quizzes)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8")
    print(f"report written to {args.report}")


def _page_forecast(args: argparse.Namespace) -> None:
    from leveler.app.reader import Reader, revision
    from leveler.app.settings import AppSettings
    from leveler.learner.features import WordFeatureSource
    from leveler.learner.observations import read_log
    from leveler.learner.page_forecast import forecast_pages
    from leveler.learner.page_forecast_report import format_page_report
    from leveler.learner.reading_events import read_reading_events

    reader = Reader(
        AppSettings(
            private_repo=args.private_repo,
            observations=args.observations,
            lexicon=args.lexicon,
            facts=args.facts,
        )
    )
    facts = json.loads(args.facts.read_text(encoding="utf-8")) if args.facts.exists() else {}
    source = WordFeatureSource(reader.lexicon(revision(args.lexicon)), facts)
    events = read_reading_events(reader.reading_log.path)
    if not any(event.book == args.book for event in events):
        raise SystemExit(f"no reading events for {args.book}")
    # Use the answers recorded at the time. Later corrections cannot enter earlier forecasts.
    quizzes = read_log(args.observations, apply_corrections=False).observations
    pages = forecast_pages(events, quizzes, reader.resolve_page_in_book, source, args.book)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(format_page_report(pages, args.book), encoding="utf-8")
    print(f"report written to {args.report}")


def _chapter_eojeol(books_dir: Path, books: set[str]) -> dict[tuple[str, int], int]:
    """(book, chapter) -> eojeol of the chapter's scored text, as the reader splits the book."""
    from leveler.books.blocks import split_blocks, split_chapters

    lengths = {}
    for book in books:
        path = books_dir / book / "book.md"
        if not path.is_file():
            continue
        chapters = split_chapters(path.read_text(encoding="utf-8"), book)
        for index, (title, body) in enumerate(chapters):
            blocks = split_blocks(body, title)
            text = " ".join(b.text for b in blocks if b.scored and not b.image)
            lengths[(book, index)] = len(text.split())
    return lengths


def _reading_summary(args: argparse.Namespace) -> None:
    from leveler.learner.reading_events import read_reading_events
    from leveler.learner.reading_tap_summary import (
        format_interruptions,
        format_tap_summary,
        interruptions,
        reading_tap_summary,
    )

    events = read_reading_events(args.private_repo / "reader" / "events.jsonl")
    events = [e for e in events if args.book in (None, e.book)]
    print(format_tap_summary(reading_tap_summary(events)))
    print()
    print("Interruptions per chapter (per 100 eojeol of the chapter's current text):")
    lengths = _chapter_eojeol(args.private_repo / "books", {e.book for e in events})
    print(format_interruptions(interruptions(events, lengths)))


def model_arguments(p: argparse.ArgumentParser) -> None:
    """The inputs of the current learner model, for every command that needs it."""
    p.add_argument("--observations", type=Path, default=observation_log_path())
    p.add_argument("--facts", type=Path, default=DEFAULT_FACTS, help="KRDict lemma facts JSON")
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help=argparse.SUPPRESS)


def scoring_model_arguments(parser: argparse.ArgumentParser) -> None:
    """Model options for commands that score reading text."""
    model_arguments(parser)
    parser.add_argument(
        "--private-repo",
        type=Path,
        help="Private book and reading-log checkout (by default, alongside the quiz log)",
    )


def add_parser(sub: argparse._SubParsersAction) -> None:
    learner = sub.add_parser("learner", help="The learner model")
    learner_sub = learner.add_subparsers(dest="learner_command", required=True, metavar="<action>")
    p = learner_sub.add_parser(
        "check",
        help="Held-out words, later answers and calibration; writes a markdown report",
    )
    model_arguments(p)
    p.add_argument("--lexicon", type=Path, default=DATA_DIR / "lexicon.csv")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--report", type=Path, required=True, help="markdown report (keep outside the repo)"
    )
    p.add_argument(
        "--bootstrap", type=int, default=30, help="Bootstrap refits for the headline range"
    )
    p.add_argument("--jobs", type=int, default=8, help="Parallel worker processes")
    p.set_defaults(handler=_check)

    chronological = learner_sub.add_parser(
        "compare", help="Compare reading and quiz models using a chronological split"
    )
    model_arguments(chronological)
    chronological.add_argument("--lexicon", type=Path, default=DATA_DIR / "lexicon.csv")
    chronological.add_argument("--private-repo", type=Path, default=DATA_DIR / "external")
    chronological.add_argument("--book", help="Restrict reading evidence to this book")
    chronological.add_argument("--cutoff", type=datetime.fromisoformat, required=True)
    chronological.add_argument("--report", type=Path, required=True)
    chronological.set_defaults(handler=_chronological_check)

    pages = learner_sub.add_parser(
        "pages",
        help="Forecast each completed page's taps from the evidence before it; writes a report",
    )
    model_arguments(pages)
    pages.add_argument("--lexicon", type=Path, default=DATA_DIR / "lexicon.csv")
    pages.add_argument("--private-repo", type=Path, default=DATA_DIR / "external")
    pages.add_argument("--book", required=True, help="The book whose pages are forecast")
    pages.add_argument("--report", type=Path, required=True)
    pages.set_defaults(handler=_page_forecast)

    summary = learner_sub.add_parser(
        "reading-summary", help="Taps, tap rate and undo rate by kind; interruptions per chapter"
    )
    summary.add_argument("--private-repo", type=Path, default=DATA_DIR / "external")
    summary.add_argument("--book", help="Restrict to this book")
    summary.set_defaults(handler=_reading_summary)
