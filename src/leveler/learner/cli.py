"""`leveler learner check`. Registered from leveler.cli via `add_parser`."""

from __future__ import annotations

import argparse
import json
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
    pages = forecast_pages(events, quizzes, reader.units_of_shown_page, source, args.book)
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


def _lead_time_look(args: argparse.Namespace) -> None:
    from leveler.app.reader import Reader, revision
    from leveler.app.settings import AppSettings
    from leveler.app.word_block import LOG_FILE
    from leveler.books.word_record import section_words
    from leveler.lanes.lead_time_analysis import (
        first_meetings_from_reading,
        format_report,
        lead_time_look,
    )
    from leveler.lanes.state import KIND_ASSIGNMENT, read_events
    from leveler.learner.reading_events import read_reading_events
    from leveler.learner.reading_evidence import page_alignment

    reader_directory = args.private_repo / "reader"
    lane_log = args.lane_log or reader_directory / LOG_FILE
    reading_log = args.reading_log or reader_directory / "events.jsonl"
    reader = Reader(AppSettings(private_repo=args.private_repo))

    def first_meetings():
        return first_meetings_from_reading(
            read_reading_events(reading_log),
            lambda shown: page_alignment(shown, reader.units_of_shown_page),
        )

    lane_events = read_events(lane_log)
    index = reader.lexicon(revision(reader.settings.lexicon)).words
    # a card word is compared as stored with the words of the records and of the pages read
    index.require_canonical(
        [
            word["word"]
            for event in lane_events
            if event["kind"] == KIND_ASSIGNMENT
            for word in event["words"]
        ],
        str(lane_log),
    )

    def recorded_words(book: str, chapter: int) -> frozenset[str] | None:
        path = reader.books().get(book)
        words = section_words(path, chapter) if path else None
        return None if words is None else frozenset(map(index.canonical, words))

    report = lead_time_look(lane_events, first_meetings, recorded_words)
    print(format_report(report))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")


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

    look = learner_sub.add_parser(
        "lead-time-look",
        help="The look analysis of the card lead-time experiment (counts only before look 1)",
    )
    look.add_argument("--private-repo", type=Path, default=DATA_DIR / "external")
    look.add_argument(
        "--lane-log", type=Path, help="default: <private-repo>/reader/word_lanes.jsonl"
    )
    look.add_argument(
        "--reading-log", type=Path, help="default: <private-repo>/reader/events.jsonl"
    )
    look.add_argument("--json", type=Path, help="also write the report as JSON here")
    look.set_defaults(handler=_lead_time_look)
