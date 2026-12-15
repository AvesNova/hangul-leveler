"""`leveler app`. Registered from leveler.cli via `add_parser`."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from leveler.app.settings import DEFAULT_PORT, HOST, AppSettings
from leveler.learner.cli import model_arguments
from leveler.paths import DATA_DIR


def tailscale_command(port: int) -> list[str]:
    """Puts the local server on the tailnet over HTTPS (reachable from the phone)."""
    return ["tailscale", "serve", "--bg", str(port)]


def _run(args: argparse.Namespace) -> None:
    import uvicorn

    from leveler.app.main import create_app

    settings = AppSettings(
        lexicon=args.lexicon,
        observations=args.observations,
        facts=args.facts,
        cache_dir=args.cache_dir,
        private_repo=args.private_repo,
        bootstrap_repetitions=args.bootstrap,
        backup_on_shutdown=not args.no_backup_on_shutdown,
        write_ahead_max_cost=args.write_ahead,
    )
    command = " ".join(tailscale_command(args.port))
    if args.tailscale:
        subprocess.run(tailscale_command(args.port), check=True)
    else:
        print(f"To open it on your phone, run once:  {command}   (or pass --tailscale)")
    print(f"Serving on http://{HOST}:{args.port}")
    uvicorn.run(create_app(settings), host=HOST, port=args.port)


def _convert_observations(args: argparse.Namespace) -> None:
    from leveler.learner.observation_conversion import ConversionError, convert_observations

    try:
        report = convert_observations(args.source, args.destination)
    except ConversionError as error:
        raise SystemExit(f"Not converted: {error}") from error
    print(
        f"{report.lines} lines; {report.changed_lines} rewritten. Answers: "
        f"{dict(report.answers_by_new_name)}. Written to {args.destination}"
    )


def _convert_reading_log(args: argparse.Namespace) -> None:
    from leveler.app.reader import Reader
    from leveler.app.reading_log_conversion import ConversionError, convert_reading_log
    from leveler.learner.reading_events import read_reading_events
    from leveler.learner.reading_evidence import alignment_audit

    try:
        report = convert_reading_log(args.source, args.destination)
    except ConversionError as error:
        raise SystemExit(f"Not converted:\n{error}") from error
    reader = Reader(AppSettings(lexicon=args.lexicon, private_repo=args.private_repo))
    audit = alignment_audit(read_reading_events(args.destination), reader.resolve_page_in_book)
    print(
        f"{report.lines} lines; {report.converted_page_views} page views given kinds, "
        f"{report.attachment_taps} attachment taps marked, {report.word_taps_unmarked} word taps "
        f"unmarked. Re-resolving every page: {audit.unaligned} unaligned, {audit.changed} with a "
        f"changed lemma, excluded by kind {dict(audit.excluded)}. Written to {args.destination}"
    )


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("app", help=f"Run the web app on http://{HOST}:{DEFAULT_PORT}")
    model_arguments(p)
    p.add_argument("--lexicon", type=Path, default=DATA_DIR / "lexicon.csv")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--tailscale", action="store_true", help="also run `tailscale serve`")
    p.add_argument(
        "--write-ahead",
        type=float,
        metavar="MAX_COST",
        help="Keep a rewritten book two sections ahead of the reader (model calls; needs the "
        "model key in the environment), each section's run stopped at this many US dollars",
    )
    p.add_argument(
        "--private-repo",
        type=Path,
        default=DATA_DIR / "external",
        help="git checkout of the private data repository (backup target)",
    )
    p.add_argument("--bootstrap", type=int, default=50, help="Bootstrap repetitions for the range")
    p.add_argument(
        "--no-backup-on-shutdown",
        action="store_true",
        help="do not commit and push learner logs when the server stops",
    )
    p.set_defaults(handler=_run)

    convert = sub.add_parser(
        "convert-reading-log",
        help="Give an old reading log kinds and attachment taps (writes a new file; run once)",
    )
    convert.add_argument("source", type=Path)
    convert.add_argument("destination", type=Path)
    convert.add_argument("--lexicon", type=Path, default=DATA_DIR / "lexicon.csv")
    convert.add_argument("--private-repo", type=Path, default=DATA_DIR / "external")
    convert.set_defaults(handler=_convert_reading_log)

    convert_answers = sub.add_parser(
        "convert-observations",
        help="Rename old answer codes in an observation log (writes a new file; run once)",
    )
    convert_answers.add_argument("source", type=Path)
    convert_answers.add_argument("destination", type=Path)
    convert_answers.set_defaults(handler=_convert_observations)
