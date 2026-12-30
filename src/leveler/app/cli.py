"""`leveler app` and `leveler study`. Registered from leveler.cli via `add_parser`."""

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
        prepare_books=args.prepare,
    )
    command = " ".join(tailscale_command(args.port))
    if args.tailscale:
        subprocess.run(tailscale_command(args.port), check=True)
    else:
        print(f"To open it on your phone, run once:  {command}   (or pass --tailscale)")
    print(f"Serving on http://{HOST}:{args.port}")
    uvicorn.run(create_app(settings), host=HOST, port=args.port)


def _checks(args: argparse.Namespace) -> None:
    from leveler.app.study_report import print_checks

    print_checks()


def _fronts(args: argparse.Namespace) -> None:
    from leveler.app.study_report import print_fronts

    print_fronts()


def _replay(args: argparse.Namespace) -> None:
    from leveler.app.study_report import print_replay

    print_replay(args.block)


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("app", help=f"Run the web app on http://{HOST}:{DEFAULT_PORT}")
    model_arguments(p)
    p.add_argument("--lexicon", type=Path, default=DATA_DIR / "lexicon.csv")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--tailscale", action="store_true", help="also run `tailscale serve`")
    p.add_argument(
        "--prepare",
        action="store_true",
        help="Prepare the wanted books ahead of the reader (model calls; needs the model key in "
        "the environment), within the ceilings of preparation/settings.py",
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

    study = sub.add_parser("study", help="Check the study blocks against their forecasts")
    study_sub = study.add_subparsers(dest="study_command", required=True)
    p = study_sub.add_parser("checks", help="What was forecast for the blocks and what came")
    p.set_defaults(handler=_checks)
    p = study_sub.add_parser("fronts", help="Seconds and share passed, bare fronts and phrases")
    p.set_defaults(handler=_fronts)
    p = study_sub.add_parser("replay", help="Make the choices of a logged block again")
    p.add_argument("block", help="the block's id in study_blocks.jsonl")
    p.set_defaults(handler=_replay)
