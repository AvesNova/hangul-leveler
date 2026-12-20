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
        help="Keep a rewritten book seven sections ahead of the reader (model calls; needs the "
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
