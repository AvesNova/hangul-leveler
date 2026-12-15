"""Where the app finds its data, and how it computes results."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from leveler.learner.current import DEFAULT_CACHE_DIR, DEFAULT_FACTS
from leveler.learner.observations import observation_log_path
from leveler.paths import DATA_DIR

DEFAULT_PORT = 8765
HOST = "127.0.0.1"  # never anything else: remote access goes through `tailscale serve`


@dataclass(frozen=True)
class AppSettings:
    """Inputs of the app. `private_repo` is the git checkout holding the observation log."""

    lexicon: Path = field(default_factory=lambda: DATA_DIR / "lexicon.csv")
    observations: Path = field(default_factory=observation_log_path)
    facts: Path = DEFAULT_FACTS
    cache_dir: Path = DEFAULT_CACHE_DIR
    private_repo: Path = field(default_factory=lambda: DATA_DIR / "external")
    data_dir: Path = DATA_DIR  # item lists, glosses and relations (the item bank's inputs)
    validation_book: str = "the-hand-in-the-darkness"
    bootstrap_repetitions: int = 50
    backup_on_shutdown: bool = True
    prepare_plans_on_startup: bool = True  # load the bank and prepare the next quizzes at once
    backup_interval_seconds: float | None = 600  # while either log has changes; None: never
    # Keep a rewritten book two sections ahead of the reader, each section's run stopped at
    # this many US dollars; None: never (app/write_ahead.py).
    write_ahead_max_cost: float | None = None
