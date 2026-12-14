"""Starts the retelling of a book's next section when the reader opens the last one written,
so the next section is ready by the time this one is read.

One `leveler rewrite next` process per book at a time, with this server's inputs and
environment (the model key must be in it). A run that fails is not started again for the same
section until the server restarts: a fault must not spend money on every page turned.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from leveler.app.settings import AppSettings

Start = Callable[[list[str], Path], subprocess.Popen]


def start_process(command: list[str], log: Path) -> subprocess.Popen:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as output:
        return subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)


class WriteAhead:
    def __init__(self, settings: AppSettings, start: Start = start_process):
        self.settings = settings
        self.start = start
        self.running: dict[str, subprocess.Popen] = {}
        self.started_at: dict[str, int] = {}  # sections the book had when its run started

    def command(self, source_book: str) -> list[str]:
        settings = self.settings
        return [
            *(sys.executable, "-c", "from leveler.cli import main; main()"),
            *("rewrite", "next", source_book),
            *("--max-cost", str(settings.write_ahead_max_cost)),
            *("--lexicon", str(settings.lexicon), "--observations", str(settings.observations)),
            *("--facts", str(settings.facts), "--private-repo", str(settings.private_repo)),
        ]

    def reader_opened(self, source_book: str, chapter: int, chapter_count: int) -> bool:
        """The reader was shown a page of `chapter` (0-based) of the rewritten book, which has
        `chapter_count` sections so far. Returns whether a retelling was started."""
        if self.settings.write_ahead_max_cost is None or chapter != chapter_count - 1:
            return False
        process = self.running.get(source_book)
        if process is not None and process.poll() is None:
            return False
        if self.started_at.get(source_book) == chapter_count:
            return False  # that run ended without publishing a section
        log = self.settings.private_repo / "rewrites" / source_book / "write-ahead.log"
        self.running[source_book] = self.start(self.command(source_book), log)
        self.started_at[source_book] = chapter_count
        return True
