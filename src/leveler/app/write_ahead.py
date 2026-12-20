"""Keeps a rewritten book `SECTIONS_AHEAD` sections ahead of the reader: whenever a page is
shown, and when the server starts (for the book last shown), and fewer than that many written
sections follow it, `leveler rewrite next --until-ahead` starts and writes sections until the
buffer is full. Its model calls go through the Message Batches API at half price, with no time
limit, and are made directly (full price) only while fewer than `DIRECT_WITHIN_SECTIONS`
(rewrite/ahead.py) written sections follow the reader.

One process per book at a time, with this server's inputs and environment (the model key must
be in it). A run that ends without publishing a section is not started again for the same
section count until the server restarts: a fault must not spend money on every page turned.
Each section of a run costs at most `write_ahead_max_cost`.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from leveler.app.settings import AppSettings
from leveler.lanes.settings import LaneSettings

# Written sections kept after the one being read: the longest lead of a first card plus the next
# section, so that every section a block assigns words for (`assign_sections`) is written, and
# the next one is finished, built and on the reader's device well before the current one ends.
SECTIONS_AHEAD = max(LaneSettings().lead_sections) + 1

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
            *("rewrite", "next", source_book, "--until-ahead", str(SECTIONS_AHEAD)),
            *("--max-cost", str(settings.write_ahead_max_cost)),
            *("--lexicon", str(settings.lexicon), "--observations", str(settings.observations)),
            *("--facts", str(settings.facts), "--private-repo", str(settings.private_repo)),
        ]

    def reader_opened(self, source_book: str, chapter: int, chapter_count: int) -> bool:
        """The reader was shown a page of `chapter` (0-based) of the rewritten book, which has
        `chapter_count` sections so far. Returns whether a retelling was started."""
        if self.settings.write_ahead_max_cost is None:
            return False
        if chapter_count - 1 - chapter >= SECTIONS_AHEAD:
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
