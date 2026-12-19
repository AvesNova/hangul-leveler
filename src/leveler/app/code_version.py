"""Which commit the server runs, for the version line on the home page and in the reader's menu.

The server's Python code is loaded once, when its process starts; scripts, styles and
templates are read from disk on every request. So the line names the commit the process
started from, and says so when the checkout has moved since: that server needs a restart
before its Python code is the checkout's.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass

from leveler.paths import REPO_ROOT


@dataclass(frozen=True)
class Commit:
    short_hash: str
    committed: str  # day, month and time on the server's clock, e.g. "19 Dec 17:31"


def checkout_commit() -> Commit:
    """The commit the checkout is at now. Raises if the code does not run from a git checkout."""
    shown = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "show", "--no-patch", "--format=%h%x09%cd"]
        + ["--date=format-local:%d %b %H:%M", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    short_hash, committed = shown.stdout.strip().split("\t")
    return Commit(short_hash, committed)


STARTED_FROM = checkout_commit()


def version_line() -> str:
    """What a page shows: the commit the server started from, and the checkout's if it moved."""
    line = f"{STARTED_FROM.short_hash} · {STARTED_FROM.committed}"
    now = checkout_commit()
    if now == STARTED_FROM:
        return line
    return f"{line} (restart pending: the files are at {now.short_hash})"
