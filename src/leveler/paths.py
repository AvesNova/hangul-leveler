"""Where the repository and its data directory are.

`REPO_ROOT` is the checkout this package was loaded from (src/leveler/paths.py is two levels
below it). `DATA_DIR` is `REPO_ROOT / "data"` unless the environment variable `LEVELER_DATA_DIR`
points elsewhere, e.g. at a data checkout outside the repository.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("LEVELER_DATA_DIR") or REPO_ROOT / "data")

FileSignature = tuple[int, int] | None  # modification time (ns) and size; None if no file


def file_signature(path: Path) -> FileSignature:
    """Changes whenever the file does (modification time and size); None if no file."""
    try:
        status = path.stat()
    except FileNotFoundError:
        return None
    return status.st_mtime_ns, status.st_size


def git_commit() -> str | None:
    """The checked-out commit of this code, with "+dirty" when it has uncommitted changes."""
    try:
        head = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain"], capture_output=True, text=True
        ).stdout.strip()
    except OSError:
        return None
    return (head + ("+dirty" if dirty else "")) or None
