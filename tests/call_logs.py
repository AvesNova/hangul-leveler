"""Reading back the call logs of a directory (rewrite/paid.py) in the tests."""

from __future__ import annotations

from pathlib import Path

from leveler.rewrite.paid import CALLS_DIRECTORY
from leveler.stored import read_jsonl


def logged_calls(directory: Path) -> list[dict]:
    """Every call record under `directory`'s `calls/`, label by label, each in the order made."""
    paths = sorted((directory / CALLS_DIRECTORY).rglob("*.jsonl"))
    return [record for path in paths for record in read_jsonl(path)]
