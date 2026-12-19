"""A temporary private-data directory in the format version the code expects."""

from __future__ import annotations

from pathlib import Path

from leveler.data_format import DATA_FORMAT_VERSION, FORMAT_VERSION_FILE


def current_format_repo(directory: Path, version: int = DATA_FORMAT_VERSION) -> Path:
    """Create `directory` with its FORMAT_VERSION file and return it."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / FORMAT_VERSION_FILE).write_text(f"{version}\n", encoding="utf-8")
    return directory
