"""Commit and push learner logs to the private data repository."""

from __future__ import annotations

import logging
import subprocess
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from leveler.study.settings import SETTINGS_FILE
from leveler.study.state import LOG_FILE

# how a commit names what is new in a log: its label and what a line is
LABELS = {"events.jsonl": ("Reading", "events"), LOG_FILE: ("Study", "lines")}

logger = logging.getLogger(__name__)


class BackupError(Exception):
    """A git command failed."""


def backup_logs(private_repo: Path, log_paths: Sequence[Path], today: date | None = None) -> str:
    """Commit only the configured logs in the private checkout, then push."""
    if not (private_repo / ".git").exists():
        return _skip(f"{private_repo} is not a git repository")
    root = private_repo.resolve()
    relatives = {}
    for log_path in log_paths:
        try:
            relative = str(log_path.resolve().relative_to(root))
        except ValueError:
            continue
        relatives[relative] = log_path
    if not relatives:
        return _skip(f"no configured logs are inside {private_repo}")

    day = (today or date.today()).isoformat()
    changes = {}
    for relative, log_path in relatives.items():
        if not log_path.is_file():
            continue
        _git(private_repo, "add", "--", relative)
        diff = _git(private_repo, "diff", "--cached", "--quiet", "--", relative, check=False)
        if diff.returncode == 0:
            continue
        if diff.returncode != 1:
            raise BackupError(f"git diff failed: {diff.stderr.strip()}")
        if log_path.name == SETTINGS_FILE:
            changes[relative] = "Study settings changed"
            continue
        new_records = _line_count(log_path) - _committed_line_count(private_repo, relative)
        label, noun = LABELS.get(log_path.name, ("Observations", "answers"))
        changes[relative] = f"{label}: {new_records} new {noun}"

    if changes:
        commit = ", ".join(changes.values()) + f" ({day})"
        _git(private_repo, "commit", "-m", commit, "--", *changes)
        message = f"committed '{commit}'"
    else:
        message = "learner logs unchanged; nothing to back up"
    _git(private_repo, "push")
    logger.info("backup: %s; pushed", message)
    return f"{message}; pushed"


def _skip(reason: str) -> str:
    logger.info("backup skipped: %s", reason)
    return f"backup skipped: {reason}"


def _line_count(path: Path) -> int:
    with open(path, encoding="utf-8") as log:
        return sum(1 for line in log if line.strip())


def _committed_line_count(repo: Path, relative: str) -> int:
    shown = _git(repo, "show", f"HEAD:{relative}", check=False)
    return (
        sum(1 for line in shown.stdout.splitlines() if line.strip()) if shown.returncode == 0 else 0
    )


def _git(repo: Path, *arguments: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["git", "-C", str(repo), *arguments], capture_output=True, text=True, check=False
    )
    if check and result.returncode != 0:
        raise BackupError(f"git {' '.join(arguments)} failed: {result.stderr.strip()}")
    return result
