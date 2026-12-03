"""Backup of the observation log: commit and push it in the private data repository."""

from __future__ import annotations

import logging
import subprocess
from datetime import date
from pathlib import Path

logger = logging.getLogger(__name__)


class BackupError(Exception):
    """A git command failed."""


def backup_observations(private_repo: Path, log_path: Path, today: date | None = None) -> str:
    """Commit `log_path` in the git repository `private_repo` if it changed, then push.

    Only that file is committed. Returns a one-line summary. Does nothing (and says so) if
    `private_repo` is not a git repository or does not contain `log_path`. Raises BackupError
    if git fails, e.g. on a rejected push.
    """
    if not (private_repo / ".git").exists():
        return _skip(f"{private_repo} is not a git repository")
    try:
        relative = str(log_path.resolve().relative_to(private_repo.resolve()))
    except ValueError:
        return _skip(f"{log_path} is not inside {private_repo}")
    _git(private_repo, "add", relative)
    if (
        _git(private_repo, "diff", "--cached", "--quiet", "--", relative, check=False).returncode
        == 0
    ):
        message = "observation log unchanged; nothing to back up"
    else:
        new_answers = _line_count(log_path) - _committed_line_count(private_repo, relative)
        day = (today or date.today()).isoformat()
        commit = f"Observations: {new_answers} new answers ({day})"
        _git(private_repo, "commit", "-m", commit, "--", relative)
        message = f"committed '{commit}'"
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
