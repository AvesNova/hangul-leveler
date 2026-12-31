"""Backups that never block a request: git commit and push in a background thread.

Answers and reading events are appended to local logs at once, and the preparation writes its
files in processes of its own; `backup.back_up` copies both to GitHub. One backup runs at a
time. Asking while one runs makes it run once more afterwards (answers may have arrived
meanwhile). A periodic thread asks at the start and every `interval_seconds`; a backup that
finds nothing new makes no network request. `stop` makes a last backup before the server exits.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

from leveler.app import backup_words as words
from leveler.app.backup import BackupReport, back_up

logger = logging.getLogger(__name__)

IDLE, RUNNING, DONE, FAILED = "idle", "running", "done", "failed"


@dataclass(frozen=True)
class BackupStatus:
    """`state` is one of IDLE (never run), RUNNING, DONE and FAILED (something was not saved);
    `message` says what happened; `finished` is when the last backup ended (ISO 8601 UTC).
    `problems`, `warnings` and `last_saved` are the last finished backup's (`BackupReport`),
    also while the next one runs."""

    state: str
    message: str
    finished: str | None
    problems: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    last_saved: dict[str, str | None] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def trouble(self) -> list[str]:
        """For the home page: what was not saved or soon may not be, and when each kind was
        last saved; empty when all is well."""
        lines = [*self.problems, *self.warnings]
        if lines:
            times = "; ".join(f"{kind}: {_local(t)}" for kind, t in self.last_saved.items())
            lines.append(f"Last change saved to GitHub: {times or 'not known'}.")
        return lines


def _local(time: str | None) -> str:
    """A stored time in the server's own time zone."""
    if time is None:
        return "not known"
    return datetime.fromisoformat(time).astimezone().strftime("%Y-%m-%d %H:%M")


class BackgroundBackup:
    """Runs `backup(private_repo, log_paths)` off the request thread."""

    def __init__(
        self,
        private_repo: Path,
        log_paths: Sequence[Path],
        interval_seconds: float | None = 600,
        backup: Callable[[Path, Sequence[Path]], BackupReport] = back_up,
    ) -> None:
        self._private_repo = private_repo
        self._log_paths = tuple(log_paths)
        self._interval = interval_seconds
        self._backup = backup
        self._lock = threading.Lock()
        self._status = BackupStatus(IDLE, "no backup yet", None)
        self._again = False
        self._finished = threading.Event()
        self._finished.set()
        self._stopping = threading.Event()
        self._timer: threading.Thread | None = None

    def status(self) -> BackupStatus:
        with self._lock:
            return self._status

    def request(self) -> None:
        """Back up in the background (returns at once)."""
        with self._lock:
            if self._status.state == RUNNING:
                self._again = True
                return
            self._status = replace(self._status, state=RUNNING, message="backing up ...")
            self._finished.clear()
        threading.Thread(target=self._run, daemon=True).start()

    def wait_until_idle(self, timeout: float | None = None) -> bool:
        """Block until no backup is running; False on timeout."""
        return self._finished.wait(timeout)

    def start_periodic(self) -> None:
        """Back up now, so that trouble from before a restart shows again, and every interval."""
        if self._interval is None:
            return
        self._timer = threading.Thread(target=self._periodic, daemon=True)
        self._timer.start()

    def stop(self, final_backup: bool) -> None:
        """Stop the periodic thread, let a running backup finish, then (optionally) back up once
        more, waiting for it."""
        self._stopping.set()
        self._finished.wait()
        if final_backup:
            self.request()
            self._finished.wait()

    def _periodic(self) -> None:
        while not self._stopping.is_set():
            self.request()
            self._stopping.wait(self._interval)

    def _run(self) -> None:
        while True:
            try:
                report = self._backup(self._private_repo, self._log_paths)
            except Exception as error:  # shown to the learner; the files themselves are safe
                logger.exception("backup failed")
                report = BackupReport(
                    problems=[f"The backup stopped before it was done. {words.reason(error)}"],
                    last_saved=self.status().last_saved,
                )
            finished = datetime.now(UTC).isoformat(timespec="seconds")
            with self._lock:
                if self._again:
                    self._again = False
                    continue
                self._status = _status_of(report, finished)
                self._finished.set()
                break
        for line in report.problems + report.warnings:
            logger.warning("backup: %s", line)


def _status_of(report: BackupReport, finished: str) -> BackupStatus:
    return BackupStatus(
        state=FAILED if report.problems else DONE,
        message=" ".join(report.problems) if report.problems else "; ".join(report.done),
        finished=finished,
        problems=tuple(report.problems),
        warnings=tuple(report.warnings),
        last_saved=report.last_saved,
    )
