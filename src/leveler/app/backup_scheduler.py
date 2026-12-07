"""Backups that never block a request: git commit and push in a background thread.

Quiz answers and reading events are appended to local logs at once; this copies both to the private
repository. One backup runs at a time. Asking while one runs makes it run once more afterwards
(answers may have arrived meanwhile). A periodic thread asks every `interval_seconds` while any
log has changed since the last backup; `stop` makes a last backup before the server exits.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from leveler.app.backup import backup_logs
from leveler.app.computing import LogSignature, log_signature

logger = logging.getLogger(__name__)

IDLE, RUNNING, DONE, FAILED = "idle", "running", "done", "failed"


@dataclass(frozen=True)
class BackupStatus:
    """`state` is one of IDLE (never run), RUNNING, DONE and FAILED; `message` says what
    happened; `finished` is when the last backup ended (ISO 8601 UTC)."""

    state: str
    message: str
    finished: str | None

    def to_dict(self) -> dict:
        return asdict(self)


class BackgroundBackup:
    """Runs `backup(private_repo, log_paths)` off the request thread."""

    def __init__(
        self,
        private_repo: Path,
        log_paths: Sequence[Path],
        interval_seconds: float | None = 600,
        backup: Callable[[Path, Sequence[Path]], str] = backup_logs,
    ) -> None:
        self._private_repo = private_repo
        self._log_paths = tuple(log_paths)
        self._interval = interval_seconds
        self._backup = backup
        self._lock = threading.Lock()
        self._status = BackupStatus(IDLE, "no backup yet", None)
        self._again = False
        self._backed_up: tuple[LogSignature, ...] = ()  # () = never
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
            self._status = BackupStatus(RUNNING, "backing up ...", self._status.finished)
            self._finished.clear()
        threading.Thread(target=self._run, daemon=True).start()

    def wait_until_idle(self, timeout: float | None = None) -> bool:
        """Block until no backup is running; False on timeout."""
        return self._finished.wait(timeout)

    def start_periodic(self) -> None:
        """Every interval, back up if the log changed since the last backup."""
        if self._interval is None:
            return
        self._timer = threading.Thread(target=self._periodic, daemon=True)
        self._timer.start()

    def stop(self, final_backup: bool) -> None:
        """Stop the periodic thread, let a running backup finish, then (optionally) back up once
        more if the log changed, waiting for it."""
        self._stopping.set()
        self._finished.wait()
        if final_backup and self._signature() != self._backed_up:
            self.request()
            self._finished.wait()

    def _signature(self) -> tuple[LogSignature, ...]:
        return tuple(log_signature(path) for path in self._log_paths)

    def _periodic(self) -> None:
        while not self._stopping.wait(self._interval):
            if self._signature() != self._backed_up:
                self.request()

    def _run(self) -> None:
        while True:
            signature = self._signature()
            try:
                message, state = self._backup(self._private_repo, self._log_paths), DONE
                self._backed_up = signature
            except Exception as error:  # shown to the learner; the log itself is safe
                logger.exception("backup failed")
                message, state = f"{type(error).__name__}: {error}", FAILED
            finished = datetime.now(UTC).isoformat(timespec="seconds")
            with self._lock:
                if self._again:
                    self._again = False
                    continue
                self._status = BackupStatus(state, message, finished)
                self._finished.set()
                return
