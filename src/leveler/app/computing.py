"""Runs the slow results computation in a background thread and caches it until the log changes."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from leveler.app.results import Results

logger = logging.getLogger(__name__)

LogSignature = tuple[int, int] | None  # modification time (ns) and size; None if no file


@dataclass(frozen=True)
class Snapshot:
    """What the page shows: `results` of the last finished computation (maybe of an older log),
    whether a newer one is `computing`, and the `error` of the last attempt if it failed."""

    results: Results | None
    computing: bool
    error: str | None
    version: int  # counts finished computations, so a page can tell whether it is up to date


def log_signature(log_path: Path) -> LogSignature:
    """Changes whenever the log file does (modification time and size); None if no file."""
    try:
        status = log_path.stat()
    except FileNotFoundError:
        return None
    return status.st_mtime_ns, status.st_size


class ResultsCache:
    """One computation at a time, started on request, redone when the log file changes."""

    def __init__(self, log_path: Path, compute: Callable[[], Results]) -> None:
        self._log_path = log_path
        self._compute = compute
        self._lock = threading.Lock()
        self._idle = threading.Event()
        self._idle.set()
        self._results: Results | None = None
        self._error: str | None = None
        self._computed_for: LogSignature = ()  # () = never computed
        self._running = False
        self._version = 0

    def snapshot(self) -> Snapshot:
        """The current state; starts a computation if the log changed since the last one."""
        signature = log_signature(self._log_path)
        with self._lock:
            if not self._running and signature != self._computed_for:
                self._running = True
                self._idle.clear()
                threading.Thread(target=self._run, args=(signature,), daemon=True).start()
            return Snapshot(self._results, self._running, self._error, self._version)

    def wait_until_idle(self, timeout: float | None = None) -> bool:
        """Block until no computation is running (for tests); False on timeout."""
        return self._idle.wait(timeout)

    def _run(self, signature: LogSignature) -> None:
        try:
            results, error = self._compute(), None
        except Exception as exception:  # shown on the page; the server keeps running
            logger.exception("results computation failed")
            results, error = None, f"{type(exception).__name__}: {exception}"
        with self._lock:
            if error is None:
                self._results = results
                self._version += 1
            self._error = error
            self._computed_for = signature
            self._running = False
            self._idle.set()
