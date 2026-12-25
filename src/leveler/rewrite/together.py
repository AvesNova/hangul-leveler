"""Model calls that do not depend on each other, made at the same time.

Every batch call of the preparation is its own one-request batch that takes about a minute and a
half whatever its size, and batches submitted together take no longer than one; so independent calls
go out from threads. No thread outlives the function or object that started it. A task runs in a
copy of its caller's context (`contextvars`), so what the caller set (how calls are routed,
`roles.calling_in_batches`) holds in the thread too.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from threading import Thread


def run_together[T](tasks: Sequence[Callable[[], T]]) -> list[T]:
    """The results of `tasks` in the order given, all run at once. When some fail, the others
    still finish first; then the error of the first failing task (in order) is raised."""
    if not tasks:
        return []
    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        futures = [pool.submit(copy_context().run, task) for task in tasks]
    return [future.result() for future in futures]  # the pool has joined: all have finished


class Pending[T]:
    """The result of `task`, which starts running at once in a thread; `result()` waits for it
    and returns it, or raises the error the task raised (every time it is asked)."""

    def __init__(self, task: Callable[[], T]):
        self._task = task
        self._context = copy_context()
        self._value: T | None = None
        self._error: BaseException | None = None
        self._thread = Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            self._value = self._context.run(self._task)
        except BaseException as error:  # handed to whoever reads the result
            self._error = error

    def wait(self) -> None:
        """Wait for the task to finish; its error is not raised here."""
        self._thread.join()

    def result(self) -> T:
        self._thread.join()
        if self._error is not None:
            raise self._error
        return self._value  # type: ignore[return-value]
