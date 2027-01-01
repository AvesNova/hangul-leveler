"""An executor for the reader's background work that runs a job when the test says so."""

from collections.abc import Callable
from concurrent.futures import Future
from functools import partial


class HeldExecutor:
    def __init__(self) -> None:
        self.held: list[Callable[[], object]] = []

    def submit(self, work: Callable, *arguments) -> Future:
        self.held.append(partial(work, *arguments))
        return Future()

    def run(self) -> None:
        while self.held:
            self.held.pop(0)()
