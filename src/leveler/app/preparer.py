"""The server's side of the preparation (docs/preparation.md): when to check a book, and what
the owner is told.

A book is checked (`preparation.work.check`: start every piece of work due now) when the server
starts, when the reader is shown a page of it (a page view also tries at once what waits for the
network, and what failed after a request was possibly paid), and when a provider it waited for
answers again. Every work process checks its book when it ends, so a book's preparation goes on
by itself with no timer of the server's; the only loop here is the probe of the providers that
fail (`retry.py`), which asks nothing of a provider until its next try is due.

All of it runs in one thread of its own (`start`, `stop`): a request only says that a page was
shown (`page_shown`) and reads what the thread last published (`publish`: the status of each
book prepared now and what the owner should know, with the time it was made); it never computes
a status, nor waits for the preparation, its files or the network. The thread publishes when
something changed (a check, work started or ended, a probe, a failure or a payment noted) and
otherwise every `PUBLISH_SECONDS` only while the reader was shown a page in the last
`READING_SECONDS`. Work that waits for money is checked again when the reader's window has room
for it (`BookStatus.resume_at`).
A fault of the preparation is logged and shown on the home page (`trouble`), never an HTTP
error; a thread that ended is shown too, with why. One thread also means one probe of a provider
at a time.

Only the books chosen now are prepared (`preparation.books.chosen_books`, the one rule of every
check): wanted, at most `books_at_once` of them, those the reader was shown most recently.
Nothing is prepared unless the server runs with `--prepare` (`prepare_books`).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

from leveler.app import spending_words
from leveler.app.settings import AppSettings
from leveler.preparation.books import chosen_books
from leveler.preparation.ledger import LEDGER_FILE
from leveler.preparation.outcomes import OUTCOMES_FILE
from leveler.preparation.retry import (
    probe,
    probe_faulted,
    probed,
    schedule_from_the_start,
    waiting_providers,
)
from leveler.preparation.settings import PreparationSettings, preparation_settings
from leveler.preparation.states import STOPPED, WAITING, BookStatus, book_status
from leveler.preparation.work import LOG_FILE, Inputs, Start, check, start_process
from leveler.rewrite.step_settings import step_settings_path

PROBE_LOOK_SECONDS = 1.0  # how often the probe loop looks whether a probe is due: files only
PUBLISH_SECONDS = 60.0  # how often the thread publishes the status while the reader reads
READING_SECONDS = 600.0  # the reader is reading: a page was shown in the last ten minutes
FAULT_CHARACTERS = 300


@dataclass(frozen=True)
class Published:
    """What the thread last published, for the requests to read."""

    time: datetime
    statuses: dict[str, dict] = field(default_factory=dict)  # book (source, retold) -> JSON
    messages: list[str] = field(default_factory=list)  # what the owner should know of them


Probe = Callable[[str], tuple[bool, float | None]]
LastShown = Callable[[], dict[str, datetime]]
log = logging.getLogger(__name__)


class Preparer:
    def __init__(self, settings: AppSettings, start: Start = start_process, prober: Probe = probe):
        self.private_repo, self.lexicon = settings.private_repo, settings.lexicon
        self.inputs = (
            Inputs(settings.private_repo, settings.lexicon, settings.observations, settings.facts)
            if settings.prepare_books
            else None
        )
        if self.inputs is not None:
            self.inputs.settings()  # settings that cannot be refuse the start
        self.start_work = start
        self.prober = prober
        self.page_probed: dict[str, float] = {}  # provider -> monotonic time of a page's probe
        self.held_back: dict[str, float] = {}  # provider -> monotonic time before no probe
        self._faults: dict[str, str] = {}  # step of the thread -> its last fault, shown
        self._shown: set[str] = set()  # books whose page was shown, not yet checked
        self._published: Published | None = None
        self._logged: set[str] = set()  # messages of incomplete pieces already in the log
        self._resume_at: datetime | None = None  # the first time work waiting for money goes on
        self._ended: str | None = None  # why the thread ended, when it did by a fault
        self._wake = threading.Event()
        self._stopping = threading.Event()
        self._thread: threading.Thread | None = None
        self._guard = threading.Lock()  # of `_shown`, `_faults`, `_published`, `_ended`

    @property
    def settings(self) -> PreparationSettings:
        """The numbers of the code. The owner's step settings are read by the checks and the
        work (`Inputs.settings`), whose faults do not end the thread."""
        return preparation_settings()

    def chosen(self, last_shown: dict[str, datetime]) -> list[str]:
        """The source books prepared now; `last_shown`: book shown -> when, last."""
        return chosen_books(self.private_repo, self.settings.books_at_once, last_shown)

    # --- the thread ---

    def start(
        self,
        last_shown: LastShown,
        look_seconds: float = PROBE_LOOK_SECONDS,
        publish_seconds: float = PUBLISH_SECONDS,
    ) -> None:
        """Start the preparation thread: check the chosen books, then every `look_seconds`
        check the books whose page was shown and probe what is due, and every
        `publish_seconds` publish their status, until `stop`. A server that does not prepare
        (`prepare_books` false) starts no thread: it reads no settings and no book's status."""
        if self.inputs is None:
            return
        self._thread = threading.Thread(
            target=self._run,
            args=(last_shown, look_seconds, publish_seconds),
            name="preparation",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop the thread and wait for it (a probe under way ends within its timeout)."""
        self._stopping.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def page_shown(self, source_book: str) -> None:
        """A page of `source_book` was shown: it is checked in the thread, soon. Never waits."""
        with self._guard:
            self._shown.add(source_book)
        self._wake.set()

    def fault(self, what: str, error: BaseException) -> None:
        """`what` failed with `error`: shown on the home page until it succeeds again."""
        with self._guard:
            self._faults[what] = f"{type(error).__name__}: {error}"[:FAULT_CHARACTERS]

    @property
    def faults(self) -> dict[str, str]:
        with self._guard:
            return dict(self._faults)

    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _run(self, last_shown: LastShown, look_seconds: float, publish_seconds: float) -> None:
        try:
            self._loop(last_shown, look_seconds, publish_seconds)
        except BaseException as error:  # whatever ends the thread is shown, with why
            log.critical("the preparation thread ended", exc_info=True)
            with self._guard:
                self._ended = f"{type(error).__name__}: {error}"[:FAULT_CHARACTERS]

    def _loop(self, last_shown: LastShown, look_seconds: float, publish_seconds: float) -> None:
        self._guarded("check at startup", lambda: self.started(last_shown()))
        self._guarded("status", lambda: self.publish(last_shown()))
        published = looked = time.time()  # wall time: it goes on while the computer sleeps
        seen = self._changes(last_shown())
        while not self._stopping.is_set():
            self._wake.wait(look_seconds)
            self._wake.clear()
            if self._stopping.is_set():
                break
            if time.time() - looked > self.settings.slept_seconds:
                self._guarded("probe after a sleep", lambda: self._after_sleep())
            looked = time.time()
            with self._guard:
                shown, self._shown = sorted(self._shown), set()
            for book in shown:
                self._guarded(f"check of {book}", lambda b=book: self.page_view(b, last_shown()))
            self._guarded("network probe", lambda: self.probe_due(last_shown()))
            resume = self._resume_at
            if resume is not None and datetime.now(UTC) >= resume:  # the window has room again
                self._resume_at = None
                self._guarded("check after a wait for money", lambda: self.started(last_shown()))
            shown_last = last_shown()
            changes = self._changes(shown_last)
            reading = any(
                (datetime.now(UTC) - moment).total_seconds() < READING_SECONDS
                for moment in shown_last.values()
            )
            due = reading and time.time() - published >= publish_seconds
            if changes != seen or due:
                self._guarded("status", lambda: self.publish(last_shown()))
                published, seen = time.time(), self._changes(last_shown())

    def _changes(self, last_shown: dict[str, datetime]) -> tuple:
        """What changes when the preparation of the chosen books changes, cheaply (the times of
        their log, outcomes and ledger, the step settings, and the network's states): a check, a
        work started or ended, a failure, a payment, a changed setting, a probe."""

        def changed(path) -> int | None:
            try:
                return path.stat().st_mtime_ns
            except FileNotFoundError:
                return None

        books = self.private_repo / "rewrites"
        files = tuple(
            changed(books / book / name)
            for book in self.chosen(last_shown)
            for name in (LOG_FILE, OUTCOMES_FILE, LEDGER_FILE)
        ) + (changed(step_settings_path(self.private_repo)),)
        network = tuple(
            (s.provider, s.tries, s.next_try, s.fault, tuple(s.books))
            for s in waiting_providers(self.private_repo)
        )
        return files, network

    def _after_sleep(self) -> None:
        schedule_from_the_start(self.private_repo)

    def _guarded(self, what: str, step: Callable[[], None]) -> None:
        try:
            step()
        except BaseException as error:  # a SystemExit too: the thread goes on, the fault shown
            log.exception("preparation: %s failed", what)
            self.fault(what, error)
        else:
            with self._guard:
                self._faults.pop(what, None)

    # --- the steps ---

    def _check(self, book: str, page_view: bool, last_shown: dict[str, datetime]) -> None:
        check(self.inputs, book, page_view, self.start_work, last_shown)

    def started(self, last_shown: dict[str, datetime]) -> None:
        """At server start: check the chosen books."""
        if self.inputs is None:
            return
        for book in self.chosen(last_shown):
            self._check(book, False, last_shown)

    def page_view(self, source_book: str, last_shown: dict[str, datetime]) -> None:
        """The reader was shown a page of `source_book` (its retold or its own text)."""
        if self.inputs is None or source_book not in self.chosen(last_shown):
            return
        for state in waiting_providers(self.private_repo):
            last = self.page_probed.get(state.provider)
            recent = last is not None and time.monotonic() - last < (
                self.settings.page_view_probe_seconds
            )
            if source_book in state.books and state.fault is None and not recent:
                self.page_probed[state.provider] = time.monotonic()
                if not self._held_back(state.provider):
                    self._probe(state.provider, page_view=True)
        self._check(source_book, True, last_shown)

    def probe_due(self, last_shown: dict[str, datetime]) -> None:
        """Probe each provider waited for whose next try is due; when one answers, check the
        chosen books that waited for it."""
        if self.inputs is None:
            return
        moment = datetime.now(UTC)
        for state in waiting_providers(self.private_repo):
            if self._held_back(state.provider) or not state.due(moment):
                continue
            if self._probe(state.provider):
                chosen = self.chosen(last_shown)
                for book in state.books:
                    if book in chosen:
                        self._check(book, False, last_shown)

    def _held_back(self, provider: str) -> bool:
        until = self.held_back.get(provider)
        return until is not None and time.monotonic() < until

    def _probe(self, provider: str, page_view: bool = False) -> bool:
        """Probe `provider`; whether it answered. Every outcome moves its schedule on: a probe
        that fails other than as a request stops the waiting with its reason, and when even its
        state cannot be changed, this thread probes it no more before the schedule's longest
        wait (the fault is shown)."""
        try:
            try:
                answered, retry_after = self.prober(provider)
                probed(
                    self.private_repo, provider, answered, retry_after, self.settings,
                    page_view=page_view,
                )  # fmt: skip
            except Exception as error:
                log.exception("probe of %s failed", provider)
                probe_faulted(self.private_repo, provider, f"{type(error).__name__}: {error}")
                return False
        except BaseException:
            self.held_back[provider] = time.monotonic() + max(self.settings.free_retry_seconds)
            raise
        return answered

    def publish(self, last_shown: dict[str, datetime]) -> None:
        """Publish the status of each book prepared now and what the owner should know of it
        (`trouble`), with the time: what the requests read."""
        statuses, messages, resumes = {}, [], []
        for book in self.chosen(last_shown):
            try:
                status = book_status(self.private_repo, book, self.settings, lexicon=self.lexicon)
            except Exception as error:  # the other books are published all the same
                log.exception("preparation status of %s failed", book)
                messages.append(f"The preparation status of {book} cannot be read: {error}.")
                continue
            statuses[status.book] = statuses[status.reader_book] = status.to_json()
            incomplete = _incomplete_messages(status)
            for message in incomplete:
                if message not in self._logged:
                    log.error(message)
                    self._logged.add(message)
            messages += [m for m in [*_messages(status), *incomplete] if m not in messages]
            if status.resume_at is not None:
                resumes.append(status.resume_at)
        self._resume_at = min(resumes, default=None)
        with self._guard:
            self._published = Published(datetime.now(UTC), statuses, messages)

    def status_of(self, book: str) -> tuple[dict, datetime] | None:
        """The published status of `book` (a source book or its retold copy) and when it was
        published; None when it is not prepared now (or nothing is published yet)."""
        with self._guard:
            published = self._published
        if published is None or book not in published.statuses:
            return None
        return published.statuses[book], published.time

    def trouble(self) -> list[str]:
        """What the owner should know, as last published: the thread not running, its faults,
        and of the books prepared now a ceiling nearly reached or reached, money waited for, the
        network waited for, each part of which some pieces stopped, with the first reason, and
        each piece made with something missing."""
        if self.inputs is None:
            return []
        with self._guard:
            faults, published, ended = dict(self._faults), self._published, self._ended
        messages = []
        if not self.running():
            why = ended or "its thread was not started"
            messages.append(f"The preparation is not running: {why}. A restart starts it.")
        messages += [f"The preparation's {what} failed: {fault}." for what, fault in faults.items()]
        if published is not None and published.messages:
            moment = published.time.isoformat(timespec="minutes")
            messages += [*published.messages, f"(The preparation's state at {moment} UTC.)"]
        return messages


def _messages(status: BookStatus) -> list[str]:
    """What the owner should know of the book of `status` (`Preparer.trouble`)."""
    book, messages = status.book, []
    if status.stop:
        messages.append(f"{spending_words.REACHED} Preparing {book} has stopped: {status.stop}.")
    for use in status.near_ceilings:
        if use.share < 1:
            messages.append(spending_words.near(use.what, use.spent, use.ceiling))
        elif not status.stop:
            messages.append(spending_words.reached(use.what, use.spent, use.ceiling))
    if status.term_list_replacing:
        messages.append(f"Preparing {book} waits: {status.term_list_replacing}.")
    if status.unanswered:
        messages.append(f"Preparing {book} waits: {status.unanswered}.")
    for waiting in status.network:
        if waiting.get("fault"):
            messages.append(
                f"Preparing {book} has stopped waiting for {waiting['provider']}: its "
                f"probe failed ({waiting['fault']}). `leveler prepare retry {book}` "
                "tries again."
            )
            continue
        messages.append(
            f"Preparing {book} waits for the network of {waiting['provider']} since "
            f"{waiting['since']} (UTC), {waiting['tries']} probes tried."
        )
    stopped: dict[tuple[str, bool], list] = {}
    held: dict[str, list] = {}
    pieces = [
        (part, f"chapter {chapter}", state)
        for part, states in status.chapter_states.items()
        for chapter, state in enumerate(states)
    ] + [
        (part, section.section_id, state)
        for section in status.sections
        for part, state in section.parts.items()
    ]
    for part, piece, state in pieces:
        if state.state == STOPPED:
            stopped.setdefault((part, state.by_ceiling), []).append((piece, state.reason))
        elif state.state == WAITING and state.held and not status.stop:
            held.setdefault(part, []).append((piece, state.reason))
    for (part, by_ceiling), these in stopped.items():
        piece, reason = these[0]
        messages.append(
            f"Preparing {book}: the {part} of {len(these)} pieces stopped, the first "
            f"({piece}) because {reason}. " + _remedy(book, part, by_ceiling)
        )
    for part, these in held.items():
        piece, reason = these[0]
        messages.append(
            f"Preparing {book}: the {part} of {len(these)} pieces waits for money, the first "
            f"({piece}): {reason}."
        )
    return messages


def _incomplete_messages(status: BookStatus) -> list[str]:
    """One message per piece that was made and is used with something missing."""
    return [
        f"The {part} of section {section.number} of {status.book} ({section.section_id}) is "
        f"incomplete: {state.reason}. The section can be read. `leveler prepare retry "
        f"{status.book}` takes this message away."
        for section in status.sections
        for part, state in section.parts.items()
        if state.incomplete
    ]


def _remedy(book: str, part: str, by_ceiling: bool) -> str:
    """What lets a stopped part go on."""
    if not by_ceiling:
        return f"`leveler prepare retry {book}` tries again."
    return (
        f"A higher ceiling lets it go on: `ceilings_usd[{part!r}]` in preparation/settings.py; "
        "nothing else does (`prepare retry` does not)."
    )
