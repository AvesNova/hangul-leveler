"""The server's side of the preparation (app/preparer.py): its thread, and how it probes the
providers waited for."""

import threading
import time

import pytest

from leveler.app.preparer import Preparer
from leveler.app.settings import AppSettings
from leveler.preparation.books import RETOLD, BookChoice, write_choice
from leveler.preparation.retry import (
    network_failed,
    network_state,
    probed,
    schedule_from_the_start,
    stop_waiting,
)
from leveler.preparation.settings import PreparationSettings
from leveler.rewrite.step_settings import step_settings_path
from private_repo import answer_read_before, current_format_repo

BOOK = "story"
SETTINGS = PreparationSettings()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path / "temporary"))
    (tmp_path / "temporary").mkdir()
    repo = current_format_repo(tmp_path / "external")
    (repo / "books" / BOOK).mkdir(parents=True)
    write_choice(repo / "books" / BOOK, BookChoice(RETOLD, wanted=True))
    answer_read_before(repo, BOOK)
    return repo


def preparer_of(repo, prober, monkeypatch) -> tuple[Preparer, list[str]]:
    """A preparer whose checks are only noted."""
    checked: list[str] = []
    preparer = Preparer(AppSettings(private_repo=repo, prepare_books=True), prober=prober)
    monkeypatch.setattr(preparer, "_check", lambda book, page_view, shown: checked.append(book))
    return preparer, checked


def test_a_probe_that_fails_other_than_as_a_request_stops_the_waiting_with_its_reason(
    repo, monkeypatch
):
    asked = []

    def faulty(provider):
        asked.append(provider)
        raise RuntimeError("no API key in the environment")

    preparer, checked = preparer_of(repo, faulty, monkeypatch)
    network_failed(repo, BOOK, "anthropic", None, SETTINGS)
    schedule_from_the_start(repo)  # due now
    preparer.probe_due({})
    state = network_state(repo, "anthropic")
    assert "no API key" in state.fault and asked == ["anthropic"]
    preparer.probe_due({})
    preparer.page_view(BOOK, {})
    assert asked == ["anthropic"]  # not probed again, every second or on a page view
    stop_waiting(repo, BOOK)  # `leveler prepare retry`
    assert network_state(repo, "anthropic") is None


def test_a_page_view_probes_at_most_every_30_seconds_and_keeps_the_schedule(repo, monkeypatch):
    asked = []

    def offline(provider):
        asked.append(provider)
        return False, None

    preparer, checked = preparer_of(repo, offline, monkeypatch)
    before = network_failed(repo, BOOK, "anthropic", None, SETTINGS)
    for _ in range(6):  # six page turns while offline
        preparer.page_view(BOOK, {})
    after = network_state(repo, "anthropic")
    assert asked == ["anthropic"] and checked == [BOOK] * 6
    assert (after.tries, after.next_try) == (before.tries, before.next_try)


def test_after_a_sleep_the_schedule_starts_again_from_its_fast_end(repo):
    network_failed(repo, BOOK, "anthropic", None, SETTINGS)
    for _ in range(6):
        probed(repo, "anthropic", False, None, SETTINGS)
    state = network_state(repo, "anthropic")
    assert state.tries == 6  # the next probe is about an hour away
    schedule_from_the_start(repo)
    again = network_state(repo, "anthropic")
    assert again.tries == 0 and again.next_try < state.next_try


def test_the_thread_takes_page_views_without_waiting_and_shows_what_failed(repo, monkeypatch):
    preparer, _ = preparer_of(repo, lambda provider: (True, None), monkeypatch)
    release = threading.Event()

    def slow_and_failing(book, last_shown):
        release.wait(5)
        raise OSError("the disk is full")

    monkeypatch.setattr(preparer, "started", lambda last_shown: None)
    monkeypatch.setattr(preparer, "page_view", slow_and_failing)
    monkeypatch.setattr(preparer, "probe_due", lambda last_shown: None)
    preparer.start(lambda: {}, look_seconds=0.01)
    began = time.monotonic()
    preparer.page_shown(BOOK)  # what a request does
    assert time.monotonic() - began < 2  # far from the 5 seconds of the check
    release.set()
    deadline = time.monotonic() + 5
    while not preparer.faults and time.monotonic() < deadline:
        time.sleep(0.01)
    preparer.stop()
    assert preparer.faults == {f"check of {BOOK}": "OSError: the disk is full"}
    assert preparer._thread is None


def test_a_step_that_exits_is_shown_and_the_thread_goes_on(repo, monkeypatch):
    preparer, _ = preparer_of(repo, lambda provider: (True, None), monkeypatch)
    probes = []

    def exiting(book, last_shown):
        raise SystemExit("stopped by a library")

    monkeypatch.setattr(preparer, "started", lambda last_shown: None)
    monkeypatch.setattr(preparer, "page_view", exiting)
    monkeypatch.setattr(preparer, "probe_due", lambda last_shown: probes.append(1))
    preparer.start(lambda: {}, look_seconds=0.01)
    preparer.page_shown(BOOK)
    deadline = time.monotonic() + 5
    while (not preparer.faults or len(probes) < 3) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert preparer.running()  # the thread went on
    preparer.stop()
    assert preparer.faults == {f"check of {BOOK}": "SystemExit: stopped by a library"}


def test_a_thread_that_ended_is_shown_with_why(repo, monkeypatch):
    preparer, _ = preparer_of(repo, lambda provider: (True, None), monkeypatch)
    (message,) = preparer.trouble()
    assert message.startswith("The preparation is not running: its thread was not started")

    def broken(*arguments):
        raise MemoryError("no room")

    monkeypatch.setattr(preparer, "_loop", broken)
    preparer.start(lambda: {}, look_seconds=0.01)
    preparer._thread.join(5)
    (message,) = preparer.trouble()
    assert message == "The preparation is not running: MemoryError: no room. A restart starts it."


def test_requests_read_what_the_thread_published_and_compute_nothing(repo, monkeypatch):
    from leveler.app import preparer as preparer_module

    preparer, _ = preparer_of(repo, lambda provider: (True, None), monkeypatch)
    statuses = []

    class Status:
        book, reader_book, stop, network, chapter_states, sections = (
            BOOK, f"{BOOK}-rewrite", "the reader's ceiling is reached", [], {}, [],
        )  # fmt: skip
        resume_at = term_list_replacing = unanswered = None
        near_ceilings = []

        def to_json(self):
            return {"book": BOOK}

    def status_of(private_repo, book, settings, lexicon):
        statuses.append(book)
        return Status()

    monkeypatch.setattr(preparer_module, "book_status", status_of)
    assert preparer.status_of(BOOK) is None  # nothing published yet
    preparer.publish({})
    assert statuses == [BOOK]
    monkeypatch.setattr(preparer, "running", lambda: True)
    messages = preparer.trouble()
    assert messages[0] == (
        f"SPENDING LIMIT REACHED. Preparing {BOOK} has stopped: the reader's ceiling is reached."
    )
    assert messages[1].startswith("(The preparation's state at ")
    status, published = preparer.status_of(f"{BOOK}-rewrite")
    assert status == {"book": BOOK} and published.tzinfo is not None
    assert statuses == [BOOK]  # read, not computed again


def test_a_probe_whose_state_cannot_be_changed_is_not_repeated_every_second(repo, monkeypatch):
    from leveler.app import preparer as preparer_module

    asked = []

    def answering(provider):
        asked.append(provider)
        return False, None

    preparer, _ = preparer_of(repo, answering, monkeypatch)
    network_failed(repo, BOOK, "anthropic", None, SETTINGS)
    schedule_from_the_start(repo)

    def unwritable(*arguments, **options):
        raise OSError("read-only file system")

    monkeypatch.setattr(preparer_module, "probed", unwritable)
    preparer.probe_due({})  # the probe's outcome cannot be written: the waiting stops instead
    assert "read-only" in network_state(repo, "anthropic").fault
    stop_waiting(repo, BOOK)
    network_failed(repo, BOOK, "anthropic", None, SETTINGS)
    schedule_from_the_start(repo)
    monkeypatch.setattr(preparer_module, "probe_faulted", unwritable)
    with pytest.raises(OSError):  # the thread's guard shows it
        preparer.probe_due({})
    for _ in range(5):
        preparer.probe_due({})  # every second, by the thread
    assert asked == ["anthropic", "anthropic"]  # this thread probes it no more for now


class _Status:
    """A book's status as `book_status` gives it, for the thread's tests."""

    def __init__(self, resume_at=None):
        self.book, self.reader_book, self.stop, self.network = BOOK, f"{BOOK}-rewrite", None, []
        self.chapter_states, self.sections, self.resume_at = {}, [], resume_at
        self.term_list_replacing = self.unanswered = None
        self.near_ceilings = []

    def to_json(self):
        return {"book": BOOK}


def _thread_with(preparer, monkeypatch, statuses, last_shown=dict):
    from leveler.app import preparer as preparer_module

    checks = []

    def status_of(private_repo, book, settings, lexicon):
        return statuses.pop(0) if len(statuses) > 1 else statuses[0]

    published = []
    publish = preparer.publish
    monkeypatch.setattr(preparer_module, "book_status", status_of)
    monkeypatch.setattr(preparer, "started", lambda shown: checks.append(1))
    monkeypatch.setattr(preparer, "probe_due", lambda shown: None)
    monkeypatch.setattr(preparer, "publish", lambda shown: (published.append(1), publish(shown)))
    preparer.start(last_shown, look_seconds=0.01, publish_seconds=0.01)
    return checks, published


def _until(condition) -> None:
    deadline = time.monotonic() + 5
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)


def test_work_waiting_for_money_is_checked_when_the_window_has_room(repo, monkeypatch):
    from datetime import UTC, datetime, timedelta

    preparer, _ = preparer_of(repo, lambda provider: (True, None), monkeypatch)
    soon = datetime.now(UTC) + timedelta(seconds=0.2)
    checks, _ = _thread_with(preparer, monkeypatch, [_Status(soon), _Status()])
    _until(lambda: len(checks) == 2)
    preparer.stop()
    assert len(checks) == 2  # at startup, then at the time the held work goes on


def test_the_status_is_published_when_something_changed_or_while_the_reader_reads(
    repo, monkeypatch
):
    from datetime import UTC, datetime

    preparer, _ = preparer_of(repo, lambda provider: (True, None), monkeypatch)
    _, published = _thread_with(preparer, monkeypatch, [_Status()])
    _until(lambda: published)
    time.sleep(0.2)  # nobody reads, nothing changes
    assert len(published) == 1
    log = repo / "rewrites" / BOOK / "preparation.log"
    log.parent.mkdir(parents=True)
    log.write_text("ended work\n")  # a work process ended
    _until(lambda: len(published) == 2)
    time.sleep(0.1)
    assert len(published) == 2
    settings = step_settings_path(repo)
    settings.parent.mkdir(exist_ok=True)
    settings.write_text("{}")  # the owner changed the step settings
    _until(lambda: len(published) == 3)
    time.sleep(0.1)
    preparer.stop()
    assert len(published) == 3
    reading = {BOOK: datetime.now(UTC)}  # a page was shown just now
    preparer, _ = preparer_of(repo, lambda provider: (True, None), monkeypatch)
    _, published = _thread_with(preparer, monkeypatch, [_Status()], lambda: reading)
    _until(lambda: len(published) >= 3)
    preparer.stop()
    assert len(published) >= 3  # every `publish_seconds` while the reader reads
