"""Backups in the background, what the app gives them to save, and what the home page says."""

import threading
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from leveler.app.backup import BOOKS, LEARNER_LOGS, BackupReport
from leveler.app.backup_scheduler import BackgroundBackup
from leveler.app.main import create_app
from leveler.app.settings import AppSettings
from test_backup import Private, git

pytestmark = pytest.mark.usefixtures("no_results_computed")

ALL_WELL = BackupReport(done=["pushed"])


def waiting_backup():
    """A backup function that waits until it is released, and its events."""
    started, release = threading.Event(), threading.Event()

    def backup(repo, logs):
        started.set()
        release.wait(10)
        return ALL_WELL

    return backup, started, release


def test_a_backup_runs_off_the_calling_thread_and_requests_return_at_once(tmp_path):
    function, started, release = waiting_backup()
    backup = BackgroundBackup(tmp_path, (), None, function)
    backup.request()  # returns although the backup is still blocked
    assert started.wait(10) and backup.status().state == "running"
    release.set()
    assert backup.wait_until_idle(10)
    assert backup.status().state == "done" and backup.status().message == "pushed"
    assert backup.status().trouble() == []


def test_backups_are_serialised_and_a_request_during_one_runs_it_again(tmp_path):
    running, overlaps, calls = [], [], []
    started, release = threading.Event(), threading.Event()

    def backup_function(repo, logs):
        running.append(1)
        overlaps.append(len(running) > 1)
        calls.append(1)
        started.set()
        release.wait(10)
        running.pop()
        return ALL_WELL

    backup = BackgroundBackup(tmp_path, (), None, backup_function)
    backup.request()
    assert started.wait(10)
    backup.request()  # answers arrived meanwhile
    backup.request()
    release.set()
    assert backup.wait_until_idle(10)
    assert len(calls) == 2 and not any(overlaps)


def test_an_unforeseen_error_is_reported_and_keeps_the_times_of_the_last_saves(tmp_path):
    reports = iter([replace(ALL_WELL, last_saved={LEARNER_LOGS: "2026-12-02T10:00:00+00:00"})])
    backup = BackgroundBackup(tmp_path, (), None, lambda repo, logs: next(reports))
    for _ in range(2):
        backup.request()
        assert backup.wait_until_idle(10)
    status = backup.status()
    assert status.state == "failed" and "stopped before it was done" in status.message
    assert "2026-12-0" in status.trouble()[-1]


def test_trouble_stays_shown_while_the_next_backup_runs(tmp_path):
    function, started, release = waiting_backup()
    functions = iter([lambda repo, logs: BackupReport(problems=["no network"]), function])
    backup = BackgroundBackup(tmp_path, (), None, lambda *inputs: next(functions)(*inputs))
    backup.request()
    assert backup.wait_until_idle(10)
    backup.request()
    assert started.wait(10) and backup.status().trouble()[0] == "no network"
    release.set()
    assert backup.wait_until_idle(10) and backup.status().trouble() == []


def test_the_periodic_backup_runs_at_the_start_and_at_every_interval_until_stopped(tmp_path):
    calls, third = [], threading.Event()

    def backup_function(repo, logs):
        calls.append(1)
        if len(calls) == 3:
            third.set()
        return ALL_WELL

    backup = BackgroundBackup(tmp_path, (), 0.02, backup_function)
    backup.start_periodic()
    assert third.wait(10)
    backup.stop(final_backup=False)
    backup._timer.join(10)
    backup.wait_until_idle(10)
    count = len(calls)
    backup.stop(final_backup=True)  # and one more when the server exits
    assert len(calls) == count + 1


# --- in the app --------------------------------------------------------------


@pytest.fixture
def private(tmp_path) -> Private:
    return Private(tmp_path)


@pytest.fixture
def app_settings(lexicon_path, learner_args, tmp_path, private) -> AppSettings:
    return AppSettings(
        lexicon=lexicon_path,
        observations=private.log,
        facts=Path(learner_args[3]),
        cache_dir=tmp_path / "cache",
        private_repo=private.root,
        bootstrap_repetitions=3,
        backup_on_shutdown=True,
        prepare_plans_on_startup=False,
        backup_interval_seconds=None,
    )


def test_the_app_saves_logs_quiz_plans_and_books_on_request_and_at_shutdown(app_settings, private):
    with TestClient(create_app(app_settings)) as client:
        reading = client.app.state.reader.reading_log.path
        reading.parent.mkdir(exist_ok=True)
        reading.write_text('{"id": "page-a"}\n', encoding="utf-8")
        private.write("learner/quiz_session_plans/s1.json", "{}")
        private.write("rewrites/story/ledger.jsonl", "{}\n")
        private.answer()
        assert client.post("/backup").status_code == 202
        client.app.state.backup.wait_until_idle(30)
        message = client.get("/backup/status").json()["message"]
        assert "1 new answers" in message and "1 new events" in message
        assert private.saved("rewrites/story/ledger.jsonl") == "{}\n"
        assert private.saved("learner/quiz_session_plans/s1.json") == "{}"
        assert "Last change saved" not in client.get("/").text
        reading.write_text('{"id": "page-a"}\n{"id": "page-b"}\n', encoding="utf-8")
    assert private.saved("reader/events.jsonl") == reading.read_text(encoding="utf-8")


def test_the_home_page_says_what_was_not_saved_and_when_each_kind_last_was(app_settings, private):
    private.refuse_files_over(500)
    private.write("books/story/book.md", "x" * 600)
    with TestClient(create_app(app_settings)) as client:
        client.post("/backup")
        client.app.state.backup.wait_until_idle(30)
        page = client.get("/").text
        assert "New books and rewrites are on this laptop only" in page and "rejected" not in page
        assert f"Last change saved to GitHub: {LEARNER_LOGS}: 20" in page
        assert f"; {BOOKS}: 20" in page
        private.write("books/story/book.md", "# two\n")
        client.post("/backup")
        client.app.state.backup.wait_until_idle(30)
        assert "GitHub" not in client.get("/").text
    assert git(private.remote, "show", "main:books/story/book.md") == "# two"
