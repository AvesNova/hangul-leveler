"""Writing ahead of the reader: which chapter is next, and when the app starts a retelling."""

import json
import os
import subprocess
import sys
import time

import pytest

from leveler.app.settings import AppSettings
from leveler.app.write_ahead import (
    RESTART_WAIT_SECONDS,
    SECTIONS_AHEAD,
    WriteAhead,
    start_process,
)
from leveler.lanes.settings import LaneSettings
from leveler.rewrite.ahead import chapter_to_write, note_nothing_to_write
from leveler.rewrite.run import start_run


def test_next_chapter_is_the_unfinished_one_then_the_one_after():
    sections = {0: ["a"], 1: ["b", "c"], 2: ["d"]}
    assert chapter_to_write(set(), 3, sections.__getitem__, set()) == 0
    assert chapter_to_write({0, 1}, 3, sections.__getitem__, {"a", "b"}) == 1
    assert chapter_to_write({0, 1}, 3, sections.__getitem__, {"a", "b", "c"}) == 2
    assert chapter_to_write({0, 1, 2}, 3, sections.__getitem__, {"a", "b", "c", "d"}) is None


def test_a_reading_run_keeps_going_when_its_settings_change(tmp_path):
    start_run(tmp_path, {"book": "story", "prompt_version": "a", "budget": {"caps": (1, 2)}})
    start_run(tmp_path, {"book": "story", "prompt_version": "a", "budget": {"caps": (1, 2)}})
    with pytest.raises(SystemExit, match="different prompt_version"):
        start_run(tmp_path, {"book": "story", "prompt_version": "b", "budget": {"caps": (1, 2)}})
    changed = {"book": "story", "prompt_version": "b", "budget": {"caps": (1, 2)}}
    start_run(tmp_path, changed, settings_may_change=True)
    assert json.loads((tmp_path / "config.json").read_text())["prompt_version"] == "b"
    assert json.loads((tmp_path / "config-history.jsonl").read_text())["prompt_version"] == "a"


def test_a_run_resumes_when_its_config_has_a_setting_that_no_longer_exists(tmp_path):
    start_run(tmp_path, {"book": "story", "rounds": 3})
    start_run(tmp_path, {"book": "story"})  # no SystemExit: `rounds` is not compared
    assert not (tmp_path / "config-history.jsonl").exists()


def test_the_book_is_kept_one_section_past_the_longest_lead_ahead():
    assert SECTIONS_AHEAD == max(LaneSettings().lead_sections) + 1 == 7


def test_a_writer_starts_while_fewer_than_seven_written_sections_follow(tmp_path):
    started = []
    at_work = []

    def start(command, log):
        started.append((command, log))

    def writer_at_work(run_dir):
        assert run_dir == tmp_path / "rewrites" / "story" / "reading"
        return bool(at_work)

    off = WriteAhead(AppSettings(private_repo=tmp_path), start, writer_at_work)
    assert not off.reader_opened("story", 2, 3) and not started  # off unless a cost is set

    settings = AppSettings(private_repo=tmp_path, write_ahead_max_cost=2.0)
    ahead = WriteAhead(settings, start, writer_at_work)
    assert not ahead.reader_opened("story", 0, 8)  # seven written sections follow it
    assert ahead.reader_opened("story", 1, 8)  # only six follow
    command, log = started[0]
    assert command[3:6] == ["rewrite", "next", "story"] and "2.0" in command
    assert log == tmp_path / "rewrites" / "story" / "write-ahead.log"
    assert not ahead.reader_opened("story", 2, 8)  # it ended without a section: not at once
    at_work.append(True)
    assert not ahead.reader_opened("story", 2, 9)  # a section came, but a writer is at work
    at_work.clear()
    assert ahead.reader_opened("story", 2, 9)  # the writer is done: on to the one after
    assert not ahead.reader_opened("story", 2, 9)  # not twice for the same count
    assert not ahead.reader_opened("story", 2, 10)  # seven ahead again
    assert ahead.reader_opened("story", 4, 10) and len(started) == 3  # the reader moved on


def test_a_writer_that_published_nothing_is_started_again_three_times_then_no_more(tmp_path):
    started, now = [], [1000.0]
    settings = AppSettings(private_repo=tmp_path, write_ahead_max_cost=2.0)
    ahead = WriteAhead(
        settings, lambda command, log: started.append(command), lambda run: False, lambda: now[0]
    )
    log = tmp_path / "rewrites" / "story" / "write-ahead.log"
    assert RESTART_WAIT_SECONDS == (60.0, 600.0, 3600.0)

    assert ahead.reader_opened("story", 2, 8)
    for wait in RESTART_WAIT_SECONDS:  # each start no sooner than its wait after the one before
        now[0] += wait - 1
        assert not ahead.reader_opened("story", 2, 8)
        now[0] += 1
        assert ahead.reader_opened("story", 2, 8)
    assert len(started) == 4 and ahead.trouble() == []
    assert "ended without publishing it: start 4 of 4" in log.read_text()

    now[0] += 10 * 3600  # the fourth ended without the section too: stopped, and said
    assert not ahead.reader_opened("story", 2, 8)
    assert not ahead.reader_opened("story", 3, 8)
    (message,) = ahead.trouble()
    assert "story has stopped: 4 writers in a row ended without publishing section 9" in message
    assert log.read_text().count("has stopped") == 1  # written once, not at every check

    assert ahead.reader_opened("story", 3, 9)  # the section came some other way: on again
    assert len(started) == 5 and ahead.trouble() == []


def test_a_writer_that_found_nothing_to_write_is_not_started_again(tmp_path):
    started, now = [], [0.0]
    settings = AppSettings(private_repo=tmp_path, write_ahead_max_cost=2.0)
    ahead = WriteAhead(
        settings, lambda command, log: started.append(command), lambda run: False, lambda: now[0]
    )
    assert ahead.reader_opened("story", 7, 8)
    note_nothing_to_write(tmp_path / "rewrites" / "story" / "reading", 8)  # the book is finished
    now[0] += 24 * 3600
    assert not ahead.reader_opened("story", 7, 8)
    assert len(started) == 1 and ahead.trouble() == []


def test_the_write_ahead_command_writes_until_the_buffer_is_full(tmp_path):
    ahead = WriteAhead(
        AppSettings(private_repo=tmp_path, write_ahead_max_cost=2.0), lambda *a: None
    )
    command = ahead.command("story")
    position = command.index("--until-ahead")
    assert command[position - 3 : position + 2] == [
        "rewrite",
        "next",
        "story",
        "--until-ahead",
        "7",
    ]
    assert "--direct" not in command  # batch calls are the write-ahead's behaviour


def test_the_write_ahead_starts_for_the_book_last_shown_when_the_server_starts(tmp_path):
    from datetime import UTC, datetime

    from leveler.app.reader import Reader, start_write_ahead_from_last_shown
    from leveler.books.rewritten import REWRITE_FILE
    from test_reading_log import shown_event

    for slug in ("story", "story-rewrite"):
        folder = tmp_path / "books" / slug
        folder.mkdir(parents=True)
        (folder / "book.md").write_text("# 책\n\n가나다.\n", encoding="utf-8")
    info = {"source_book": "story", "sections": [{"id": f"ch00-s0{n}-x"} for n in range(3)]}
    (tmp_path / "books" / "story-rewrite" / REWRITE_FILE).write_text(json.dumps(info))
    settings = AppSettings(private_repo=tmp_path, write_ahead_max_cost=2.0)
    started = []
    ahead = WriteAhead(
        settings, lambda command, log: started.append(command), lambda run_dir: False
    )
    reader = Reader(settings)
    assert not start_write_ahead_from_last_shown(reader, ahead)  # nothing shown yet

    log = tmp_path / "reader" / "events.jsonl"
    log.parent.mkdir()
    events = [
        shown_event(book="story-rewrite", chapter=1, time=datetime(2026, 12, 2, tzinfo=UTC)),
        shown_event(book="story-rewrite", chapter=0, time=datetime(2026, 12, 1, tzinfo=UTC)),
    ]
    log.write_text("".join(e.model_dump_json(exclude_none=True) + "\n" for e in events))
    reader = Reader(settings)
    assert start_write_ahead_from_last_shown(reader, ahead)
    assert started[0][3:6] == ["rewrite", "next", "story"]


def test_a_detached_writer_is_not_our_child_and_gets_the_log_and_the_environment(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("LEVELER_TEST_VALUE", "kept-unchanged")
    log = tmp_path / "logs" / "write-ahead.log"
    log.parent.mkdir()
    log.write_text("earlier line\n")
    program = (
        "import os, time\n"
        "print('marker', os.getpid(), os.getppid(), os.getsid(0), "
        "os.environ['LEVELER_TEST_VALUE'], flush=True)\n"
        "time.sleep(0.5)\n"
    )
    start_process([sys.executable, "-c", program], log)
    deadline = time.time() + 30
    while "marker" not in log.read_text() and time.time() < deadline:
        time.sleep(0.05)
    lines = log.read_text().splitlines()
    assert lines[0] == "earlier line"  # appended, not overwritten
    _, pid, parent, session, value = lines[1].split()
    try:
        assert int(parent) != os.getpid()  # not our child
        assert int(session) == int(pid) != os.getsid(0)  # a session of its own
        assert value == "kept-unchanged"
        # no ancestor of the writer is this process
        ancestor = int(parent)
        while ancestor > 1:
            assert ancestor != os.getpid()
            ancestor = int(
                subprocess.run(
                    ["ps", "-o", "ppid=", "-p", str(ancestor)], capture_output=True, text=True
                ).stdout.strip()
                or 0
            )
    finally:
        try:
            os.kill(int(pid), 15)
        except ProcessLookupError:
            pass
