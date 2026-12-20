"""Writing ahead of the reader: which chapter is next, and when the app starts a retelling."""

import json

import pytest

from leveler.app.settings import AppSettings
from leveler.app.write_ahead import SECTIONS_AHEAD, WriteAhead
from leveler.lanes.settings import LaneSettings
from leveler.rewrite.ahead import chapter_to_write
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


class Process:
    def __init__(self):
        self.exit_code = None

    def poll(self):
        return self.exit_code


def test_the_book_is_kept_one_section_past_the_longest_lead_ahead():
    assert SECTIONS_AHEAD == max(LaneSettings().lead_sections) + 1 == 7


def test_a_retelling_starts_while_fewer_than_seven_written_sections_follow(tmp_path):
    started = []

    def start(command, log):
        started.append((command, log))
        return Process()

    off = WriteAhead(AppSettings(private_repo=tmp_path), start)
    assert not off.reader_opened("story", 2, 3) and not started  # off unless a cost is set

    ahead = WriteAhead(AppSettings(private_repo=tmp_path, write_ahead_max_cost=2.0), start)
    assert not ahead.reader_opened("story", 0, 8)  # seven written sections follow it
    assert ahead.reader_opened("story", 1, 8)  # only six follow
    command, log = started[0]
    assert command[3:6] == ["rewrite", "next", "story"] and "2.0" in command
    assert log == tmp_path / "rewrites" / "story" / "write-ahead.log"
    assert not ahead.reader_opened("story", 2, 8)  # still running
    ahead.running["story"].exit_code = 1
    assert not ahead.reader_opened("story", 2, 8)  # it failed: not again for this section
    ahead.running["story"].exit_code = 0
    assert ahead.reader_opened("story", 2, 9)  # it was published: on to the one after
    ahead.running["story"].exit_code = 0
    assert not ahead.reader_opened("story", 2, 10)  # seven ahead again
    assert ahead.reader_opened("story", 4, 10) and len(started) == 3  # the reader moved on
