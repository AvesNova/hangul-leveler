"""Files that stay usable when their writer is stopped at any moment (leveler/stored.py)."""

import json
import threading

import pytest

from leveler.stored import append_jsonl, read_jsonl, write_whole


def test_a_whole_file_replaces_the_old_one_and_leaves_no_temporary_file(tmp_path):
    path = tmp_path / "state.json"
    write_whole(path, "first\n")
    write_whole(path, "second\n")
    assert path.read_text() == "second\n"
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"]


def test_a_writer_stopped_before_the_rename_leaves_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    write_whole(path, "old\n")

    def stopped(self, target):
        raise KeyboardInterrupt

    monkeypatch.setattr(type(path), "replace", stopped)
    with pytest.raises(KeyboardInterrupt):
        write_whole(path, "new, but never renamed\n")
    assert path.read_text() == "old\n"


def test_records_are_appended_and_read_back_in_order(tmp_path):
    path = tmp_path / "log.jsonl"
    assert read_jsonl(path) == []
    # U+2028 is a line break to `str.splitlines` but not to a JSON-lines log
    records = [{"n": 1, "text": "가 나"}, {"n": 2, "text": "x" * 200_000}]
    for record in records:
        append_jsonl(path, record)
    assert read_jsonl(path) == records


def test_half_a_line_left_by_a_stopped_writer_is_left_out_then_set_aside(tmp_path, capsys):
    path = tmp_path / "log.jsonl"
    append_jsonl(path, {"n": 1})
    half = json.dumps({"n": 2, "text": "잘린"}, ensure_ascii=False)[:-7]
    with path.open("ab") as file:  # a writer killed in the middle of its line
        file.write(half.encode("utf-8"))

    assert read_jsonl(path) == [{"n": 1}]  # reading changes nothing
    assert "incomplete last line" in capsys.readouterr().err
    assert path.read_bytes().endswith(half.encode("utf-8"))

    append_jsonl(path, {"n": 3})  # the next record is not glued to the half line
    assert "moved to log.jsonl.incomplete" in capsys.readouterr().err
    assert read_jsonl(path) == [{"n": 1}, {"n": 3}]
    assert (tmp_path / "log.jsonl.incomplete").read_text(encoding="utf-8") == half + "\n"
    assert capsys.readouterr().err == ""  # a whole log is read without a note


def test_a_log_that_is_only_half_a_line_is_set_aside_whole(tmp_path):
    path = tmp_path / "log.jsonl"
    path.write_text('{"n": ')
    append_jsonl(path, {"n": 1})
    assert read_jsonl(path) == [{"n": 1}]
    assert (tmp_path / "log.jsonl.incomplete").read_text() == '{"n": \n'


def test_a_complete_line_that_is_not_json_raises(tmp_path):
    path = tmp_path / "log.jsonl"
    path.write_text('{"n": 1}\nnot json\n{"n": 2}\n')
    with pytest.raises(json.JSONDecodeError):
        read_jsonl(path)


def test_lines_appended_from_many_threads_stay_whole(tmp_path):
    path = tmp_path / "log.jsonl"
    text = "긴 줄 " * 5000  # longer than one buffered write

    def write(worker: int) -> None:
        for number in range(20):
            append_jsonl(path, {"worker": worker, "number": number, "text": text})

    threads = [threading.Thread(target=write, args=(worker,)) for worker in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    records = read_jsonl(path)
    assert len(records) == 160 and all(record["text"] == text for record in records)
    assert not (tmp_path / "log.jsonl.incomplete").exists()
