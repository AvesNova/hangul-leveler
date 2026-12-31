"""Files that stay usable when their writer is stopped at any moment (leveler/stored.py)."""

import json
import os
import threading

import pytest

from leveler import stored
from leveler.stored import FoldedLog, append_jsonl, read_jsonl, write_whole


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


def numbers_in(path) -> FoldedLog[list[int]]:
    """The numbers `n` of a log's records; one that is negative is refused."""

    def take(numbers: list[int], record: dict) -> None:
        if record["n"] < 0:
            raise ValueError("refused")
        numbers.append(record["n"])

    return FoldedLog(path, list, take)


@pytest.fixture
def bytes_read(monkeypatch) -> list[int]:
    """How many bytes each reading of a log took."""
    sizes = []

    def counted(data, path):
        sizes.append(len(data))
        return complete_lines(data, path)

    complete_lines = stored.complete_lines
    monkeypatch.setattr(stored, "complete_lines", counted)
    return sizes


def test_a_folded_log_reads_only_what_was_added(tmp_path, bytes_read):
    path = tmp_path / "log.jsonl"
    log = numbers_in(path)
    assert log.current() == []  # no file yet
    for n in range(100):
        append_jsonl(path, {"n": n})
    kept = log.current()
    assert kept == list(range(100)) and bytes_read.pop() == path.stat().st_size
    before = path.stat().st_size
    append_jsonl(path, {"n": 100})
    append_jsonl(path, {"n": 101})
    assert log.current() is kept and kept == list(range(102))
    assert log.current() is kept
    assert bytes_read == [path.stat().st_size - before]
    log.append({"n": 102})  # its own line it need not read at all
    assert log.current() is kept and kept == list(range(103)) and len(bytes_read) == 1
    assert read_jsonl(path) == [{"n": n} for n in range(103)]


@pytest.mark.parametrize("numbers", [[7], [7, 8, 9], [7, 8, 9, 10]])
@pytest.mark.parametrize("way", ["written over", "replaced"])
def test_a_log_that_was_written_anew_is_read_again_whole(tmp_path, numbers, way):
    path = tmp_path / "log.jsonl"
    log = numbers_in(path)
    for n in (1, 2, 3):
        log.append({"n": n})
    text = "".join(f'{{"n": {n}}}\n' for n in numbers)  # shorter, as long and longer
    if way == "replaced":
        write_whole(path, text)
    else:
        path.write_text(text)
        os.utime(path, ns=(1, 1))  # another time, however coarse the clock of the files is
    assert log.current() == numbers
    path.unlink()
    assert log.current() == []
    log.append({"n": 5})
    assert log.current() == [5]


def test_half_a_line_waits_until_it_is_whole_or_set_aside(tmp_path, capsys):
    path = tmp_path / "log.jsonl"
    log = numbers_in(path)
    log.append({"n": 1})
    with path.open("a") as file:
        file.write('{"n": ')
    assert log.current() == [1] and log.current() == [1]
    assert capsys.readouterr().err.count("incomplete last line") == 1  # said once, not every look
    with path.open("a") as file:
        file.write("2}\n")
    assert log.current() == [1, 2]
    with path.open("a") as file:
        file.write('{"n": 3')
    log.append({"n": 4})
    assert log.current() == [1, 2, 4] and read_jsonl(path) == [{"n": 1}, {"n": 2}, {"n": 4}]


@pytest.mark.parametrize("line", ["not json", '{"n": -1}', '{"other": 1}'])
def test_a_line_that_cannot_be_taken_in_raises_at_every_look(tmp_path, line):
    path = tmp_path / "log.jsonl"
    log = numbers_in(path)
    log.append({"n": 1})
    whole = path.read_text()
    path.write_text(whole + line + '\n{"n": 2}\n')
    for _ in range(3):
        with pytest.raises((ValueError, KeyError)):
            log.current()
    with pytest.raises((ValueError, KeyError)):
        log.append({"n": 3})
    assert path.read_text() == whole + line + '\n{"n": 2}\n'
    path.write_text(whole)
    assert log.current() == [1]


def test_a_record_that_is_refused_or_not_written_leaves_the_log_as_it_was(tmp_path, monkeypatch):
    path = tmp_path / "log.jsonl"
    log = numbers_in(path)
    log.append({"n": 1})
    with pytest.raises(ValueError, match="refused"):
        log.append({"n": -1})
    with monkeypatch.context() as full_disk, pytest.raises(ZeroDivisionError):
        full_disk.setattr(stored, "append_jsonl", lambda *_: 1 / 0)
        log.append({"n": 2})
    assert log.current() == [1] and read_jsonl(path) == [{"n": 1}]


def test_a_line_another_process_wrote_just_before_comes_first(tmp_path, monkeypatch):
    path = tmp_path / "log.jsonl"
    log = numbers_in(path)
    log.append({"n": 1})

    def after_another(path, record):
        append_jsonl(path, {"n": 2})
        return append_jsonl(path, record)

    monkeypatch.setattr(stored, "append_jsonl", after_another)
    log.append({"n": 3})
    assert log.current() == [1, 2, 3]
