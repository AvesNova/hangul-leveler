"""`rewrite mend-quotes`: lost quotation marks put back into unread sections, with a fake model."""

import argparse
import json
import re
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from call_logs import logged_calls
from leveler.books.rewritten import REWRITE_FILE
from leveler.preparation.locks import working_on
from leveler.preparation.parts import RETELLING
from leveler.rewrite import cli, mend, roles
from leveler.rewrite import library as library_module
from leveler.rewrite.ahead import greatest_shown_chapter
from leveler.rewrite.mend import apply_reply, candidate_ids, mended_record, reply_problem
from leveler.rewrite.providers import FakeProvider
from leveler.rewrite.run import SECTIONS_FILE, read_records
from leveler.stored import append_jsonl
from test_reading_log import shown_event

BOOK = "story"
SPOKEN_SOURCE = "“안녕, 친구.” 민지가 말했다."
SPOKEN_LOST = "안녕, 친구. 민지가 말했다."
SPOKEN_MENDED = "“안녕, 친구.” 민지가 말했다."
PLAIN = "비가 왔다."


def _entry(number: int, text: str) -> dict:
    return {"paragraph": number, "text": text}


def test_a_reply_that_only_puts_marks_back_is_accepted():
    paragraphs = [PLAIN, SPOKEN_LOST, "그가 “가자” 라고 말했다"]
    reply = {"paragraphs": [_entry(2, SPOKEN_MENDED), _entry(3, "그가 “가자” 라고 말했다")]}
    assert reply_problem(reply, paragraphs, [1, 2]) is None
    assert apply_reply(paragraphs, reply) == [PLAIN, SPOKEN_MENDED, "그가 “가자” 라고 말했다"]
    straight = {"paragraphs": [_entry(2, '"안녕, 친구." 민지가 말했다.')]}
    assert reply_problem(straight, paragraphs, [1]) is None


@pytest.mark.parametrize(
    "entries",
    [
        [_entry(2, SPOKEN_MENDED.replace("친구", "동무"))],  # a changed word
        [_entry(2, SPOKEN_MENDED.replace(" 민지", "  민지"))],  # a changed space
        [_entry(2, SPOKEN_MENDED.replace("말했다.", "말했다"))],  # a removed full stop
        [],  # a missing paragraph
        [_entry(2, SPOKEN_MENDED), _entry(1, PLAIN)],  # an extra paragraph number
        [_entry(2, SPOKEN_MENDED), _entry(2, SPOKEN_MENDED)],  # a repeated paragraph number
        [_entry(3, SPOKEN_MENDED)],  # the wrong number
    ],
)
def test_a_reply_that_changes_more_or_misses_is_rejected_whole(entries):
    paragraphs = [PLAIN, SPOKEN_LOST]
    assert reply_problem({"paragraphs": entries}, paragraphs, [1]) is not None


def test_a_malformed_reply_is_rejected():
    assert reply_problem({"text": "x"}, [SPOKEN_LOST], [0]) is not None
    assert reply_problem({"paragraphs": [{"paragraph": "1", "text": "x"}]}, [SPOKEN_LOST], [0])


def test_the_greatest_shown_chapter_is_not_the_latest(tmp_path):
    path = tmp_path / "events.jsonl"
    for book, chapter, day in [("a-rewrite", 4, 3), ("a-rewrite", 2, 5), ("b-rewrite", 9, 6)]:
        shown = shown_event(book=book, chapter=chapter, time=datetime(2026, 12, day, tzinfo=UTC))
        path.open("a").write(shown.model_dump_json(exclude_none=True) + "\n")
    assert greatest_shown_chapter(path, "a-rewrite") == 4
    assert greatest_shown_chapter(path, "never") is None
    assert greatest_shown_chapter(tmp_path / "missing.jsonl", "a-rewrite") is None
    assert candidate_ids(["a", "b", "c"], 0) == ["c"]  # "b" may be on the device already
    assert candidate_ids(["a", "b"], None) == ["a", "b"]
    assert candidate_ids(["a", "b", "c"], 1) == []


def _record(number: int, source: list[str], paragraphs: list[str]) -> dict:
    attempt = {"kind": "draft", "paragraphs": paragraphs, "rate": 1.0}
    return {
        "id": f"ch00-s{number:02d}-x",
        "title": f"제{number}절",
        "level": "at",
        "lost_facts": 0,
        "quiz": [],
        "source": source,
        "scene_breaks": [],
        "attempts": [attempt],
        "chosen": 0,
        "marked_paragraphs": paragraphs,
        "paragraphs": paragraphs,
    }


def test_a_mended_record_keeps_everything_and_adds_the_mend():
    old = _record(0, [PLAIN, SPOKEN_SOURCE], [PLAIN, SPOKEN_LOST])
    new = mended_record(old, [PLAIN, SPOKEN_MENDED])
    assert new["paragraphs"] == [PLAIN, SPOKEN_MENDED]
    assert [a["kind"] for a in new["attempts"]] == ["draft", "mend"]
    assert new["chosen"] == 1 and new["attempts"][1]["paragraphs"] == new["paragraphs"]
    (done,) = new["mended"]
    assert done["what"] == "quotation marks" and done["paragraphs"] == [1]
    assert done["still_without_quotes"] == []
    again = mended_record(new, [PLAIN, SPOKEN_MENDED])
    assert len(again["mended"]) == 2 and old["paragraphs"] == [PLAIN, SPOKEN_LOST]


class Setup:
    """A private repo whose book has four published sections: the first shown to the reader,
    the second not shown but perhaps fetched ahead by the device, the third and fourth unread.
    The first three have a lost mark."""

    def __init__(self, tmp_path, monkeypatch, shown_chapter: int | None = 0):
        self.repo = tmp_path / "repo"
        self.books = self.repo / "books"
        (self.books / f"{BOOK}-rewrite").mkdir(parents=True)
        self.run_dir = self.repo / "rewrites" / BOOK / "reading"
        self.run_dir.mkdir(parents=True)
        self.records = [
            _record(0, [SPOKEN_SOURCE], [SPOKEN_LOST]),  # lost, but shown to the reader
            _record(1, [SPOKEN_SOURCE], [SPOKEN_LOST]),  # lost, but perhaps on the device
            _record(2, [PLAIN, SPOKEN_SOURCE], [PLAIN, SPOKEN_LOST]),
            _record(3, [PLAIN], [PLAIN]),
        ]
        for record in self.records:
            append_jsonl(self.run_dir / SECTIONS_FILE, record)
        info = {"source_book": BOOK, "run": str(self.run_dir), "sections": []}
        info["sections"] = [{"id": r["id"], "title": r["title"]} for r in self.records]
        self.book_dir = self.books / f"{BOOK}-rewrite"
        (self.book_dir / REWRITE_FILE).write_text(json.dumps(info), encoding="utf-8")
        if shown_chapter is not None:
            log = self.repo / "reader" / "events.jsonl"
            log.parent.mkdir()
            event = shown_event(book=f"{BOOK}-rewrite", chapter=shown_chapter)
            log.write_text(event.model_dump_json(exclude_none=True) + "\n", encoding="utf-8")
        self.reply = self.puts_the_marks_back
        self.model_calls: list[str] = []
        books = self.books

        class FakeLibrary:
            def __init__(self, settings):
                self.settings = settings
                self.reader = SimpleNamespace(books_dir=books)

        monkeypatch.setattr(library_module, "Library", FakeLibrary)
        monkeypatch.setattr(
            roles, "make_provider", lambda name, model, **o: FakeProvider(model, fn=self._reply)
        )

    def puts_the_marks_back(self, calls: list[str]) -> dict:
        """A model that quotes the speech of every paragraph it is asked about."""
        asked = re.findall(r'<paragraph number="(\d+)">', calls[-1])
        return {"paragraphs": [_entry(int(number), SPOKEN_MENDED) for number in asked]}

    def _reply(self, system, messages):
        assert system == mend.MEND_SYSTEM
        self.model_calls.append(messages[0]["content"])
        return json.dumps(self.reply(self.model_calls))

    def run(self, *extra: str) -> None:
        parser = argparse.ArgumentParser()
        cli.add_parser(parser.add_subparsers())
        args = parser.parse_args(
            ["rewrite", "mend-quotes", BOOK, "--private-repo", str(self.repo), *extra]
        )
        args.handler(args)

    def lines(self) -> list[dict]:
        text = (self.run_dir / SECTIONS_FILE).read_text(encoding="utf-8")
        return [json.loads(line) for line in text.splitlines()]


def test_an_unread_section_is_mended_and_the_book_republished(tmp_path, monkeypatch, capsys):
    setup = Setup(tmp_path, monkeypatch)
    setup.run()
    lines = setup.lines()
    assert len(lines) == 5  # earlier lines stay; sections 0 and 1 are not touched
    assert lines[4]["id"] == setup.records[2]["id"] and lines[4]["mended"][0]["paragraphs"] == [1]
    assert lines[4]["attempts"][-1]["kind"] == "mend"
    records = read_records(setup.run_dir / SECTIONS_FILE)
    for untouched in setup.records[:2]:
        assert records[untouched["id"]]["paragraphs"] == [SPOKEN_LOST]
    book = (setup.book_dir / "book.md").read_text(encoding="utf-8")
    assert book.count(SPOKEN_MENDED) == 1
    assert book.replace(SPOKEN_MENDED, "").count(SPOKEN_LOST) == 2  # sections 0 and 1
    assert len(setup.model_calls) == 1
    assert '<paragraph number="2">' in setup.model_calls[0]
    assert SPOKEN_SOURCE in setup.model_calls[0] and SPOKEN_LOST in setup.model_calls[0]
    # its record is of the old text: the preparation makes it again
    assert "records are made again by the preparation" in capsys.readouterr().out
    assert logged_calls(setup.run_dir / mend.MEND_DIRECTORY)


def test_no_mend_while_the_book_is_being_retold(tmp_path, monkeypatch):
    setup = Setup(tmp_path, monkeypatch)
    with working_on(setup.repo, BOOK, RETELLING, ["ch00-s09-x"]) as held:
        assert held
        with pytest.raises(SystemExit, match="is being retold"):
            setup.run()
    assert setup.model_calls == []


def test_a_rejected_reply_changes_nothing_and_exits_nonzero(tmp_path, monkeypatch):
    setup = Setup(tmp_path, monkeypatch)
    setup.reply = lambda calls: {"paragraphs": [_entry(2, SPOKEN_MENDED.replace("친구", "동무"))]}
    before = (setup.run_dir / SECTIONS_FILE).read_text(encoding="utf-8")
    with pytest.raises(SystemExit) as stopped:
        setup.run()
    assert stopped.value.code == 1
    assert (setup.run_dir / SECTIONS_FILE).read_text(encoding="utf-8") == before
    assert not (setup.book_dir / "book.md").exists()


def test_list_makes_no_call_and_changes_nothing(tmp_path, monkeypatch, capsys):
    setup = Setup(tmp_path, monkeypatch)
    before = (setup.run_dir / SECTIONS_FILE).read_text(encoding="utf-8")
    setup.run("--list")
    assert setup.model_calls == [] and not (setup.run_dir / mend.MEND_DIRECTORY).exists()
    assert (setup.run_dir / SECTIONS_FILE).read_text(encoding="utf-8") == before
    out = capsys.readouterr().out
    assert setup.records[2]["id"] in out
    assert setup.records[0]["id"] not in out and setup.records[1]["id"] not in out


def test_a_book_never_shown_may_change_every_section(tmp_path, monkeypatch):
    setup = Setup(tmp_path, monkeypatch, shown_chapter=None)
    setup.run()
    assert {line["id"] for line in setup.lines()[4:]} == {r["id"] for r in setup.records[:3]}
