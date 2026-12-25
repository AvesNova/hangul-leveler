"""The state of every part of every section (preparation/states.py), the outcomes of failed work
(preparation/outcomes.py), `leveler prepare status` and its route. Invented books only."""

import json

import pytest
from fastapi.testclient import TestClient

from glossary_runs import write_active_run
from leveler.app.main import create_app
from leveler.app.settings import AppSettings
from leveler.books.blocks import reader_chapters, text_version
from leveler.books.glossary.reader import GlossaryRun, names_up_to
from leveler.cli import main
from leveler.preparation.outcomes import last_failures, note_failure, outcomes_path
from leveler.preparation.parts import (
    AMBIGUITY,
    BREAKS,
    QUESTIONS,
    RECORD,
    RETELLING,
    TERM_LIST,
)
from leveler.preparation.states import (
    DONE,
    FAILED,
    NOT_STARTED,
    RECORD_WITHOUT_MODEL,
    WAITING,
    PartState,
    book_status,
)
from leveler.rewrite.prepared import current_fingerprint
from leveler.rewrite.run import write_book
from private_repo import current_format_repo
from records import write_code_records

PUBLISHED_VERSION = "fe6fc32380560d78"  # see test_the_text_a_published_section_has_is_pinned
SOURCE = "# 첫 장\n\n민지가 학교에 갔다.\n\n# 둘째 장\n\n아침이다.\n\n# 셋째 장\n\n밤이다.\n"


def section(chapter: int, number: int, text: str) -> dict:
    return {
        "id": f"ch{chapter:02d}-s{number:02d}-{chapter}{number}",
        "title": f"{chapter}-{number}",
        "level": "at level",
        "lost_facts": 0,
        "quiz": [],
        "paragraphs": [text],
    }


@pytest.fixture
def app(tmp_path, lexicon_path):
    """A source book of three chapters, a term list through its second, and a rewritten book of
    three published sections (two cut from the first chapter), the first two with records (made
    without a model); a fourth section prepared ahead, and a fifth prepared with an older
    fingerprint (it is no longer the writer's)."""
    private = current_format_repo(tmp_path / "external")
    source = private / "books" / "story" / "book.md"
    source.parent.mkdir(parents=True)
    source.write_text(SOURCE, encoding="utf-8")
    write_active_run(source, ["민지"], through_chapter=1)
    sections = [
        section(0, 1, "민지가 학교에 갔다."),
        section(0, 2, "민지가 웃었다."),
        section(1, 1, "아침이다."),
    ]
    write_book(private / "books", "story", tmp_path / "run", sections)
    prepared = private / "rewrites" / "story" / "reading" / "prepared"
    prepared.mkdir(parents=True)
    current = current_fingerprint(names_up_to(GlossaryRun.load(source))(1))
    for section_id, made_with in (("ch01-s02-12", current), ("ch01-s03-13", {"older": True})):
        record = {"section_id": section_id, "fingerprint": made_with}
        (prepared / f"{section_id}.json").write_text(json.dumps(record), encoding="utf-8")
    settings = AppSettings(
        lexicon=lexicon_path,
        private_repo=private,
        data_dir=tmp_path,
        observations=tmp_path / "no-observations.jsonl",
        prepare_plans_on_startup=False,
    )
    app = create_app(settings)
    write_code_records(app.state.reader, "story-rewrite", [0, 1])
    return app


def states(status, part):
    return [section.parts[part].state for section in status.sections]


def test_states_are_worked_out_from_what_is_stored(app):
    private = app.state.reader.settings.private_repo
    status = book_status(private, "story")
    assert book_status(private, "story-rewrite").to_json() == status.to_json()
    assert (status.book, status.reader_book, status.retold) == ("story", "story-rewrite", True)
    assert [state.state for state in status.chapter_states[TERM_LIST]] == [DONE, DONE, NOT_STARTED]
    assert [state.state for state in status.chapter_states[BREAKS]] == [NOT_STARTED] * 3
    assert [section.section_id for section in status.sections] == [
        "ch00-s01-01",
        "ch00-s02-02",
        "ch01-s01-11",
        "ch01-s02-12",
    ]
    assert [section.number for section in status.sections] == [0, 1, 2, None]
    assert states(status, TERM_LIST) == [DONE] * 4
    assert states(status, QUESTIONS) == [DONE] * 4
    assert states(status, RETELLING) == [DONE, DONE, DONE, WAITING]  # its breaks are not rated
    assert states(status, AMBIGUITY) == [DONE, DONE, NOT_STARTED, WAITING]
    assert states(status, RECORD) == [DONE, DONE, WAITING, WAITING]
    assert [section.ready for section in status.sections] == [True, True, False, False]
    assert status.ready_sections == 2
    assert status.counts()[RECORD] == {DONE: 2, WAITING: 2}
    assert status.counts()[TERM_LIST] == {DONE: 2, NOT_STARTED: 1}
    record = status.sections[0].parts[RECORD]
    assert record.state == DONE and record.reason == RECORD_WITHOUT_MODEL


def test_a_failed_preparation_of_the_next_section_has_its_row(app):
    private = app.state.reader.settings.private_repo
    note_failure(private, "story", QUESTIONS, "the quiz writer was refused", section="ch01-s03-13")
    with outcomes_path(private, "story").open("a", encoding="utf-8") as outcomes:
        old = {"time": "2020-01-01T00:00:00+00:00", "book": "story", "part": QUESTIONS,
               "section": "ch00-s09-99", "outcome": FAILED, "reason": "older"}  # fmt: skip
        outcomes.write(json.dumps(old) + "\n")
    status = book_status(private, "story")
    assert [section.section_id for section in status.sections][-2:] == [
        "ch01-s02-12",
        "ch01-s03-13",
    ]
    failed = status.sections[-1]
    assert failed.parts[QUESTIONS] == PartState(FAILED, "the quiz writer was refused")
    assert failed.parts[RETELLING].state == WAITING and not failed.ready


def test_the_version_of_a_text_is_pinned():
    """Every record is stored under its text's version: a change to `section_version`, or to
    what `write_book` writes, would make every record stale at once. Such a change needs a
    stored-format conversion, so it must fail here first."""
    assert text_version("첫 장", "민지가 학교에 갔다.\n\n아침이다.") == "6bc0fe5be894d704"


def test_the_text_a_published_section_has_is_pinned(tmp_path):
    write_book(tmp_path, "story", tmp_path / "run", [section(0, 1, "민지가 학교에 갔다.")])
    (chapter,) = reader_chapters(tmp_path / "story-rewrite" / "book.md")
    assert text_version(*chapter) == PUBLISHED_VERSION


def test_a_failure_is_shown_until_the_part_is_done(app):
    private = app.state.reader.settings.private_repo
    note_failure(private, "story", RECORD, "the model\nwould not answer", section="ch01-s01-11")
    note_failure(private, "story", BREAKS, "cut off", chapter=2)
    (line, _) = [
        json.loads(text) for text in outcomes_path(private, "story").read_text().split("\n") if text
    ]
    assert line["reason"] == "the model would not answer" and line["outcome"] == FAILED
    assert set(last_failures(private, "story")) == {(RECORD, "ch01-s01-11"), (BREAKS, 2)}
    status = book_status(private, "story")
    failed = status.sections[2].parts[RECORD]
    assert (failed.state, failed.reason) == (FAILED, "the model would not answer")
    assert status.chapter_states[BREAKS][2].state == FAILED
    # the record written later: done, whatever the outcomes say
    write_code_records(app.state.reader, "story-rewrite", [2])
    status = book_status(private, "story")
    assert status.sections[2].parts[RECORD].state == DONE and status.ready_sections == 3
    with pytest.raises(ValueError, match="one section or one chapter"):
        note_failure(private, "story", RECORD, "no piece")


def test_a_book_read_as_written_is_offered_whole_and_not_prepared_by_the_pipeline(app, capsys):
    private = app.state.reader.settings.private_repo
    plain = private / "books" / "plain" / "book.md"
    plain.parent.mkdir(parents=True)
    plain.write_text("# 하나\n\n아침이다.\n\n# 둘\n\n밤이다.\n", encoding="utf-8")
    write_code_records(app.state.reader, "plain", [0])
    status = book_status(private, "plain")
    assert (status.retold, status.reader_book) == (False, "plain")
    # one rule with the app: every chapter is offered
    assert status.ready_sections == 2 == app.state.reader.ready_sections(plain)
    assert status.counts() == {} and status.to_json()["prepared_by_pipeline"] is False
    main(["prepare", "status", "plain", "--private-repo", str(private)])
    assert "the preparation pipeline does not prepare this book" in capsys.readouterr().out


def test_the_status_command_and_route_say_the_same(app, capsys):
    private = app.state.reader.settings.private_repo
    main(["prepare", "status", "story", "--private-repo", str(private)])
    text = capsys.readouterr().out
    assert "story (retold, read as story-rewrite): 2 of 4 sections ready" in text
    assert "     0 [+_++++] ch00-s01-01 ready\n" in text  # no break ratings: not started
    assert f"         record: {RECORD_WITHOUT_MODEL}\n" in text
    assert "     2 [+_++_.] ch01-s01-11\n" in text and "     - [+_+...] ch01-s02-12" in text
    main(["prepare", "status", "story", "--private-repo", str(private), "--json"])
    printed = json.loads(capsys.readouterr().out)
    client = TestClient(app)
    assert client.get("/preparation/story").json() == printed
    assert printed["ready_sections"] == 2 and printed["counts"]["record"] == {
        "done": 2,
        "waiting": 2,
    }
    assert client.get("/preparation/no-such-book").status_code == 404
    with pytest.raises(SystemExit, match="no book"):
        main(["prepare", "status", "no-such-book", "--private-repo", str(private)])
