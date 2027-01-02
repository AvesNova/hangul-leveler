"""The state of every part of every section (preparation/states.py), the outcomes of failed work
(preparation/outcomes.py), `leveler prepare status` and its route. Invented books only."""

import json

import pytest
from fastapi.testclient import TestClient

from chapter_quizzes import store_quiz
from glossary_runs import write_active_run
from leveler.app.main import create_app
from leveler.app.preparer import _messages
from leveler.app.settings import AppSettings
from leveler.books.blocks import reader_chapters, text_version
from leveler.books.glossary.store import glossary_dir, set_active
from leveler.books.read_before import READ_BEFORE_FILE
from leveler.cli import main
from leveler.preparation.books import AS_WRITTEN, RETOLD, BookChoice, write_choice
from leveler.preparation.locks import mark_starting
from leveler.preparation.outcomes import (
    CLEARED,
    note_book,
    note_failure,
    outcomes_path,
)
from leveler.preparation.parts import (
    AMBIGUITY,
    BREAKS,
    CHAPTER_QUIZ,
    QUESTIONS,
    RECORD,
    RETELLING,
    TERM_LIST,
)
from leveler.preparation.retry import CEILING, network_failed
from leveler.preparation.settings import PreparationSettings
from leveler.preparation.states import (
    AT_ONCE,
    DONE,
    FAILED_STATE,
    NOT_STARTED,
    ON_PAGE_VIEW,
    PASSED,
    RECORD_WITHOUT_MODEL,
    SKIPPED,
    STOPPED,
    WAITING,
    WAITING_FOR_NETWORK,
    book_status,
    offered_sections,
)
from leveler.rewrite.breaks import save_ratings
from leveler.rewrite.chapter_quiz import ChapterQuizFileError
from leveler.rewrite.prepared import fingerprint
from leveler.rewrite.providers import FREE, PERMANENT, POSSIBLY_PAID
from leveler.rewrite.roles import DEFAULT_ROLES
from leveler.rewrite.run import write_book
from leveler.rewrite.sections import book_chapters
from private_repo import answer_read_before, current_format_repo
from records import write_code_records
from test_reading_log import shown_event

PUBLISHED_VERSION = "fe6fc32380560d78"  # see test_the_text_a_published_section_has_is_pinned
SOURCE = "# 첫 장\n\n민지가 학교에 갔다.\n\n# 둘째 장\n\n아침이다.\n\n# 셋째 장\n\n밤이다.\n"


def section(chapter: int, number: int, text: str, count: int = 1) -> dict:
    return {
        "id": f"ch{chapter:02d}-s{number:02d}-{chapter}{number}",
        "title": f"{chapter}-{number}",
        "level": "at level",
        "lost_facts": 0,
        "number": number,
        "count": count,
        "paragraphs": [text],
    }


@pytest.fixture
def app(tmp_path, lexicon_path):
    """A source book of three chapters, a term list through its second, and a rewritten book of
    three published sections (two cut from the first chapter), the first two with records (made
    without a model)."""
    private = current_format_repo(tmp_path / "external")
    source = private / "books" / "story" / "book.md"
    source.parent.mkdir(parents=True)
    source.write_text(SOURCE, encoding="utf-8")
    write_choice(source.parent, BookChoice(RETOLD, wanted=False))
    answer_read_before(private, "story")
    write_active_run(source, ["민지"], through_chapter=1)
    sections = [
        section(0, 1, "민지가 학교에 갔다.", count=2),
        section(0, 2, "민지가 웃었다.", count=2),
        section(1, 1, "아침이다."),
    ]
    write_book(private / "books", "story", tmp_path / "run", sections)
    (private / "rewrites" / "story" / "reading" / "prepared").mkdir(parents=True)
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
    assert (status.book, status.reader_book, status.reading) == ("story", "story-rewrite", RETOLD)
    assert [state.state for state in status.chapter_states[TERM_LIST]] == [DONE, DONE, NOT_STARTED]
    assert [state.state for state in status.chapter_states[BREAKS]] == [NOT_STARTED] * 3
    assert [section.section_id for section in status.sections] == [
        "ch00-s01-01",
        "ch00-s02-02",
        "ch01-s01-11",
    ]  # no chapter after them is cut yet (no breaks rated)
    assert [section.number for section in status.sections] == [0, 1, 2]
    assert states(status, TERM_LIST) == [DONE] * 3
    assert states(status, QUESTIONS) == [DONE] * 3
    assert states(status, RETELLING) == [DONE] * 3
    assert states(status, AMBIGUITY) == [DONE, DONE, NOT_STARTED]
    assert states(status, RECORD) == [DONE, DONE, WAITING]  # the answers come first
    assert [section.ready for section in status.sections] == [True, True, False]
    assert status.ready_sections == 2
    assert status.counts()[RECORD] == {DONE: 2, WAITING: 1}
    assert status.counts()[TERM_LIST] == {DONE: 2, NOT_STARTED: 1}
    record = status.sections[0].parts[RECORD]
    assert record.state == DONE and record.reason == RECORD_WITHOUT_MODEL


def rate_breaks(private, chapter):
    source = private / "books" / "story" / "book.md"
    paragraphs = book_chapters(source)[chapter].paragraphs
    save_ratings(source.parent, chapter, paragraphs, "fake", {})


def test_a_chapter_whose_breaks_are_rated_has_planned_rows(app):
    private = app.state.reader.settings.private_repo
    rate_breaks(private, 2)
    status = book_status(private, "story")
    planned = status.sections[-1]
    assert (planned.number, planned.source_chapter, planned.published) == (3, 2, False)
    # the term list does not reach chapter 2 yet: nothing of the section can start
    assert planned.parts[QUESTIONS].state == WAITING
    set_active(glossary_dir(private / "books" / "story" / "book.md"), "20260101-000000-test", 2)
    planned = book_status(private, "story").sections[-1]
    assert planned.parts[QUESTIONS].state == NOT_STARTED
    assert planned.parts[RETELLING].state == WAITING
    note_failure(private, "story", QUESTIONS, PERMANENT, "refused", section=planned.section_id)
    with outcomes_path(private, "story").open("a", encoding="utf-8") as outcomes:
        old = {"time": "2020-01-01T00:00:00+00:00", "book": "story", "part": QUESTIONS,
               "section": "ch00-s09-99", "outcome": "failed", "kind": PERMANENT,
               "code": "older", "reason": "older"}  # fmt: skip
        outcomes.write(json.dumps(old) + "\n")
    failed = book_status(private, "story").sections[-1]
    # a permanent failure of the code that runs stops the piece; its retelling waits
    assert failed.parts[QUESTIONS].state == STOPPED and "refused" in failed.parts[QUESTIONS].reason
    assert failed.parts[RETELLING].state == WAITING and not failed.ready
    # a preparation stored with the writer's present fingerprint is done
    prepared = private / "rewrites" / "story" / "reading" / "prepared"
    record = {"section_id": failed.section_id, "fingerprint": fingerprint(DEFAULT_ROLES)}
    (prepared / f"{failed.section_id}.json").write_text(json.dumps(record), encoding="utf-8")
    after = book_status(private, "story").sections[-1]
    assert after.parts[QUESTIONS].state == DONE
    record["fingerprint"] = {"older": True}
    (prepared / f"{failed.section_id}.json").write_text(json.dumps(record), encoding="utf-8")
    after = book_status(private, "story").sections[-1]
    assert after.parts[QUESTIONS].state == STOPPED


def test_a_failed_retelling_is_not_tried_again_before_the_answer_about_the_book(
    app, monkeypatch, tmp_path
):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))  # the network states of this test
    private = app.state.reader.settings.private_repo
    rate_breaks(private, 2)
    set_active(glossary_dir(private / "books" / "story" / "book.md"), "20260101-000000-test", 2)
    planned = book_status(private, "story").sections[-1]
    note_failure(private, "story", RETELLING, POSSIBLY_PAID, "lost", section=planned.section_id)
    store_quiz(private / "books" / "story" / "book.md", 2)  # its chapter's last section
    record = {"section_id": planned.section_id, "fingerprint": fingerprint(DEFAULT_ROLES)}
    prepared = private / "rewrites" / "story" / "reading" / "prepared"
    (prepared / f"{planned.section_id}.json").write_text(json.dumps(record), encoding="utf-8")

    def retelling():
        return book_status(private, "story").sections[-1].parts[RETELLING]

    assert retelling().state == FAILED_STATE
    (private / "reader" / READ_BEFORE_FILE).unlink()
    assert retelling().state == WAITING and "has no answer" in retelling().reason


def test_when_a_failure_is_tried_again_follows_its_kind(app, monkeypatch, tmp_path):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))  # the network states of this test
    private = app.state.reader.settings.private_repo
    piece = {"section": "ch01-s01-11"}

    def record_state():
        return book_status(private, "story").sections[2].parts[RECORD]

    def ambiguity_state():
        return book_status(private, "story").sections[2].parts[AMBIGUITY]

    note_failure(private, "story", AMBIGUITY, POSSIBLY_PAID, "lost", charged_usd=0.01, **piece)
    state = ambiguity_state()
    assert (state.state, state.retry) == (FAILED_STATE, ON_PAGE_VIEW)
    assert book_status(private, "story").spent == pytest.approx(0.01)  # counted as paid

    note_failure(private, "story", AMBIGUITY, PERMANENT, "a fault", **piece)
    assert ambiguity_state().state == STOPPED
    with outcomes_path(private, "story").open("a", encoding="utf-8") as outcomes:
        line = json.loads(outcomes_path(private, "story").read_text().splitlines()[-1])
        outcomes.write(json.dumps({**line, "code": "other code"}) + "\n")
    state = ambiguity_state()
    assert (state.state, state.retry) == (FAILED_STATE, AT_ONCE)  # the code changed since

    note_failure(private, "story", AMBIGUITY, FREE, "no network", provider="anthropic", **piece)
    state = ambiguity_state()
    assert (state.state, state.retry) == (FAILED_STATE, AT_ONCE)  # no waiting: try at once
    network_failed(private, "story", "anthropic", None, PreparationSettings())
    state = ambiguity_state()
    assert state.state == WAITING_FOR_NETWORK and state.tries == 0 and state.since
    assert book_status(private, "story").network[0]["provider"] == "anthropic"

    note_failure(private, "story", AMBIGUITY, CEILING, "spent", ceiling_usd=0.05, **piece)
    assert ambiguity_state().state == STOPPED
    raised = PreparationSettings(ceilings_usd={**PreparationSettings().ceilings_usd, AMBIGUITY: 1})
    state = book_status(private, "story", raised).sections[2].parts[AMBIGUITY]
    assert state.state == NOT_STARTED  # the ceiling was raised since

    note_book(private, "story", CLEARED)  # `leveler prepare retry`
    assert ambiguity_state().state == NOT_STARTED
    assert record_state().state == WAITING


def test_a_ceiling_reached_is_a_stop_with_its_reason(app):
    private = app.state.reader.settings.private_repo
    piece = {"section": "ch01-s01-11"}
    note_failure(private, "story", AMBIGUITY, POSSIBLY_PAID, "lost", charged_usd=0.05, **piece)
    state = book_status(private, "story").sections[2].parts[AMBIGUITY]
    assert state.state == STOPPED and "ceiling of $0.05 is reached" in state.reason
    # a stopped answer pass does not keep the record: it is made without the answers
    assert book_status(private, "story").sections[2].parts[RECORD].state == NOT_STARTED
    tight = PreparationSettings(reader_usd_per_window=0.04)
    status = book_status(private, "story", tight)
    assert "the reader's ceiling of $0.04 per 24 hours is reached" in status.stop
    assert "it goes on at" in status.stop  # 24 hours after the charge, when it leaves the window
    assert status.sections[2].parts[QUESTIONS].state == DONE  # done stays done
    # what the reader's or the book's ceiling holds waits: it is never made without a model
    assert status.chapter_states[BREAKS][0].state == WAITING
    assert status.sections[2].parts[RECORD].state == WAITING
    whole = PreparationSettings(book_base_usd=0.01, book_usd_per_section=0.01)  # 3 published
    stop = book_status(private, "story", whole).stop
    assert "the book's ceiling of $0.04 is reached ($0.050, 3 sections prepared)" in stop


@pytest.mark.parametrize(("percent", "said"), [(79, None), (80, "near"), (100, "reached")])
def test_the_owner_is_warned_from_80_percent_of_each_ceiling(app, percent, said):
    from leveler.app.preparer import _messages
    from leveler.app.spending_words import REACHED

    private = app.state.reader.settings.private_repo
    note_failure(private, "story", AMBIGUITY, POSSIBLY_PAID, "lost", charged_usd=percent / 100,
                 section="ch01-s01-11")  # fmt: skip
    ample = {part: 100.0 for part in PreparationSettings().ceilings_usd}
    for tight, what in (
        ({"reader_usd_per_window": 1.0}, "all books in the last 24 hours"),
        ({"book_base_usd": 1.0, "book_usd_per_section": 0.0}, "the book story"),
        (
            {"ceilings_usd": ample | {AMBIGUITY: 1.0}},
            f"the {AMBIGUITY} of ch01-s01-11 of story",
        ),
    ):
        settings = PreparationSettings(
            **{"reader_usd_per_window": 100.0, "book_base_usd": 100.0, "ceilings_usd": ample}
            | tight
        )
        status = book_status(private, "story", settings)
        assert [use.what for use in status.near_ceilings] == ([what] if said else [])
        messages = _messages(status)
        near = f"Spending is close to a limit: {what} cost $0.{percent} of the $1.00 allowed."
        assert (near in messages) == (said == "near")
        assert any(m.startswith(REACHED) for m in messages) == (said == "reached")


def test_a_piece_whose_ceiling_is_more_than_the_money_left_waits_with_when(app):
    from leveler.app.preparer import _messages

    private = app.state.reader.settings.private_repo
    piece = {"section": "ch01-s01-11"}
    note_failure(private, "story", AMBIGUITY, POSSIBLY_PAID, "lost", charged_usd=0.05, **piece)
    some_left = PreparationSettings(reader_usd_per_window=0.15)  # $0.10 left
    status = book_status(private, "story", some_left)
    assert status.stop is None and status.money_left == pytest.approx(0.10)
    breaks = status.chapter_states[BREAKS][0]  # its ceiling: $0.50
    assert (breaks.state, breaks.held) == (WAITING, True)
    assert "is more than the $0.100" in breaks.reason and "it goes on at" in breaks.reason
    record = status.sections[2].parts[RECORD]  # its ceiling: $0.25
    assert (record.state, record.held) == (WAITING, True)
    assert record.to_json()["held"] is True
    messages = _messages(status)
    (message,) = [m for m in messages if f"the {BREAKS} of" in m]
    assert "waits for money" in message and "it goes on at" in message
    fits = PreparationSettings(reader_usd_per_window=1.0)  # $0.95 left: the breaks fit
    assert book_status(private, "story", fits).chapter_states[BREAKS][0].state == NOT_STARTED
    low_book = PreparationSettings(book_base_usd=0.30, book_usd_per_section=0.0)  # $0.25 left
    held = book_status(private, "story", low_book).chapter_states[BREAKS][0]
    assert held.held and "goes on only when `book_base_usd` or" in held.reason  # all retold
    # room taken only by the work under way (the breaks of chapter 1 reserve their $0.50)
    mark_starting(private, "story", BREAKS, [1])
    held = book_status(private, "story", fits).chapter_states[BREAKS][0]
    assert held.held and "it goes on when the work under way ends" in held.reason
    assert "raised" not in held.reason and "goes on at" not in held.reason


def test_the_term_lists_failure_is_the_state_of_every_chapter_not_listed_yet(app):
    from leveler.preparation.parts import TERM_LIST

    private = app.state.reader.settings.private_repo  # the list reaches chapter 1
    note_failure(private, "story", TERM_LIST, POSSIBLY_PAID, "old", chapter=1, charged_usd=0.0,
                 step="run-1/step-1")  # fmt: skip
    assert book_status(private, "story").chapter_states[TERM_LIST][2].state == NOT_STARTED
    # filed under a later chapter than the one due now (the list was extended further)
    note_failure(private, "story", TERM_LIST, POSSIBLY_PAID, "lost", chapter=9, charged_usd=0.0,
                 step="run-1/step-3")  # fmt: skip
    state = book_status(private, "story").chapter_states[TERM_LIST][2]
    assert (state.state, state.retry, state.reason) == (FAILED_STATE, ON_PAGE_VIEW, "lost")


def test_a_list_of_another_text_is_used_for_no_new_work_and_the_status_says_why(app, capsys):
    """The source text changed since the list was made: no chapter is listed, nothing that
    reads the list starts, and the sections published keep what they have."""
    private = app.state.reader.settings.private_repo
    source = private / "books" / "story" / "book.md"
    source.write_text(SOURCE.replace("밤이다.", "밤이 왔다."), encoding="utf-8")
    status = book_status(private, "story")
    assert "made from another text of the book" in status.term_list_replacing
    assert status.term_list_through is None
    assert [state.state for state in status.chapter_states[TERM_LIST]] == [NOT_STARTED] * 3
    assert states(status, AMBIGUITY) == [DONE, DONE, WAITING]  # the published ones have records
    assert states(status, RECORD) == [DONE, DONE, WAITING]
    assert status.ready_sections == 2  # as before: read from their frozen records
    main(["prepare", "status", "story", "--private-repo", str(private)])
    assert f"term list: {status.term_list_replacing}\n" in capsys.readouterr().out
    assert book_status(private, "story").to_json()["term_list_replacing"] == (
        status.term_list_replacing
    )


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
    note_failure(private, "story", RECORD, FREE, "the model\nwould not answer",
                 section="ch01-s01-11", provider="anthropic")  # fmt: skip
    note_failure(private, "story", BREAKS, POSSIBLY_PAID, "cut off", chapter=2, charged_usd=0.0)
    (line, _) = [
        json.loads(text) for text in outcomes_path(private, "story").read_text().split("\n") if text
    ]
    assert line["reason"] == "the model would not answer" and line["outcome"] == "failed"
    assert line["kind"] == FREE and line["code"]
    status = book_status(private, "story")
    failed = status.sections[2].parts[RECORD]
    assert (failed.state, failed.reason) == (FAILED_STATE, "the model would not answer")
    assert status.chapter_states[BREAKS][2].state == FAILED_STATE
    # the record written later: done, whatever the outcomes say
    write_code_records(app.state.reader, "story-rewrite", [2])
    status = book_status(private, "story")
    assert status.sections[2].parts[RECORD].state == DONE and status.ready_sections == 3
    with pytest.raises(ValueError, match="one section or one chapter"):
        note_failure(private, "story", RECORD, FREE, "no piece")


def test_a_book_read_as_written_is_prepared_like_a_retold_one(app, tmp_path, capsys):
    private = app.state.reader.settings.private_repo
    plain = private / "books" / "plain" / "book.md"
    plain.parent.mkdir(parents=True)
    plain.write_text("# 하나\n\n아침이다.\n\n# 둘\n\n밤이다.\n", encoding="utf-8")
    write_choice(plain.parent, BookChoice(AS_WRITTEN, wanted=False))
    # records of the book itself (read chapter by chapter once): kept, never offered
    write_code_records(app.state.reader, "plain", [0])
    assert offered_sections(plain, reader_chapters(plain)) == 0
    status = book_status(private, "plain")
    assert (status.reader_book, status.reading) == ("plain-rewrite", AS_WRITTEN)
    assert status.ready_sections == 0
    assert status.money_left == pytest.approx(1.0)  # the base of the book's ceiling
    write_book(private / "books", "plain", tmp_path / "run2", [section(0, 1, "아침이다.")])
    assert book_status(private, "plain").money_left == pytest.approx(1.0)  # no record yet
    write_code_records(app.state.reader, "plain-rewrite", [0])
    status = book_status(private, "plain")
    assert status.ready_sections == 1 and status.money_left == pytest.approx(1.2)
    main(["prepare", "status", "plain", "--private-repo", str(private)])
    assert "plain (as written, read as plain-rewrite): 1 of " in capsys.readouterr().out


def test_the_status_command_and_route_say_the_same(app, capsys):
    private = app.state.reader.settings.private_repo
    main(["prepare", "status", "story", "--private-repo", str(private)])
    text = capsys.readouterr().out
    assert "story (retold, read as story-rewrite): 2 of 3 sections ready" in text
    assert "     0 [+_.++++] ch00-s01-01 ready\n" in text  # no break ratings: not started
    assert f"         record done: {RECORD_WITHOUT_MODEL}\n" in text
    assert "     2 [+_.++_.] ch01-s01-11" in text
    main(["prepare", "status", "story", "--private-repo", str(private), "--json"])
    printed = json.loads(capsys.readouterr().out)
    client = TestClient(app)
    assert client.get("/preparation/story").status_code == 404  # not prepared now: not wanted
    write_choice(private / "books" / "story", BookChoice(RETOLD, wanted=True))
    assert client.get("/preparation/story").status_code == 404  # not published yet
    app.state.preparer.publish({})  # what the preparation's thread does
    served = client.get("/preparation/story").json()
    assert served.pop("published") and served.pop("running") is False
    assert served == printed
    retold = client.get("/preparation/story-rewrite").json()  # by its retold copy too
    assert {k: v for k, v in retold.items() if k not in ("published", "running")} == printed
    assert printed["ready_sections"] == 2 and printed["counts"]["record"] == {
        "done": 2,
        "waiting": 1,
    }
    assert client.get("/preparation/no-such-book").status_code == 404
    with pytest.raises(SystemExit, match="no book"):
        main(["prepare", "status", "no-such-book", "--private-repo", str(private)])


def test_the_chapters_before_the_reading_began_are_skipped(app):
    private = app.state.reader.settings.private_repo
    path = private / "books" / "story-rewrite" / "rewrite.json"
    info = json.loads(path.read_text())
    for entry in info["sections"]:
        entry["id"] = entry["id"].replace("ch00", "ch01")
    path.write_text(json.dumps(info))
    status = book_status(private, "story")
    assert status.chapter_states[BREAKS][0].state == SKIPPED
    assert status.chapter_states[BREAKS][1].state == NOT_STARTED


def quiz_state(private, chapter):
    return book_status(private, "story").chapter_states[CHAPTER_QUIZ][chapter]


def test_the_last_section_of_a_chapter_waits_for_the_chapters_quiz(app):
    private = app.state.reader.settings.private_repo
    source = private / "books" / "story" / "book.md"
    rate_breaks(private, 2)
    set_active(glossary_dir(source), "20260101-000000-test", 2)

    def retelling():
        planned = book_status(private, "story").sections[-1]
        return planned.parts[RETELLING]

    planned = book_status(private, "story").sections[-1]
    record = {"section_id": planned.section_id, "fingerprint": fingerprint(DEFAULT_ROLES)}
    prepared = private / "rewrites" / "story" / "reading" / "prepared"
    (prepared / f"{planned.section_id}.json").write_text(json.dumps(record), encoding="utf-8")
    assert quiz_state(private, 2).state == NOT_STARTED and retelling().state == WAITING
    # a quiz that failed but is tried again holds it; one that stopped is gone on without
    note_failure(private, "story", CHAPTER_QUIZ, POSSIBLY_PAID, "lost", chapter=2)
    assert quiz_state(private, 2).state == FAILED_STATE and retelling().state == WAITING
    note_failure(private, "story", CHAPTER_QUIZ, PERMANENT, "refused", chapter=2)
    assert quiz_state(private, 2).state == STOPPED and retelling().state == NOT_STARTED
    store_quiz(source, 2)
    assert quiz_state(private, 2).state == DONE and retelling().state == NOT_STARTED
    store_quiz(source, 2, answers="")  # a chapter of which no question was kept: made all the same
    assert quiz_state(private, 2).state == DONE and retelling().state == NOT_STARTED


def test_a_quiz_that_stopped_is_said_in_the_status_and_on_the_home_page(app, capsys):
    private = app.state.reader.settings.private_repo
    write_choice(private / "books" / "story", BookChoice(RETOLD, wanted=True))
    note_failure(private, "story", CHAPTER_QUIZ, PERMANENT, "the model refused", chapter=1)
    main(["prepare", "status", "story", "--private-repo", str(private)])
    printed = capsys.readouterr().out
    assert "at work: nothing\n" in printed and "the model refused" in printed
    (message,) = [m for m in _messages(book_status(private, "story")) if CHAPTER_QUIZ in m]
    assert "(chapter 1)" in message and "the model refused" in message


def test_a_chapter_the_reader_finished_gets_no_quiz_and_one_being_read_does(app):
    private = app.state.reader.settings.private_repo
    reader = private / "reader"

    def show(number):
        with (reader / "events.jsonl").open("a", encoding="utf-8") as log:
            event = shown_event(book="story-rewrite", chapter=number)
            log.write(event.model_dump_json(exclude_none=True) + "\n")

    assert quiz_state(private, 0).state == WAITING  # for its breaks, in this made-up book
    show(1)  # the last section of chapter 0: its end is still to come
    # an earlier section of the chapter had a quiz of its own: the chapter's is made all the same
    asked = {"book": "story-rewrite", "section": "ch00-s01-01"}
    (reader / "section_quizzes.jsonl").write_text(json.dumps(asked) + "\n", encoding="utf-8")
    assert quiz_state(private, 0).state == WAITING
    # its last section was asked one: nothing more is asked at the chapter's end
    asked["section"] = "ch00-s02-02"
    (reader / "section_ratings.jsonl").write_text(json.dumps(asked) + "\n", encoding="utf-8")
    assert (quiz_state(private, 0).state, quiz_state(private, 0).reason) == (SKIPPED, PASSED)
    (reader / "section_ratings.jsonl").unlink()
    show(2)  # the next chapter
    assert (quiz_state(private, 0).state, quiz_state(private, 0).reason) == (SKIPPED, PASSED)
    assert quiz_state(private, 1).state == WAITING


def test_a_quiz_is_done_whatever_made_it_and_only_for_the_text_it_was_written_from(app):
    private = app.state.reader.settings.private_repo
    source = private / "books" / "story" / "book.md"
    store_quiz(source, 0)
    (private / "reader" / "step_settings.json").write_text(
        json.dumps({"quiz_writer.model": "claude-opus-5-5"}), encoding="utf-8"
    )
    assert quiz_state(private, 0).state == DONE
    changed = SOURCE.replace("민지가 학교에 갔다.", "민지가 집에 갔다.")
    source.write_text(changed, encoding="utf-8")
    assert quiz_state(private, 0).state != DONE
    path = source.parent / "chapter_quizzes" / "ch00.json"
    path.write_text("{", encoding="utf-8")  # half a file is no quiz, and no silence either
    with pytest.raises(ChapterQuizFileError, match="ch00.json is malformed"):
        quiz_state(private, 0)
