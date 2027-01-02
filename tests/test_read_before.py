""" "Have you read <title> before?": one stored answer per book, asked before its first page, and
what waits or refuses without it."""

import json
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from leveler.app.main import create_app
from leveler.app.settings import AppSettings
from leveler.books.read_before import READ_BEFORE_FILE, BooksReadBefore, NotAnswered
from leveler.preparation.books import RETOLD, BookChoice, write_choice
from leveler.preparation.states import DONE, RETELLING, WAITING
from leveler.rewrite.library import Library
from private_repo import answer_read_before, current_format_repo
from test_preparation_work import BOOK, Pipeline
from test_reader import listed_in_reading_view
from test_repeat_window import AS_RETOLD, MadeUpLearner, _settings, _write_rewrite
from test_study_block_page import run_with_node

NOW = datetime(2026, 12, 3, tzinfo=UTC)


# --- the file ---


def test_an_answer_is_stored_once_for_a_book_and_its_retelling(tmp_path):
    path = tmp_path / "reader" / READ_BEFORE_FILE
    answers = BooksReadBefore(path)
    assert answers.answer("story") is None
    assert answers.record("story-rewrite", False, NOW) is False
    assert answers.record("other", True, NOW) is True
    assert answers.record("story", False, NOW) is False  # a request sent twice
    assert answers.record("story", True, NOW) is False  # the stored answer stands
    assert [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] == [
        {"time": NOW.isoformat(), "book": "story", "read_before": False},
        {"time": NOW.isoformat(), "book": "other", "read_before": True},
    ]
    for fresh in (answers, BooksReadBefore(path)):
        assert [fresh(book) for book in ("story", "story-rewrite", "other")] == [
            False,
            False,
            True,
        ]


def test_a_book_without_an_answer_is_refused_by_name(tmp_path):
    with pytest.raises(NotAnswered, match="the book story has no answer") as refused:
        BooksReadBefore(tmp_path / READ_BEFORE_FILE)("story-rewrite")
    assert refused.value.book == "story" and "open the book in the reader" in str(refused.value)


LINE = {"time": NOW.isoformat(), "book": "story", "read_before": True}


@pytest.mark.parametrize(
    "lines",
    [
        [LINE, LINE],
        [LINE, {**LINE, "read_before": False}],
        [{**LINE, "read_before": "yes"}],
        [{**LINE, "read_before": None}],
        [{**LINE, "book": "story-rewrite"}],
        [{**LINE, "book": ""}],
        [{**LINE, "time": "2026-12-03T00:00:00"}],
        [{**LINE, "note": "more"}],
        [{"book": "story", "read_before": True}],
    ],
)
def test_a_line_that_cannot_be_raises(tmp_path, lines):
    path = tmp_path / READ_BEFORE_FILE
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    with pytest.raises(ValueError):
        BooksReadBefore(path).answer("story")


# --- the reader ---


@pytest.fixture
def app(tmp_path, lexicon_path):
    """A server whose one book, `story`, is ready to read and has no answer."""
    private = current_format_repo(tmp_path / "external")
    app = create_app(
        AppSettings(
            lexicon=lexicon_path,
            private_repo=private,
            data_dir=tmp_path,
            observations=tmp_path / "no-observations.jsonl",
            prepare_plans_on_startup=False,
        )
    )
    book = private / "books" / "story" / "book.md"
    book.parent.mkdir(parents=True)
    book.write_text("# 장\n\n민지가 학교에 갔다.", encoding="utf-8")
    listed_in_reading_view(book, app.state.reader)
    app.state.reader.read_before.path.unlink()  # which that helper stored
    app.state.checked = []
    app.state.preparer.page_shown = app.state.checked.append
    return app


def library_of(client) -> dict:
    page = client.get("/reader").text
    return json.loads(page.split('id="reader-data">', 1)[1].split("</script>")[0])["books"]


def test_the_question_is_asked_before_the_first_page_and_once(app):
    client = TestClient(app)
    assert library_of(client)["story"]["answered"] is False
    chapter = "/reader/books/story/chapters/0"
    refused = client.get(chapter)
    assert refused.status_code == 409 and "the book story has no answer" in refused.json()["detail"]
    url = "/reader/books/story/read-before"
    assert client.post(url, json={"read_before": True}).json() == {"read_before": True}
    assert app.state.checked == ["story"]  # its preparation goes on with the answer
    assert library_of(client)["story"]["answered"] is True
    assert client.get(chapter).status_code == 200
    stored = app.state.reader.read_before.path.read_bytes()
    assert json.loads(stored).keys() == {"time", "book", "read_before"}  # one line
    for again in (True, False):  # sent twice, or given on another device: the stored one stands
        reply = client.post(url, json={"read_before": again})
        assert (reply.status_code, reply.json()) == (200, {"read_before": True})
    assert app.state.reader.read_before.path.read_bytes() == stored


def test_the_page_asks_by_name_shows_no_other_book_with_it_and_stops_the_clock():
    run_with_node("reader_page.test.mjs", 21)


def test_sections_kept_on_the_device_in_an_older_form_are_dropped():
    run_with_node("reader_store.test.mjs", 3)


def test_what_is_no_answer_of_the_reader_is_not_stored(app):
    client = TestClient(app)
    body = {"read_before": True}
    assert client.post("/dev/reader/books/story/read-before", json=body).status_code == 403
    assert client.post("/reader/books/nothing/read-before", json=body).status_code == 404
    assert client.post("/reader/books/story/read-before", json={}).status_code == 422
    assert not app.state.reader.read_before.path.exists() and app.state.checked == []


def test_a_book_chosen_for_reading_is_offered_for_the_question_before_it_has_a_section(app):
    private = app.state.settings.private_repo
    chosen = private / "books" / "chosen" / "book.md"
    chosen.parent.mkdir()
    chosen.write_text("# 장\n\n아침이다.", encoding="utf-8")
    client = TestClient(app)
    assert "chosen-rewrite" not in library_of(client)  # not wanted: nothing of it is written
    write_choice(chosen.parent, BookChoice(RETOLD, wanted=True))
    offered = library_of(client)["chosen-rewrite"]
    assert (offered["answered"], offered["chapters"]) == (False, [])
    url = "/reader/books/chosen-rewrite/read-before"
    assert client.post(url, json={"read_before": False}).status_code == 200
    assert app.state.reader.read_before.answer("chosen") is False
    assert app.state.checked == ["chosen"]
    assert "chosen-rewrite" not in library_of(client)  # until its first section is ready


def test_the_answers_are_backed_up(app):
    assert app.state.reader.read_before.path in app.state.backup._log_paths


# --- the preparation ---


def test_no_section_is_written_before_the_answer_and_the_preparation_says_so(
    tmp_path, monkeypatch, lexicon_path
):
    pipeline = Pipeline(tmp_path, monkeypatch, lexicon_path)
    (pipeline.repo / "reader" / READ_BEFORE_FILE).unlink()
    pipeline.preparer.started({})
    pipeline.run()
    assert pipeline.published_ids() == [] and "run" not in pipeline.steps
    status = pipeline.status()
    first = status.sections[0].parts[RETELLING]
    assert first.state == WAITING and "the book story has no answer" in first.reason
    assert any("the book story has no answer" in message for message in pipeline.trouble())

    answer_read_before(pipeline.repo, BOOK)
    pipeline.check()
    assert pipeline.ready() == 7
    assert pipeline.status().sections[0].parts[RETELLING].state == DONE
    assert pipeline.status().unanswered is None


def test_the_retelling_commands_refuse_a_book_without_an_answer(tmp_path, lexicon_path):
    settings = _settings(tmp_path, lexicon_path)
    source, _ = _write_rewrite(settings, "학교에 갔다.")
    library = Library(settings)
    library.reader.load_model = lambda *evidence: MadeUpLearner()
    assert library.scorer(source, AS_RETOLD)
    library.reader.read_before.path.unlink()
    with pytest.raises(NotAnswered, match="the book story has no answer"):
        library.scorer(source, AS_RETOLD)
