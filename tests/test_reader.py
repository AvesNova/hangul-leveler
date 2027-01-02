"""The reader's private chapter and event endpoints."""

import json
import unicodedata
from collections import Counter
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from threading import Event
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from chapter_quizzes import store_quiz
from glossary_runs import write_active_run
from leveler.app.chapter_end import (
    ChapterQuizAnswers,
    ChapterRating,
    ChapterRatings,
)
from leveler.app.main import create_app
from leveler.app.reader import FROM_DISK, revision
from leveler.app.settings import AppSettings
from leveler.books.blocks import split_chapters
from leveler.books.rewritten import REWRITE_FILE
from leveler.books.word_record import SectionRecord, record_file, save_record
from leveler.learner.current_strength import MODEL_VERSION
from leveler.learner.reading_events import BOOK
from leveler.rewrite.meanings import DEFAULT_LANGUAGES, WordAnswer, recorded_units
from leveler.text import tags
from private_repo import answer_read_before, current_format_repo
from reading_snapshots import page_snapshot_fields
from records import write_code_records


def listed_in_reading_view(book, reader):
    """Make a test book count as rewritten (its own source), with its sections ready (each with
    its per-word record); the reading view lists only those."""
    count = len(split_chapters(book.read_text(encoding="utf-8"), "책"))
    sections = [{"id": f"ch{index:02d}-s01-x", "ends_chapter": True} for index in range(count)]
    info = {"source_book": book.parent.name, "sections": sections}
    (book.parent / REWRITE_FILE).write_text(json.dumps(info), encoding="utf-8")
    answer_read_before(reader.settings.private_repo, book.parent.name)
    write_code_records(reader, book.parent.name)


def test_reader_chapter_and_retryable_private_event_log(tmp_path, lexicon_path):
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
    client = TestClient(app)
    page = client.get("/reader").text
    assert "unavailable" in page
    menu = page.split('<dialog id="reader-menu"')[1].split("</dialog>")[0]
    assert '<a href="/" class="brand">hangul-leveler</a>' in menu
    assert "App home" not in page
    chapter_url = f"/reader/books/{BOOK}/chapters/0"
    assert client.get(chapter_url).status_code == 404
    book = private / "books" / BOOK / "book.md"
    book.parent.mkdir(parents=True)
    book.write_text("# 첫 장\n\n민지가 학교에 갔다.\n\n민지가 학교에 갔다.", encoding="utf-8")
    write_active_run(book, ["민지"])
    listed_in_reading_view(book, app.state.reader)
    collection = private / "books" / "story-collection" / "book.md"
    collection.parent.mkdir(parents=True)
    collection.write_text(
        "# 모음\n\n## 첫 장\n\n민지가 학교에 갔다.\n\n민지가 학교에 갔다.\n\n"
        "## 둘째 이야기\n\n아침이다.",
        encoding="utf-8",
    )
    write_active_run(collection, ["민지"])
    other_chapter_url = "/reader/books/story-collection/chapters/0"
    dictionary = private / "glosses" / "krdict_glosses.csv"
    dictionary.parent.mkdir()
    dictionary.write_text(
        "lemma,pos,homonym,sense,level,equivalent,definition,krdict_id\n"
        "학교,명사,0,1,초급,school,A place of learning.,1\n",
        encoding="utf-8",
    )

    # a stored book that is not the pipeline's reader book is offered in neither view, and its
    # chapters are not served (no broken link)
    for view in ("/reader", "/dev/reader"):
        assert "Story Collection" not in client.get(view).text
    assert client.get(other_chapter_url).status_code == 404
    listed_in_reading_view(collection, app.state.reader)
    assert "Story Collection" in client.get("/reader").text
    chapter = client.get(chapter_url)
    assert chapter.headers["cache-control"] == "no-store"
    data = chapter.json()
    school = [key for key, word in data["words"].items() if word["lemma"] == "학교"]
    assert len(school) == 2
    assert data["words"][school[0]]["meanings"] == ["school"]
    kinds = {word["lemma"]: word["kind"] for word in data["words"].values()}
    assert kinds["민지"] == "name" and kinds["학교"] == "content" and kinds["에"] == "grammar"
    assert "민지" not in {w["lemma"] for w in data["words"].values() if w["kind"] == "content"}
    assert all(word["baseline"] is None for word in data["words"].values())
    assert client.get(other_chapter_url).json()["version"] == data["version"]
    assert client.get("/reader/books/story-collection/chapters/1").status_code == 200
    assert client.get("/reader/books/story-collection/chapters/2").status_code == 404

    reading_event = {
        "id": str(uuid4()),
        "visit": str(uuid4()),
        "chapter": 0,
        "version": data["version"],
        "time": datetime.now(UTC).isoformat(),
        "elapsed_ms": 125,
        "kind": "tap",
        "page_view": str(uuid4()),
        "start": 0,
        "end": 3,
        "word": school[0],
    }
    for _ in range(2):
        assert client.post("/reader/events", json={"events": [reading_event]}).status_code == 200
    viewed = {
        **reading_event,
        "id": str(uuid4()),
        "kind": "shown",
        "word": None,
        "start": 2,
        "baseline": {school[0]: None},
        **page_snapshot_fields({school[0]: "학교"}),
    }
    assert client.post("/reader/events", json={"events": [viewed]}).status_code == 200
    lines = (private / "reader" / "events.jsonl").read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["word"] == school[0]

    # An event the log cannot accept (an older client's page view without kinds, a tap with a
    # field the log no longer has) is set aside as sent; the rest of its batch is still logged.
    old_view = {key: value for key, value in viewed.items() if key != "kinds"}
    old_view["id"] = str(uuid4())
    old_tap = {**reading_event, "id": str(uuid4()), "tap_area": "attachment"}
    fresh_view = {**viewed, "id": str(uuid4())}
    response = client.post("/reader/events", json={"events": [old_view, old_tap, fresh_view]})
    assert response.json() == {"saved": 1, "set_aside": 2}
    refused = (private / "reader" / "refused_events.jsonl").read_text().splitlines()
    assert [json.loads(line)["event"] for line in refused] == json.loads(
        json.dumps([old_view, old_tap])
    )
    lines = (private / "reader" / "events.jsonl").read_text().splitlines()
    assert len(lines) == 3 and json.loads(lines[2])["id"] == fresh_view["id"]
    lines = lines[:2]

    # The dev view logs apart: its events never reach the reading log, and its marks are its own.
    dev_tap = {**reading_event, "id": str(uuid4())}
    assert client.post("/dev/reader/events", json={"events": [dev_tap]}).status_code == 200
    assert (private / "reader" / "dev" / "events.jsonl").read_text().count(dev_tap["id"]) == 1
    assert dev_tap["id"] not in (private / "reader" / "events.jsonl").read_text()
    assert client.get("/dev/reader/books/" + BOOK + "/chapters/0").json()["marks"] == [school[0]]
    dev_check = {
        **reading_event,
        "id": str(uuid4()),
        "kind": "check",
        "time": (datetime.fromisoformat(reading_event["time"]) + timedelta(seconds=2)).isoformat(),
    }
    assert client.post("/dev/reader/events", json={"events": [dev_check]}).status_code == 200
    dev_chapter = client.get("/dev/reader/books/" + BOOK + "/chapters/0").json()
    assert dev_chapter["marks"] == [] and dev_chapter["checks"] == [school[0]]
    assert "DEV" in client.get("/dev/reader").text and "DEV" not in client.get("/reader").text
    del app.state.reader.reading_log.history  # reconstruct from disk like a restarted server
    assert client.get(chapter_url).json()["marks"] == [school[0]]
    assert client.get(chapter_url).json()["position"] == 2
    assert client.get(other_chapter_url).json()["marks"] == []
    assert client.get(other_chapter_url).json()["position"] == 0
    assert (
        client.post(
            "/reader/events",
            json={
                "events": [{**viewed, "id": str(uuid4()), "book": "story-collection", "start": 1}]
            },
        ).status_code
        == 200
    )
    assert client.get(other_chapter_url).json()["position"] == 1
    assert client.get(chapter_url).json()["position"] == 2
    home = client.get("/reader").text.split('id="reader-data">', 1)[1].split("</script>", 1)[0]
    library = json.loads(home)
    assert library["active"] == "story-collection"
    assert library["books"][BOOK]["resume"] == 0
    assert library["books"]["story-collection"]["chapters"] == ["첫 장", "둘째 이야기"]
    # a book whose sections are not ready again (their records are being made) stays listed
    # where the reader was, not dropped or sent back to its start
    record_file(book, 0).unlink()
    page = client.get("/reader").text.split('id="reader-data">', 1)[1].split("</script>", 1)[0]
    waiting = json.loads(page)["books"][BOOK]
    assert (waiting["chapters"], waiting["resume"]) == ([], 0)
    write_code_records(app.state.reader, BOOK)
    # a book read before, that is no reader's book of the pipeline now (read chapter by chapter
    # once): not listed, its place and records kept, its chapters not served
    reader_info = collection.parent / REWRITE_FILE
    kept = reader_info.read_text(encoding="utf-8")
    reader_info.unlink()
    page = client.get("/reader").text.split('id="reader-data">', 1)[1].split("</script>", 1)[0]
    assert "story-collection" not in json.loads(page)["books"]
    assert client.get(other_chapter_url).status_code == 404
    reader_info.write_text(kept, encoding="utf-8")

    undo = {
        **reading_event,
        "id": str(uuid4()),
        "kind": "undo",
        "time": (datetime.fromisoformat(reading_event["time"]) + timedelta(seconds=1)).isoformat(),
    }
    delayed_tap = {**reading_event, "id": str(uuid4())}
    batch = {"events": [undo, delayed_tap, undo]}
    assert client.post("/reader/events", json=batch).status_code == 200
    del app.state.reader.reading_log.history
    assert client.get(chapter_url).json()["marks"] == []
    assert client.get(chapter_url).json()["position"] == 2


def test_chapter_difficulty_and_quiz_readout_use_the_same_reading_log(
    tmp_path,
    lexicon_path,
):
    import pytest

    from leveler.learner.reading_events import ReadingEvent

    settings = AppSettings(
        lexicon=lexicon_path,
        private_repo=current_format_repo(tmp_path / "private"),
        observations=tmp_path / "no-quizzes.jsonl",
        facts=tmp_path / "no-facts.json",
        cache_dir=tmp_path / "cache",
        prepare_plans_on_startup=False,
    )
    reader = create_app(settings).state.reader
    book = reader.books_dir / "book" / "book.md"
    book.parent.mkdir(parents=True)
    book.write_text("# 장\n\n나는 학교에 갔다.", encoding="utf-8")
    title, body = reader.chapters(book)[0]
    old = reader.chapter_data(book, 0, title, body)
    assert old["difficulty"]["expected_lookups"] is None

    page = dict(
        visit=uuid4(),
        page_view=uuid4(),
        book="book",
        chapter=0,
        version=old["version"],
        time=datetime.now(UTC),
        start=0,
        end=3,
    )
    reader.reading_log.append(
        [
            ReadingEvent(
                id=uuid4(),
                kind="shown",
                elapsed_ms=0,
                **page,
                baseline=dict.fromkeys(old["words"]),
                **{
                    **page_snapshot_fields(
                        {word: row["lemma"] for word, row in old["words"].items()}
                    ),
                    "kinds": {word: row["kind"] for word, row in old["words"].items()},
                    "tappable_kinds": sorted({row["kind"] for row in old["words"].values()}),
                },
            ),
            ReadingEvent(id=uuid4(), kind="advance", elapsed_ms=6000, **page),
        ]
    )
    # The page built last is returned at once; the model is fitted on the new evidence and the
    # page built again behind the reader's back.
    assert reader.chapter_data(book, 0, title, body)["baseline_model"] is None
    reader.background.wait()
    new = reader.chapter_data(book, 0, title, body)
    assert new["version"] == old["version"]
    assert new["baseline_model"] == f"shared_continuous_strength_v{MODEL_VERSION}"
    assert new["difficulty"]["expected_lookups"] == pytest.approx(
        sum(1 - row["baseline"] for row in new["words"].values() if row["kind"] == "content")
    )
    assert all(row["baseline"] is None for row in new["words"].values() if row["kind"] != "content")
    learner = reader.learner()
    (school,) = learner.words_of_spellings([("학교", tags.NOUN)])
    assert school in learner.rows  # the page's evidence is booked under the distinct word
    features = [learner.source.features_of_word(school)]
    assert reader.learner() is learner
    assert learner.word_reading(school, school, 0) > learner.readout([school], features).recall[0]


def test_reader_removes_markup_and_does_not_score_headings_or_contents(tmp_path, lexicon_path):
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
    client = TestClient(app)
    book = private / "books" / "markup-book" / "book.md"
    book.parent.mkdir(parents=True)
    book.write_text(
        '# 처음으로\n\n<image src="a1" width="10" height="20" /> \n\n<pagebreak />\n\n'
        "**[목차]**\n\n학교\n\n1. 학생들\n\n"
        '# 본문\n\n본문\n\n학교에 갔다.<pagebreak /> 그리고 <img src="b.png"> 집에 왔다.',
        encoding="utf-8",
    )
    listed_in_reading_view(book, app.state.reader)
    contents = client.get("/reader/books/markup-book/chapters/0").json()
    assert contents["words"] == {} and contents["difficulty"]["content_tokens"] == 0
    assert [group[0][0][0] for group in contents["paragraphs"]] == ["**[목차]**", "학교", "1."]
    body = client.get("/reader/books/markup-book/chapters/1").json()
    shown = json.dumps(body["paragraphs"], ensure_ascii=False)
    assert "<" not in shown and "image" not in shown and "pagebreak" not in shown
    assert {word["lemma"] for word in body["words"].values()} >= {"학교", "집"}
    assert body["words"] and all(key.startswith("1:") for key in body["words"])  # 0: the title


def test_decomposed_hangul_and_zero_width_text_keeps_spans_and_layout_in_agreement(
    tmp_path, lexicon_path
):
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
    client = TestClient(app)
    book = private / "books" / "odd-text" / "book.md"
    book.parent.mkdir(parents=True)
    decomposed = unicodedata.normalize("NFD", "학교에")
    book.write_text(f"# 장\n\n집​에서 {decomposed} 갔다.", encoding="utf-8")
    listed_in_reading_view(book, app.state.reader)
    data = client.get("/reader/books/odd-text/chapters/0").json()
    layout = data["layout"]
    text = layout["paragraphs"][0]["text"]
    assert text == "집에서 학교에 갔다."
    assert data["words"]
    for word in layout["words"].values():
        assert text[word["start"] : word["end"]] == word["surface"]
    assert {word["lemma"] for word in data["words"].values()} >= {"학교"}


def test_rewritten_book_names_and_glosses(tmp_path, lexicon_path):
    from leveler.rewrite.run import write_book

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
    client = TestClient(app)
    source = private / "books" / "story" / "book.md"
    source.parent.mkdir(parents=True)
    source.write_text("# 장\n\n민지가 학교에 갔다.", encoding="utf-8")
    write_active_run(source, ["민지"])
    record = {
        "id": "ch00-s01-x",
        "title": "장 (1/1)",
        "level": "at level",
        "lost_facts": 0,
        "number": 1,
        "count": 1,
        "paragraphs": ["민지가 가운(gown)을 입고 학교에 갔다."],
    }
    write_book(private / "books", "story", tmp_path / "run", [record])
    answer_read_before(private, "story")

    def listed() -> list[str]:
        page = client.get("/reader").text
        return list(
            json.loads(page.split('id="reader-data">', 1)[1].split("</script>")[0])["books"]
        )

    # Published, but without its per-word record the section is not ready: not offered
    url = "/reader/books/story-rewrite/chapters/0"
    assert listed() == [] and client.get(url).status_code == 404
    reader = app.state.reader
    book = reader.books()["story-rewrite"]
    analysed = reader.rendered_chapter("story-rewrite", 0, from_record=False)
    lexicon = reader.lexicon(revision(reader.settings.lexicon))

    def record_of(text_version, words=(), grammar=()) -> SectionRecord:
        """The section's record as the meanings step makes it from these answers."""
        entries = recorded_units(
            analysed["layout"].paragraph_texts,
            analysed["units"],
            lexicon,
            {
                word_id: WordAnswer(meaning, None, None, None)
                for word_id, meaning in dict(words).items()
            },
            dict(grammar),
            Counter(),
        )
        return SectionRecord(text_version, DEFAULT_LANGUAGES, "m", None, entries)

    school = next(key for key, unit in analysed["units"].items() if unit.resolved.lemma == "학교")
    particle = next(key for key, unit in analysed["units"].items() if unit.resolved.lemma == "에")
    # A record of another text of the section does not make it ready
    save_record(book, 0, record_of("0" * 16, {school: "school"}))
    assert listed() == [] and client.get(url).status_code == 404
    save_record(book, 0, record_of(analysed["version"]), remake=True)
    assert listed() == ["story-rewrite"]
    data = client.get(url).json()
    assert data["context"] == {} and data["constructions"] == {}  # no meaning was written
    kinds = {word["lemma"]: word["kind"] for word in data["words"].values()}
    assert kinds["민지"] == "name"  # the source book's names list
    assert "gown" not in kinds  # an English gloss is never tappable
    pieces = [piece for group in data["paragraphs"][0] for piece in group]
    assert ["(gown)", None, True] in pieces
    # Meanings in context reach the popup by word id, from the per-word record of the text
    save_record(book, 0, record_of(data["version"], {school: "school"}), remake=True)
    shown = client.get(url).json()
    assert shown["context"] == {school: "school"} and shown["constructions"] == {}
    # the page is the record's: every position, its kind and its distinct word
    assert {key: (word["lemma"], word["kind"]) for key, word in shown["words"].items()} == {
        key: (word["lemma"], word["kind"]) for key, word in data["words"].items()
    }
    assert shown["words"][school]["word"] == analysed["units"][school].resolved.word
    assert shown["words"][particle]["word"] is None
    assert shown["paragraphs"] == data["paragraphs"] and shown["layout"] == data["layout"]
    # A grammar point is shown only when every piece of it is on the page.
    point = {"form": "에", "meaning": "to"}
    grammar = {particle: {**point, "group": [particle, "9:9"]}}
    save_record(book, 0, record_of(data["version"], grammar=grammar), remake=True)
    shown = client.get(url).json()
    assert shown["context"] == {} and shown["constructions"] == {}
    grammar = {particle: {**point, "group": [particle]}}
    save_record(book, 0, record_of(data["version"], grammar=grammar), remake=True)
    shown = client.get(url).json()
    assert shown["context"] == {particle: "to"}
    assert shown["constructions"] == {particle: {"form": "에", "group": [particle]}}


CHAPTER_TEXT = "민지가 학교에 갔다."


@pytest.fixture
def retold(tmp_path, lexicon_path):
    """A client of a retold book of two source chapters: the first in two sections, the second in
    one; no chapter has a quiz yet."""
    from leveler.rewrite.run import write_book

    private = current_format_repo(tmp_path / "external")
    settings = AppSettings(
        lexicon=lexicon_path,
        private_repo=private,
        data_dir=tmp_path,
        observations=tmp_path / "no-observations.jsonl",
        prepare_plans_on_startup=False,
    )
    client = TestClient(create_app(settings))
    client.source = private / "books" / "story" / "book.md"
    client.source.parent.mkdir(parents=True)
    client.source.write_text(f"# 하나\n\n{CHAPTER_TEXT}\n\n# 둘\n\n아침이다.\n", encoding="utf-8")
    write_active_run(client.source, ["민지"])
    records = [
        {
            "id": f"ch{chapter:02d}-s{number:02d}-x", "title": f"장 ({number}/{count})",
            "level": "at level", "lost_facts": 0, "number": number, "count": count,
            "paragraphs": [CHAPTER_TEXT],
        }
        for chapter, number, count in ((0, 1, 2), (0, 2, 2), (1, 1, 1))
    ]  # fmt: skip
    write_book(private / "books", "story", tmp_path / "run", records)
    answer_read_before(private, "story")
    write_code_records(client.app.state.reader, "story-rewrite")
    client.logs = private / "reader"
    client.logs.mkdir(exist_ok=True)
    return client


def section_url(number: int) -> str:
    return f"/reader/books/story-rewrite/chapters/{number}"


RATING = {"id": "r1", "ease": 4, "enjoyment": 5, "time": "2026-12-16T12:00:00Z"}
NOTHING_ANSWERED = {"rated": False, "quiz": None, "questions": [], "answered": {}}


def test_only_the_last_section_of_a_chapter_asks_for_a_rating_and_the_chapters_quiz(retold):
    store_quiz(retold.source, 0)
    ends = [retold.get(section_url(number)).json()["chapter_end"] for number in range(3)]
    assert ends[0] is None  # the reader goes straight on
    assert ends[1]["rated"] is False and ends[1]["answered"] == {}
    assert ends[1]["questions"] == [
        {"question": f"question {number}?", "options": list("vwxyz")} for number in (0, 1)
    ]  # without the key
    assert ends[2] == NOTHING_ANSWERED  # a chapter without a quiz: the rating only
    for what, body in (("rating", RATING), ("quiz", {**ANSWER, "quiz": ends[1]["quiz"]})):
        assert retold.post(f"{section_url(0)}/{what}", json=body).status_code == 404
    assert retold.post(f"{section_url(2)}/quiz", json={**ANSWER, "quiz": "x"}).status_code == 404
    store_quiz(retold.source, 1, answers="")  # made, but no question was kept
    end = retold.get(section_url(2)).json()["chapter_end"]
    assert end["questions"] == [] and end["rated"] is False
    assert not list(retold.logs.glob("*_quizzes.jsonl"))


ANSWER = {"id": "a1", "question": 0, "choice": "B", "time": "2026-12-16T12:00:00Z"}


def test_a_chapters_quiz_is_graded_on_the_server_and_a_misclick_replaced(retold):
    store_quiz(retold.source, 0)
    url = section_url(1)
    answer = {**ANSWER, "quiz": retold.get(url).json()["chapter_end"]["quiz"]}
    reply = retold.post(f"{url}/quiz", json=answer).json()
    assert reply == {"key": "C", "correct": False, "id": "a1"}
    assert retold.post(f"{url}/quiz", json=answer).json()["id"] == "a1"  # a retry is logged once
    fixed = {**answer, "id": "a2", "choice": "C", "replaces": "a1"}
    assert retold.post(f"{url}/quiz", json=fixed).json()["correct"] is True
    assert retold.post(f"{url}/quiz", json={**answer, "question": 9}).status_code == 404
    assert retold.post(f"{url}/quiz", json={**answer, "quiz": "another"}).status_code == 404
    assert retold.post(f"{url}/quiz", json={**answer, "choice": "Z"}).status_code == 422
    unknown = {**answer, "id": "a3", "question": 1, "choice": None}  # "I don't know"
    assert retold.post(f"{url}/quiz", json=unknown).json()["correct"] is False

    logged = (retold.logs / "chapter_quizzes.jsonl").read_text().splitlines()
    lines = [json.loads(line) for line in logged]
    assert [(line["id"], line["source_chapter"], line["key"]) for line in lines] == [
        ("a1", 0, "C"), ("a2", 0, "C"), ("a3", 0, "A"),
    ]  # fmt: skip
    assert retold.get(url).json()["chapter_end"]["answered"] == {
        "0": {"choice": "C", "key": "C", "id": "a2"},
        "1": {"choice": None, "key": "A", "id": "a3"},
    }


def test_a_chapter_is_rated_once(retold):
    url = section_url(2)
    assert retold.post(f"{url}/rating", json=RATING).json() == {"ease": 4, "enjoyment": 5}
    retold.post(f"{url}/rating", json=RATING)
    # another device still asked for it: answered with the first, which stands
    second = retold.post(f"{url}/rating", json={**RATING, "id": "r2", "ease": 1})
    assert (second.status_code, second.json()) == (200, {"ease": 4, "enjoyment": 5})
    assert retold.post(f"{url}/rating", json={**RATING, "ease": 6}).status_code == 422
    (line,) = (retold.logs / "chapter_ratings.jsonl").read_text().splitlines()
    logged = json.loads(line)
    assert (logged["id"], logged["source_chapter"], logged["ease"]) == ("r1", 1, 4)
    assert retold.get(url).json()["chapter_end"]["rated"] is True
    assert retold.get(section_url(1)).json()["chapter_end"]["rated"] is False


def test_a_chapter_partly_read_with_quizzes_by_section_still_gets_its_own(retold):
    """The logs of the sections' own quizzes and ratings stay as they are. A chapter whose
    earlier section was asked is asked at its end; one whose last section was is not again."""
    store_quiz(retold.source, 0)
    store_quiz(retold.source, 1)
    old = {"book": "story-rewrite", "section": "ch00-s01-x"}
    quizzes, ratings = (retold.logs / f"section_{kind}.jsonl" for kind in ("quizzes", "ratings"))
    for log in (quizzes, ratings):
        log.write_text(json.dumps(old) + "\n", encoding="utf-8")
    assert retold.get(section_url(0)).json()["chapter_end"] is None
    assert len(retold.get(section_url(1)).json()["chapter_end"]["questions"]) == 2
    for log, section in ((quizzes, "ch00-s02-x"), (ratings, "ch01-s01-x")):  # either is enough
        with log.open("a", encoding="utf-8") as file:
            file.write(json.dumps({**old, "section": section}) + "\n")
    before = quizzes.read_bytes(), ratings.read_bytes()
    assert retold.get(section_url(1)).json()["chapter_end"] is None
    assert retold.get(section_url(2)).json()["chapter_end"] is None
    assert (quizzes.read_bytes(), ratings.read_bytes()) == before


LOGGED_RATING = {
    "id": "r0", "time": "2026-12-13T12:00:00Z", "book": "story-rewrite", "source_chapter": 0,
    "ease": 4, "enjoyment": 5,
}  # fmt: skip


def without(field: str) -> dict:
    return {name: value for name, value in LOGGED_RATING.items() if name != field}


@pytest.mark.parametrize(
    "line",
    [
        *(without(field) for field in LOGGED_RATING),
        {**LOGGED_RATING, "section": "ch00-s01-x"},  # a field too many
        {**LOGGED_RATING, "ease": 6},
        {**LOGGED_RATING, "enjoyment": 0},
        {**LOGGED_RATING, "ease": None},
        {**LOGGED_RATING, "ease": "4"},
        {**LOGGED_RATING, "enjoyment": 4.0},
        [],
    ],
)
def test_a_rating_line_of_any_other_form_is_refused(tmp_path, line):
    ratings = ChapterRatings(tmp_path)
    log = tmp_path / "chapter_ratings.jsonl"
    log.write_text(json.dumps(LOGGED_RATING) + "\n", encoding="utf-8")
    assert ratings.rated("story-rewrite", 0)
    assert not ratings.rated("story-rewrite", 1) and not ratings.rated("other-rewrite", 0)
    log.write_text(f"{json.dumps(LOGGED_RATING)}\n{json.dumps(line)}\n", encoding="utf-8")
    stored = log.read_bytes()
    with pytest.raises(ValueError, match="chapter_ratings.jsonl, line 2: not a line of it"):
        ratings.rated("story-rewrite", 0)
    with pytest.raises(ValueError, match="line 2: not a line of it"):
        ratings.record("story-rewrite", 0, ChapterRating(**RATING))
    assert log.read_bytes() == stored


def test_an_answer_line_of_another_form_is_refused(tmp_path):
    (tmp_path / "chapter_quizzes.jsonl").write_text('{"id": "a1"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="chapter_quizzes.jsonl, line 1: not a line of it"):
        ChapterQuizAnswers(tmp_path).answers("story-rewrite", "ch00-x")


def test_stored_marks_go_to_the_units_that_now_hold_their_positions():
    from leveler.app.reader import marks_on_current_units

    # Today 0:0-0:4 is one unit; an older analysis had 0:0-0:2 and 0:2-0:4. 1:5 is unchanged.
    places = {
        "0:0": {"paragraph": 0, "start": 0, "end": 4},
        "0:5": {"paragraph": 0, "start": 5, "end": 7},
        "1:5": {"paragraph": 1, "start": 5, "end": 6},
    }
    # tapped if any mark in the unit is a tap; a position in no unit (0:4, 2:0) carries no mark
    assert marks_on_current_units(places, ["0:2", "0:4", "2:0"], ["0:0", "1:5"]) == (
        ["0:0"],
        ["1:5"],
    )
    assert marks_on_current_units(places, [], ["0:0", "0:2", "0:5"]) == ([], ["0:0", "0:5"])


def test_the_next_section_is_built_before_it_is_asked_for(tmp_path, lexicon_path):
    private = current_format_repo(tmp_path / "external")
    app = create_app(
        AppSettings(
            lexicon=lexicon_path,
            private_repo=private,
            data_dir=tmp_path,
            observations=tmp_path / "no-observations.jsonl",
            cache_dir=tmp_path / "cache",
            prepare_plans_on_startup=False,
        )
    )
    reader = app.state.reader
    book = private / "books" / "story" / "book.md"
    book.parent.mkdir(parents=True)
    book.write_text(
        "# 책\n\n## 하나\n\n민지가 학교에 갔다.\n\n## 둘\n\n아침이다.", encoding="utf-8"
    )
    listed_in_reading_view(book, reader)
    client = TestClient(app)
    first = client.get("/dev/reader/books/story/chapters/0").json()
    assert first["chapters"] == ["하나", "둘"]
    reader.background.wait()
    built = reader.pages["story", 1]
    reader.prepare = None  # nothing is built for a request that finds its page stored
    second = client.get("/dev/reader/books/story/chapters/1").json()
    assert second["version"] == built.data["version"] and second["position"] == 0
    reader.background.wait()
    assert reader.pages["story", 1] is built  # same text, same model: left as it is

    # After a restart the saved page is served without building; a changed text is built.
    restarted = create_app(app.state.settings)
    again = restarted.state.reader
    again.prepare = None
    # Background jobs run one at a time, in order: the rebuild the request queues cannot start
    # (and find nothing to build with) before the test has looked at the page from disk.
    rebuild_may_start = Event()
    again.background.submit("held back by the test", rebuild_may_start.wait)
    try:
        assert TestClient(restarted).get("/dev/reader/books/story/chapters/1").json() == second
        assert again.pages["story", 1].learner is FROM_DISK
        again.prepare = lru_cache(maxsize=8)(again._prepare)
    finally:
        rebuild_may_start.set()
    again.background.wait()
    assert again.pages["story", 1].learner is None  # built again, with the current model (none)
    book.write_text(
        book.read_text(encoding="utf-8").replace("아침이다", "저녁이다"), encoding="utf-8"
    )
    listed_in_reading_view(book, reader)  # its record made again: a changed text is not ready
    changed = TestClient(restarted).get("/dev/reader/books/story/chapters/1").json()
    assert changed["version"] != second["version"]

    # A section written while the book is open is listed, and built when its text changes.
    reader.prepare = lru_cache(maxsize=8)(reader._prepare)
    book.write_text(book.read_text(encoding="utf-8") + "\n\n## 셋\n\n밤이다.", encoding="utf-8")
    listed_in_reading_view(book, reader)
    assert client.get("/dev/reader/books/story/chapters/2").json()["chapters"][-1] == "셋"
    assert client.get("/dev/reader/books/story/chapters/3").status_code == 404


def test_a_page_built_in_the_background_during_a_request_is_served_from_memory(
    tmp_path, lexicon_path
):
    """The request looks for the page, finds none, and the background build finishes before it
    looks on disk: it serves the page just built, not the copy of it read back from the file
    (which would count as built by an unknown model and be built a second time)."""
    private = current_format_repo(tmp_path / "external")
    settings = AppSettings(
        lexicon=lexicon_path,
        private_repo=private,
        data_dir=tmp_path,
        observations=tmp_path / "no-observations.jsonl",
        cache_dir=tmp_path / "cache",
        prepare_plans_on_startup=False,
    )
    reader = create_app(settings).state.reader
    book = private / "books" / "story" / "book.md"
    book.parent.mkdir(parents=True)
    book.write_text("# 책\n\n## 하나\n\n민지가 학교에 갔다.", encoding="utf-8")

    class PagesBuiltRightAfterTheFirstLook(dict):
        looked = False

        def get(self, key, default=None):
            found = super().get(key, default)
            if not self.looked:
                self.looked = True
                reader.prepare_ahead(*key)
                reader.background.wait()
            return found

    reader.pages = PagesBuiltRightAfterTheFirstLook()
    title, body = reader.chapters(book)[0]
    data = reader.page(book, 0, title, body)
    reader.background.wait()
    built = reader.pages["story", 0]
    assert reader.page_file("story", 0).is_file()
    assert built.learner is not FROM_DISK and data is built.data


def test_a_page_does_not_wait_for_the_first_fit(tmp_path, lexicon_path):
    """After a restart the first fit can take minutes (every fit behind the repeat curve is made
    again when early evidence has changed). A page with no stored copy is shown meanwhile,
    without forecasts, and is built again once the model is there."""
    private = current_format_repo(tmp_path / "external")
    settings = AppSettings(
        lexicon=lexicon_path,
        private_repo=private,
        data_dir=tmp_path,
        observations=tmp_path / "no-observations.jsonl",
        cache_dir=tmp_path / "cache",
        prepare_plans_on_startup=False,
    )
    reader = create_app(settings).state.reader
    book = private / "books" / "story" / "book.md"
    book.parent.mkdir(parents=True)
    book.write_text("# 책\n\n## 하나\n\n민지가 학교에 갔다.", encoding="utf-8")
    fit_may_finish = Event()
    fits_ended: list[bool] = []

    def fit_held_back(*_evidence):
        # A request that waited for this fit would get its page only after the timeout.
        fits_ended.append(fit_may_finish.wait(timeout=20))
        return None

    reader.load_model = fit_held_back
    reader.background.submit("model", reader.learner)
    title, body = reader.chapters(book)[0]
    try:
        data = reader.page(book, 0, title, body)
        assert fits_ended == []  # the page came back while the fit was still running
        assert data["baseline_model"] is None and data["paragraphs"]
    finally:
        fit_may_finish.set()
    reader.background.wait()
    assert fits_ended and all(fits_ended)


def test_a_section_says_what_follows_it(tmp_path, lexicon_path):
    from leveler.rewrite.run import write_book

    private = current_format_repo(tmp_path / "external")
    client = TestClient(
        create_app(
            AppSettings(
                lexicon=lexicon_path,
                private_repo=private,
                data_dir=tmp_path,
                observations=tmp_path / "no-observations.jsonl",
                prepare_plans_on_startup=False,
            )
        )
    )
    source = private / "books" / "story" / "book.md"
    source.parent.mkdir(parents=True)
    source.write_text(
        "# 책\n\n## 하나\n\n민지가 학교에 갔다.\n\n## 둘\n\n아침이다.\n\n## 셋\n\n밤이다.",
        encoding="utf-8",
    )
    write_active_run(source, ["민지"])
    answer_read_before(private, "story")

    def section(chapter, number):
        return {
            "id": f"ch{chapter:02d}-s{number:02d}-x",
            "title": f"장 ({number}/2)",
            "level": "at level",
            "lost_facts": 0,
            "number": number,
            "count": 1,
            "paragraphs": ["민지가 학교에 갔다."],
        }

    def following(book, chapter):
        response = client.get(f"/reader/books/{book}/chapters/{chapter}")
        assert response.status_code == 200
        return response.json()["following"]

    # Written up to the source's second chapter of three: the source has more text.
    write_book(private / "books", "story", tmp_path / "run", [section(0, 1), section(1, 1)])
    reader = client.app.state.reader
    write_code_records(reader, "story-rewrite", [0])
    # the second section is published, without its record: it is being prepared
    assert following("story-rewrite", 0) == "not_written_yet"
    assert client.get("/reader/books/story-rewrite/chapters/1").status_code == 404
    write_code_records(reader, "story-rewrite", [1])
    assert following("story-rewrite", 0) == "written"
    assert following("story-rewrite", 1) == "not_written_yet"
    assert client.get("/reader/books/story-rewrite/chapters/2").status_code == 404

    # Written up to the source's last chapter: the book may be over, or its sections left.
    write_book(
        private / "books", "story", tmp_path / "run", [section(0, 1), section(1, 1), section(2, 1)]
    )
    write_code_records(reader, "story-rewrite", [2])
    assert following("story-rewrite", 1) == "written"
    assert following("story-rewrite", 2) == "unknown"
    assert client.get("/reader/books/story/chapters/0").status_code == 404  # the source


def test_flagged_passages_are_logged_once_and_bad_ones_are_set_aside(tmp_path, lexicon_path):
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
    client = TestClient(app)
    flag = {
        "id": "7f1c5b0e-6f0e-4d0e-9b46-0d7f4f1f2a10",
        "time": "2026-12-22T01:00:00Z",
        "book": "story-rewrite",
        "chapter": 3,
        "version": "0123456789abcdef",
        "first_group": 4,
        "last_group": 6,
        "text": "의자를 들어 밀었다.",
        "context": "민지가 의자를 들어 밀었다. 의자가 넘어졌다.",
        "note": "pushed? the next sentence says it was thrown",
    }
    assert client.post("/reader/flags", json={"flags": [flag]}).json() == {
        "saved": 1,
        "set_aside": 0,
    }
    # sent again after a lost answer: confirmed, logged once
    other = {**flag, "id": "7f1c5b0e-6f0e-4d0e-9b46-0d7f4f1f2a11", "note": ""}
    assert client.post("/reader/flags", json={"flags": [flag, other]}).json()["saved"] == 2
    log = private / "reader" / "passage_flags.jsonl"
    logged = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [line["note"] for line in logged] == [flag["note"], ""]
    assert logged[0] == {**flag, "time": "2026-12-22T01:00:00Z"}

    # a flag the log cannot hold is kept beside it with the reason, and the queue moves on
    bad = [
        {**flag, "id": "7f1c5b0e-6f0e-4d0e-9b46-0d7f4f1f2a12", "text": "not in the context"},
        {**flag, "id": "7f1c5b0e-6f0e-4d0e-9b46-0d7f4f1f2a13", "first_group": 7},
        {**flag, "id": "7f1c5b0e-6f0e-4d0e-9b46-0d7f4f1f2a14", "colour": "red"},
    ]
    assert client.post("/reader/flags", json={"flags": bad}).json() == {"saved": 0, "set_aside": 3}
    assert len(log.read_text(encoding="utf-8").splitlines()) == 2
    refused = private / "reader" / "refused_passage_flags.jsonl"
    kept = [json.loads(line) for line in refused.read_text(encoding="utf-8").splitlines()]
    assert [line["flag"] for line in kept] == bad
    assert "part of its context" in kept[0]["reason"]

    # the dev view flags apart from real reading; the backup takes both logs
    assert client.post("/dev/reader/flags", json={"flags": [flag]}).json()["saved"] == 1
    dev_log = private / "reader" / "dev" / "passage_flags.jsonl"
    assert len(dev_log.read_text(encoding="utf-8").splitlines()) == 1
    assert {log, dev_log} <= set(app.state.backup._log_paths)

    page = client.get("/reader").text
    assert 'id="passage-flag"' in page and 'id="passage-flag-note"' in page
    script = client.get("/static/passage_flag.js").text
    assert "export function passageFlags(" in script
    assert "export async function sendFlags(" in script
    reader_script = client.get("/static/reader.js").text
    assert "flags.start(index)" in reader_script
    assert "document.elementFromPoint(" in reader_script and "flags.showPanel()" in reader_script
    assert "Press and hold a word, then drag, to flag a passage." in client.get("/reader").text
    assert "sendReading" in client.get("/static/sync.js").text
    assert "postFlags]" in client.get("/static/reader_events.js").text  # Sync sends the flags too
