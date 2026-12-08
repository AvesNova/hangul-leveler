"""The reader's private chapter and event endpoints."""

import json
import unicodedata
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from fastapi.testclient import TestClient

from leveler.app.main import create_app
from leveler.app.reader import BOOK
from leveler.app.settings import AppSettings
from reading_snapshots import page_snapshot_fields


def test_reader_chapter_and_retryable_private_event_log(tmp_path, lexicon_path):
    private = tmp_path / "external"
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
    assert "unavailable" in client.get("/reader").text
    chapter_url = f"/reader/books/{BOOK}/chapters/0"
    assert client.get(chapter_url).status_code == 404
    book = private / "books" / BOOK / "book.md"
    book.parent.mkdir(parents=True)
    book.write_text("# 첫 장\n\n민지가 학교에 갔다.\n\n민지가 학교에 갔다.", encoding="utf-8")
    book.with_name("names.txt").write_text("민지\n", encoding="utf-8")
    collection = private / "books" / "story-collection" / "book.md"
    collection.parent.mkdir(parents=True)
    collection.write_text(
        "# 모음\n\n## 첫 장\n\n민지가 학교에 갔다.\n\n민지가 학교에 갔다.\n\n"
        "## 둘째 이야기\n\n아침이다.",
        encoding="utf-8",
    )
    collection.with_name("names.txt").write_text("민지\n", encoding="utf-8")
    other_chapter_url = "/reader/books/story-collection/chapters/0"
    dictionary = private / "glosses" / "krdict_glosses.csv"
    dictionary.parent.mkdir()
    dictionary.write_text(
        "lemma,pos,homonym,sense,level,equivalent\n학교,명사,0,1,초급,school\n",
        encoding="utf-8",
    )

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
    del app.state.reader.history  # reconstruct from disk like a restarted server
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

    undo = {
        **reading_event,
        "id": str(uuid4()),
        "kind": "undo",
        "time": (datetime.fromisoformat(reading_event["time"]) + timedelta(seconds=1)).isoformat(),
    }
    delayed_tap = {**reading_event, "id": str(uuid4())}
    batch = {"events": [undo, delayed_tap, undo]}
    assert client.post("/reader/events", json=batch).status_code == 200
    del app.state.reader.history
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
        private_repo=tmp_path / "private",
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
    reader.append(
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
            ReadingEvent(id=uuid4(), kind="advance", elapsed_ms=1000, **page),
        ]
    )
    new = reader.chapter_data(book, 0, title, body)
    assert new["version"] == old["version"]
    assert new["baseline_model"] == "shared_continuous_strength"
    assert new["difficulty"]["expected_lookups"] == pytest.approx(
        sum(1 - row["baseline"] for row in new["words"].values() if row["kind"] == "content")
    )
    assert all(row["baseline"] is None for row in new["words"].values() if row["kind"] != "content")
    learner = reader.learner()
    features = [learner.source.features("학교")]
    assert reader.learner() is learner
    assert learner.word_reading("학교") > learner.readout(["학교"], features).recall[0]


def test_reader_removes_markup_and_does_not_score_headings_or_contents(tmp_path, lexicon_path):
    private = tmp_path / "external"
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
    private = tmp_path / "external"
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
    data = client.get("/reader/books/odd-text/chapters/0").json()
    layout = data["layout"]
    text = layout["paragraphs"][0]["text"]
    assert text == "집에서 학교에 갔다."
    assert data["words"]
    for word in layout["words"].values():
        assert text[word["start"] : word["end"]] == word["surface"]
    assert {word["lemma"] for word in data["words"].values()} >= {"학교"}
