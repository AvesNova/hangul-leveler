"""The blind paragraph comparison page and the pairs it shows."""

import json

from fastapi.testclient import TestClient

from leveler.app.main import create_app
from leveler.app.settings import AppSettings
from leveler.rewrite.pairs import add_pairs, paragraph_pairs
from private_repo import current_format_repo

LONG = "아주 긴 문단 " * 6


def _records(text: str) -> dict[str, dict]:
    return {"s1": {"source": ["원문", "짧은 원문"], "paragraphs": [text, "짧다"]}}


def test_pairs_need_two_different_long_versions_of_one_paragraph(tmp_path):
    pairs = paragraph_pairs(
        _records(LONG + "가"), _records(LONG + "나"), ("method-one", "method-two")
    )
    (pair,) = pairs  # the short paragraph is out
    assert pair["id"].startswith("s1-p1-") and "method-" not in pair["id"]
    assert paragraph_pairs(_records(LONG), _records(LONG), ("method-one", "method-two")) == []
    path = tmp_path / "pairs.jsonl"
    assert add_pairs(path, [(pairs, 5)], seed=1) == 1
    assert add_pairs(path, [(pairs, 5)], seed=1) == 0  # already there


def test_page_hides_labels_and_logs_what_was_chosen(tmp_path, lexicon_path):
    private = current_format_repo(tmp_path / "external")
    pairs = paragraph_pairs(
        _records(LONG + "가"), _records(LONG + "나"), ("method-one", "method-two")
    )
    add_pairs(private / "reader" / "comparisons" / "pairs.jsonl", [(pairs, 5)], seed=1)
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
    page = client.get("/compare").text
    assert client.get("/compare").text == page  # reloading does not swap the sides
    assert LONG + "가" in page and LONG + "나" in page
    assert "method-" not in page and "1 / 1" in page

    answer = {
        "id": "c1",
        "pair": pairs[0]["id"],
        "shown_first": 1,  # the second version, "method-two", was on the first side
        "choice": "first",
        "response_ms": 900,
        "comment": " 더 자연스러움 ",
        "time": "2026-12-13T12:00:00Z",
    }
    assert client.post("/compare", json=answer).json() == {"saved": True}
    client.post("/compare", json=answer)  # a retry is logged once
    assert client.post("/compare", json={**answer, "pair": "none"}).status_code == 404
    log = private / "reader" / "comparison_answers.jsonl"
    (record,) = [json.loads(line) for line in log.read_text().splitlines()]
    assert (record["shown_first"], record["chosen"], record["comment"]) == (
        "method-two",
        "method-two",
        "더 자연스러움",
    )
    assert "모두 끝났습니다" in client.get("/compare").text
    # another judge starts from the first pair
    assert LONG + "가" in client.get("/compare?judge=owner").text
