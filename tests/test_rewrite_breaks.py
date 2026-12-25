"""Rating a chapter's paragraph breaks with a scripted fake model, and storing the ratings."""

import json

import pytest

from leveler.books.glossary.calls import Budget as SpendCeiling
from leveler.errors import Refusal
from leveler.rewrite.breaks import (
    DEFAULT_SEGMENTER,
    SEGMENTER,
    break_strengths,
    has_ratings,
    rate_breaks,
    save_ratings,
)
from leveler.rewrite.providers import FakeProvider
from leveler.rewrite.roles import Calls

PARAGRAPHS = ["첫 문단", "둘째 문단", "셋째 문단", "넷째 문단"]


def _calls(tmp_path, replies: list[dict]) -> Calls:
    script = [json.dumps(reply) for reply in replies]
    return Calls(
        {SEGMENTER: DEFAULT_SEGMENTER},
        tmp_path,
        SpendCeiling(None),
        provider_factory=lambda settings: FakeProvider(settings.model, script=script),
    )


def _break(after: int, strength: int) -> dict:
    return {"after": after, "strength": strength, "reason": "scene" if strength >= 2 else ""}


def test_skipped_breaks_are_asked_for_again_and_extra_ones_ignored(tmp_path):
    first = {"breaks": [_break(1, 0), _break(3, 3), _break(9, 2)]}
    second = {"breaks": [_break(2, 1)]}
    calls = _calls(tmp_path, [first, second])
    ratings = rate_breaks(calls, PARAGRAPHS, "book/0/breaks")
    assert {after: r["strength"] for after, r in ratings.items()} == {1: 0, 2: 1, 3: 3}
    asks = [
        json.loads(line)["messages"][0]["content"][1]["text"]
        for line in (tmp_path / "calls.jsonl").read_text().splitlines()
    ]
    assert asks == [
        "Rate the breaks after paragraphs 1 to 3.",
        "Rate only the breaks after these paragraphs: [2].",
    ]


def test_stored_ratings_give_strengths_for_the_same_text_only(tmp_path):
    book = tmp_path / "book"
    with pytest.raises(Refusal, match="leveler rewrite breaks"):
        break_strengths(book, 2, PARAGRAPHS)
    save_ratings(book, 2, PARAGRAPHS, "model", {1: _break(1, 0), 3: _break(3, 3)})
    # strengths[i] is the break before paragraph i (0-based); unrated breaks count 0
    assert break_strengths(book, 2, PARAGRAPHS) == [0, 0, 0, 3, 0]
    changed = [*PARAGRAPHS[:3], "고친 문단"]
    assert has_ratings(book, 2, PARAGRAPHS) and not has_ratings(book, 2, changed)
    with pytest.raises(Refusal):
        break_strengths(book, 2, changed)
