"""Lost quotation marks put back into a finished section (rewrite/mend.py), with a fake model."""

import json

import pytest

from leveler.books.glossary.calls import Budget
from leveler.rewrite.mend import (
    MEND_SYSTEM,
    apply_reply,
    lost_quotes,
    mend_quotes,
    mended_record,
    reply_problem,
)
from leveler.rewrite.providers import Completion, FakeProvider
from leveler.rewrite.roles import DEFAULT_ROLES, Calls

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


def _mend(tmp_path, replies: list, source: list[str], paragraphs: list[str], max_cost=None):
    """The record of a finished section after `mend_quotes` with a model that gives `replies` in
    order, and the model's provider."""
    script = [
        reply
        if isinstance(reply, Completion)
        else Completion(json.dumps({"paragraphs": reply}), "m", "end_turn", {"cost_usd": 0.1})
        for reply in replies
    ]
    provider = FakeProvider(script=script)
    calls = Calls(DEFAULT_ROLES, tmp_path, Budget(max_cost), lambda settings: provider)
    record = mend_quotes(calls, _record(0, source, paragraphs), lambda message: None)
    return record, provider


def test_a_lost_mark_is_put_back_by_one_call(tmp_path):
    record, provider = _mend(
        tmp_path, [[_entry(2, SPOKEN_MENDED)]], [PLAIN, SPOKEN_SOURCE], [PLAIN, SPOKEN_LOST]
    )
    assert record["paragraphs"] == [PLAIN, SPOKEN_MENDED] and len(record["mended"]) == 1
    assert lost_quotes(record) is None
    ((system, messages),) = provider.calls
    assert system == MEND_SYSTEM and '<paragraph number="2">' in messages[0]["content"]
    assert '<paragraph number="1">' not in messages[0]["content"]


@pytest.mark.parametrize(
    "unusable",
    [
        [_entry(1, SPOKEN_MENDED.replace("친구", "동무"))],  # changes a word: rejected whole
        [_entry(1, SPOKEN_LOST)],  # changes nothing
        Completion('{"paragraphs": [', "m", "end_turn", {}),
        Completion('{"paragraphs": [', "m", "max_tokens", {}),
    ],
)
def test_an_unusable_reply_is_asked_again_once(tmp_path, unusable):
    good = [_entry(1, SPOKEN_MENDED)]
    record, provider = _mend(tmp_path, [unusable, good], [SPOKEN_SOURCE], [SPOKEN_LOST])
    assert record["paragraphs"] == [SPOKEN_MENDED] and len(provider.calls) == 2
    record, provider = _mend(tmp_path, [unusable], [SPOKEN_SOURCE], [SPOKEN_LOST])
    assert record["paragraphs"] == [SPOKEN_LOST] and len(provider.calls) == 2
    assert "paragraphs [1] lack quotation marks" in lost_quotes(record)


def test_a_ceiling_reached_leaves_the_section_as_it_is(tmp_path):
    unchanged = [_entry(1, SPOKEN_LOST)]
    record, provider = _mend(tmp_path, [unchanged], [SPOKEN_SOURCE], [SPOKEN_LOST], max_cost=0.15)
    assert record["paragraphs"] == [SPOKEN_LOST] and len(provider.calls) == 1


def test_nothing_is_asked_when_no_mark_is_lost_or_the_paragraphs_cannot_be_compared(tmp_path):
    record, provider = _mend(tmp_path, [], [SPOKEN_SOURCE], [SPOKEN_MENDED])
    assert provider.calls == [] and "mended" not in record and lost_quotes(record) is None
    record, provider = _mend(tmp_path, [], [SPOKEN_SOURCE], [SPOKEN_LOST, PLAIN])
    assert provider.calls == [] and "cannot be compared" in lost_quotes(record)
