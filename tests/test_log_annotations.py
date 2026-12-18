"""Flag and correction lines in the observation log: written, read back, applied, kept out of fits.
Synthetic data and temporary files only."""

import json
from dataclasses import replace

import pytest

from leveler.learner.current import cache_key
from leveler.learner.log_annotations import CorrectionRecord, FlagRecord, LearnLaterRecord
from leveler.learner.observations import (
    FollowUp,
    Observation,
    append_records,
    read_log,
    read_observations,
)

TIME = "2026-01-02T03:04:05.000+00:00"


def make_observation(identifier="a-1", **changes) -> Observation:
    fields = {
        "id": identifier,
        "time": TIME,
        "source": "test",
        "kind": "vocabulary_answer",
        "word": "w" + identifier,
        "part_of_speech": None,
        "is_real_word": True,
        "answer_scale": "know_familiar_new",
        "answer": "new",
        "response_ms": 1000,
        "purpose": "general",
        "selection": None,
        "follow_up": FollowUp("self_test", 0.5, True, None, "unrecognized"),
        "screen_times": None,
    }
    return Observation(**{**fields, **changes})


def correction(identifier, target, field, old, new) -> CorrectionRecord:
    return CorrectionRecord(identifier, TIME, "test", target, field, old, new)


def flag(identifier, target, flagged=True, note=None) -> FlagRecord:
    return FlagRecord(identifier, TIME, "test", target, "w", "reveal", flagged, note)


def star(identifier, target, wanted=True) -> LearnLaterRecord:
    return LearnLaterRecord(identifier, TIME, "test", target, "w", wanted)


@pytest.fixture
def log(tmp_path):
    path = tmp_path / "observations.jsonl"
    append_records(path, [make_observation("a-1"), make_observation("a-2")])
    return path


def test_flag_and_correction_lines_round_trip(log):
    records = [
        correction("c-1", "a-1", "answer", "new", "know"),
        flag("f-1", "a-2", note="looks like a loanword"),
    ]
    assert append_records(log, records) == 2
    read = read_log(log)
    assert read.corrections == [records[0]] and read.flags == [records[1]]
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert [line["kind"] for line in lines] == ["vocabulary_answer"] * 2 + ["correction", "flag"]
    assert lines[2].keys() == {"id", "time", "source", "kind", "target", "field", "old", "new"}
    assert lines[3]["note"] == "looks like a loanword" and lines[3]["screen"] == "reveal"


def test_learn_later_lines_round_trip_and_the_latest_line_decides(log):
    records = [star("l-1", "a-1"), star("l-2", "a-2"), star("l-3", "a-1", wanted=False)]
    assert append_records(log, records) == 3
    read = read_log(log)
    assert read.learn_later == records and read.flags == [] and read.corrections == []
    assert read.learn_later_ids() == {"a-2"}
    line = json.loads(log.read_text().splitlines()[2])
    assert line == {
        "id": "l-1", "time": TIME, "source": "test", "kind": "learn_later", "target": "a-1",
        "word": "w", "wanted": True,
    }  # fmt: skip


def test_corrections_change_the_effective_answer_and_self_grade(log):
    append_records(
        log,
        [
            correction("c-1", "a-1", "answer", "new", "familiar"),
            correction("c-2", "a-1", "answer", "familiar", "know"),  # the last one wins
            correction("c-3", "a-1", "self_grade", "unrecognized", "recognized"),
        ],
    )
    first, second = read_observations(log)
    assert first.answer == "know" and first.follow_up.self_grade == "recognized"
    assert second.answer == "new" and second.follow_up.self_grade == "unrecognized"
    assert "new" in log.read_text().splitlines()[0]  # the original tap is still in the file


def four_button(identifier, answer, second_tap) -> Observation:
    return make_observation(
        identifier,
        answer_scale="unknown_familiar_guess_known",
        answer=answer,
        follow_up=FollowUp("self_test", 0.5, True, None, second_tap),
    )


def test_corrections_of_a_four_button_answer_stay_on_its_own_buttons(tmp_path):
    path = tmp_path / "observations.jsonl"
    append_records(path, [four_button("b-1", "guess", "known")])
    append_records(
        path,
        [
            correction("c-1", "b-1", "answer", "guess", "familiar"),
            correction("c-2", "b-1", "self_grade", "known", "unknown"),
        ],
    )
    (effective,) = read_observations(path)
    assert (effective.answer, effective.follow_up.self_grade) == ("familiar", "unknown")
    original = read_log(path, apply_corrections=False).observations[0]
    assert (original.answer, original.follow_up.self_grade) == ("guess", "known")


@pytest.mark.parametrize(
    "bad",
    [
        correction("c-1", "b-1", "answer", "guess", "know"),  # a three-button answer
        correction("c-1", "b-1", "self_grade", "known", "miss"),  # a three-button reveal answer
        correction("c-1", "a-1", "answer", "new", "guess"),  # a four-button answer
        correction("c-1", "a-1", "self_grade", "unrecognized", "known"),  # a second tap
    ],
)
def test_a_correction_to_the_other_scale_makes_the_log_unreadable(log, bad):
    append_records(log, [four_button("b-1", "guess", "known"), bad])
    with pytest.raises(ValueError):
        read_log(log)


def test_the_fit_sees_the_corrected_answer_and_never_the_flags_or_stars(log, tmp_path, lexicon):
    facts = tmp_path / "facts.json"
    facts.write_text("{}", encoding="utf-8")
    before = cache_key(read_observations(log), facts, lexicon)
    append_records(log, [flag("f-1", "a-1"), flag("f-2", "a-2", flagged=False)])
    append_records(log, [star("l-1", "a-1")])
    flagged_only = cache_key(read_observations(log), facts, lexicon)
    assert flagged_only == before  # flags and stars do not enter the fit
    assert len(read_observations(log)) == 2
    append_records(log, [correction("c-1", "a-1", "answer", "new", "know")])
    corrected = cache_key(read_observations(log), facts, lexicon)
    assert corrected != before  # a correction does


def test_latest_flag_line_decides(log):
    append_records(log, [flag("f-1", "a-1"), flag("f-2", "a-2"), flag("f-3", "a-1", flagged=False)])
    assert read_log(log).flagged_ids() == {"a-2"}


@pytest.mark.parametrize(
    "bad",
    [
        correction("c-1", "nope", "answer", "know", "familiar"),
        correction("c-1", "a-1", "answer", "know", "maybe"),
        correction("c-1", "a-1", "self_grade", "match", "maybe"),
        flag("f-1", "nope"),
        star("l-1", "nope"),
    ],
)
def test_a_dangling_or_invalid_record_makes_the_log_unreadable(log, bad):
    append_records(log, [bad])
    with pytest.raises(ValueError):
        read_log(log)


def test_ids_are_unique_across_kinds(log):
    with pytest.raises(ValueError, match="already"):
        append_records(log, [flag("a-1", "a-2")])


def test_a_self_grade_correction_needs_a_self_grade(tmp_path):
    path = tmp_path / "log.jsonl"
    append_records(path, [make_observation(follow_up=replace(FollowUp.none()))])
    append_records(path, [correction("c-1", "a-1", "self_grade", "match", "miss")])
    with pytest.raises(ValueError, match="no self-grade"):
        read_log(path)
