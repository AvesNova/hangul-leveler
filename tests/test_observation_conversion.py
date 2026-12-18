import json

import pytest

from leveler.learner.observation_conversion import ConversionError, convert_observations
from leveler.learner.observations import FollowUp, Observation, read_log

ANSWER_LINE = {
    "id": "a-1", "time": "2026-01-01T00:00:00+00:00", "source": "test",
    "kind": "vocabulary_answer", "word": "단어", "answer": "unsure", "is_real_word": True,
    "follow_up": {"self_grade": "unrecognized"},
    "screen_times": {"screens": [{"screen": "answer", "choice": "unsure"},
                                 {"screen": "multiple_choice", "choice": "know"}]},
    "selection": {"parameters": {"last_answer": "dont_know", "previous_answer": "know",
                                 "answer_weights": {"unsure": 4.0, "know": 1.0,
                                                    "dont_know": 1.0, "looks_made_up": 1.0}}},
}  # fmt: skip
CORRECTION_LINE = {
    "id": "c-1", "time": "2026-01-01T00:00:00+00:00", "source": "test", "kind": "correction",
    "target": "a-1", "field": "answer", "old": "looks_made_up", "new": "unsure",
}  # fmt: skip
UNRELATED_LINE = '{"id":"f-1",  "kind": "flag", "target": "a-1"}\n'


def write(path, *lines):
    path.write_text(
        "".join(line if isinstance(line, str) else json.dumps(line) + "\n" for line in lines)
    )


def test_old_answer_codes_are_renamed_wherever_stored_and_other_lines_are_kept(tmp_path):
    source, destination = tmp_path / "old.jsonl", tmp_path / "new.jsonl"
    write(source, ANSWER_LINE, UNRELATED_LINE, CORRECTION_LINE)
    report = convert_observations(source, destination)
    converted = [json.loads(line) for line in destination.read_text().splitlines()]
    assert (report.lines, report.changed_lines) == (3, 2)
    assert converted[0]["answer"] == "familiar"
    assert [s["choice"] for s in converted[0]["screen_times"]["screens"]] == ["familiar", "know"]
    parameters = converted[0]["selection"]["parameters"]
    assert parameters["last_answer"] == "new" and parameters["previous_answer"] == "know"
    assert parameters["answer_weights"] == {"familiar": 4.0, "know": 1.0, "new": 1.0}
    assert destination.read_text().splitlines()[1] == UNRELATED_LINE.strip()
    assert (converted[2]["old"], converted[2]["new"]) == ("new", "familiar")


def test_conversion_refuses_to_overwrite_its_source_and_unknown_answers(tmp_path):
    source = tmp_path / "old.jsonl"
    write(source, ANSWER_LINE)
    with pytest.raises(ConversionError):
        convert_observations(source, source)
    uneven = {"selection": {"parameters": {"answer_weights": {"dont_know": 1, "looks_made_up": 2}}}}
    write(source, {**ANSWER_LINE, **uneven})
    with pytest.raises(ConversionError):
        convert_observations(source, tmp_path / "new.jsonl")
    write(source, {**ANSWER_LINE, "answer": "maybe"})
    with pytest.raises(ConversionError):
        convert_observations(source, tmp_path / "new.jsonl")
    assert not (tmp_path / "new.jsonl").exists()


def test_a_converted_log_is_read_and_an_old_one_is_not(tmp_path):
    answer = Observation(
        "a-1", "2026-01-01T00:00:00+00:00", "test", "vocabulary_answer", "단어", None, True,
        "know_familiar_new", "familiar", 1000, "general", None, FollowUp.none(), None,
    )  # fmt: skip
    old_line = {**answer.to_dict(), "answer": "unsure"}
    old, converted = tmp_path / "old.jsonl", tmp_path / "new.jsonl"
    write(old, old_line)
    convert_observations(old, converted)
    assert read_log(converted).observations == [answer]
    with pytest.raises(ValueError, match="unknown answer"):
        read_log(old)
