"""Observation log and dictionary features, on synthetic data only."""

import json

import numpy as np
import pytest

from leveler.learner.features import (
    DERIVED_FROM_NOUN,
    NO_ENTRY,
    FeatureEncoder,
    word_features,
)
from leveler.learner.observations import (
    FollowUp,
    MultipleChoice,
    Observation,
    append_records,
    read_observations,
)


def make_observation(identifier="a-1", **changes) -> Observation:
    fields = {
        "id": identifier,
        "time": "2026-01-02T03:04:05.000+00:00",
        "source": "test/session",
        "kind": "vocabulary_answer",
        "word": "단어",
        "part_of_speech": "NOUN",
        "is_real_word": True,
        "answer_scale": "know_familiar_new",
        "answer": "know",
        "response_ms": 1200,
        "purpose": "general",
        "selection": None,
        "follow_up": FollowUp.none(),
        "screen_times": None,
    }
    return Observation(**{**fields, **changes})


# An old multiple-choice record (early logs; nothing asks one any more) to test log parsing.
CHECK = MultipleChoice(
    version=3, options=("x", "y", "z"), correct_option="y", chosen="y", correct=True
)


def test_round_trip(tmp_path):
    path = tmp_path / "learner" / "observations.jsonl"
    first = make_observation(
        follow_up=FollowUp("multiple_choice", 0.25, True, CHECK, "miss", "recoded")
    )
    second = make_observation(
        "a-2",
        answer="new",
        context={"phrase": "p", "span": [0, 1]},
    )
    assert append_records(path, [first, second]) == 2
    assert read_observations(path) == [first, second]


def four_button(identifier="b-1", answer="guess", **changes) -> Observation:
    scale = "unknown_familiar_guess_known"
    return make_observation(identifier, answer_scale=scale, answer=answer, **changes)


def test_four_button_answers_round_trip_with_and_without_a_second_tap(tmp_path):
    path = tmp_path / "observations.jsonl"
    first_tap_only = four_button(follow_up=FollowUp.none(0.6))
    both_taps = four_button("b-2", follow_up=FollowUp("self_test", 0.4, True, None, "unknown"))
    made_up = four_button("b-3", answer="unknown", is_real_word=False)
    old = make_observation()
    append_records(path, [first_tap_only, both_taps, made_up, old])
    assert read_observations(path) == [first_tap_only, both_taps, made_up, old]
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [line["answer_scale"] for line in lines] == [
        "unknown_familiar_guess_known",
        "unknown_familiar_guess_known",
        "unknown_familiar_guess_known",
        "know_familiar_new",
    ]
    # both taps are stored as pressed: the second tap never replaces the first
    assert (lines[1]["answer"], lines[1]["follow_up"]["self_grade"]) == ("guess", "unknown")


@pytest.mark.parametrize(
    "key", ["answer_scale", "purpose", "selection", "follow_up", "screen_times", "distinct_word"]
)
def test_old_line_without_a_required_key_is_refused(tmp_path, key):
    data = make_observation().to_dict()
    del data[key]
    log = tmp_path / "log.jsonl"
    log.write_text(json.dumps(data) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=f"missing required key '{key}'"):
        read_observations(log)


def test_a_line_names_its_distinct_word_or_null_and_a_line_without_the_key_is_refused():
    data = make_observation().to_dict()
    assert data["distinct_word"] is None  # a spelling asked alone: no distinct word is named
    assert Observation.from_dict(data).distinct_word is None
    of_a_card = make_observation(distinct_word="krdict:102")
    assert Observation.from_dict(json.loads(json.dumps(of_a_card.to_dict()))) == of_a_card
    del data["distinct_word"]
    with pytest.raises(ValueError, match="missing required key 'distinct_word'"):
        Observation.from_dict(data)


def test_duplicate_id_refused(tmp_path):
    path = tmp_path / "log.jsonl"
    append_records(path, [make_observation()])
    with pytest.raises(ValueError, match="already"):
        append_records(path, [make_observation()])


@pytest.mark.parametrize(
    "changes",
    [
        {"answer": "maybe"},
        {"answer": "guess"},  # a four-button answer on the three-button scale
        {"answer_scale": "unknown_familiar_guess_known"},  # "know" is not one of four buttons
        {"answer_scale": "known_unknown"},
        {"follow_up": FollowUp("self_test", 0.5, True, None, "known")},  # a second tap
        {"kind": "tap"},
        {"time": "2026-01-02T03:04:05"},
    ],
)
def test_invalid_observation(changes):
    with pytest.raises(ValueError):
        make_observation(**changes)


@pytest.mark.parametrize(
    "follow_up",
    [
        FollowUp("self_test", 0.5, True, None, "match"),  # a three-button reveal answer
        FollowUp("self_test", 0.5, True, None, "known", "conditioned"),
        FollowUp("multiple_choice", 0.5, True, CHECK, None),
    ],
)
def test_a_four_button_answer_takes_only_its_own_second_tap(follow_up):
    with pytest.raises(ValueError):
        four_button(follow_up=follow_up)


@pytest.mark.parametrize(
    ("path", "probability", "choice", "grade"),
    [
        ("multiple_choice", 1.5, None, None),
        ("multiple_choice", 0.0, CHECK, None),  # a path taken had a chance
        ("self_test", 0.5, CHECK, None),  # a multiple choice only on its own path
        ("none", 1.0, None, "match"),  # nothing to grade
        ("self_test", 0.5, None, "sure"),
        ("elsewhere", 0.5, None, None),
    ],
)
def test_invalid_follow_up(path, probability, choice, grade):
    with pytest.raises(ValueError):
        FollowUp(path, probability, True, choice, grade)


def test_multiple_choice_must_be_consistent():
    with pytest.raises(ValueError):
        MultipleChoice(1, ("a", "b"), "a", "b", True)
    with pytest.raises(ValueError):
        MultipleChoice(1, ("a", "b"), "c", None, False)


def test_features_one_hot_from_training_rows_only():
    facts = {
        "w1": {"origin_kind": "native", "pos": "N", "level": "L1", "sem": "A > b"},
        "w2": {"origin_kind": "loanword", "pos": "N", "level": "", "sem": ""},
        "w4": {"origin_kind": "mixed", "pos": "N", "level": "L1", "sem": "A"},
    }
    train = [word_features(10, "w1", facts), word_features(100, "w2", facts)]
    train.append(word_features(1000, "w3", facts))
    encoder = FeatureEncoder(with_facts=True).fit(train)
    assert "origin=loanword" in encoder.names
    assert "topic=A" in encoder.names
    assert "level=unknown" in encoder.names  # entry present, fact missing
    assert f"origin={NO_ENTRY}" in encoder.names  # no entry at all: its own category
    unseen = word_features(5, "w4", facts)
    row = encoder.transform([unseen])[0]
    assert row[0] == pytest.approx(np.log(5))
    assert row[encoder.names.index("level=L1")] == 1
    assert row[encoder.names.index("origin=loanword")] == 0  # unseen origin: all zeros
    assert row[1:].sum() == 3  # level, POS and topic only


def test_frequency_only_encoder_has_one_column():
    encoder = FeatureEncoder(with_facts=False).fit([word_features(3, "w", {})])
    assert encoder.transform([word_features(3, "w", {})]).shape == (1, 1)


def test_base_noun_fallback():
    facts = {
        "공부": {"origin_kind": "sino-korean", "pos": "명사", "level": "초급", "sem": "교육 > x"}
    }
    derived = word_features(50, "공부하다", facts)
    assert derived.facts == ("sino-korean", DERIVED_FROM_NOUN, "초급", "교육")
    assert word_features(50, "공부되다", facts).facts == derived.facts
    assert word_features(50, "하다", facts).facts == (NO_ENTRY,) * 4  # no stem
    own = {
        **facts,
        "공부하다": {"origin_kind": "mixed", "pos": "동사", "level": "중급", "sem": "z"},
    }
    assert word_features(50, "공부하다", own).facts[1] == "동사"  # an entry of its own wins
    verb_stem = {"가": {"origin_kind": "native/none", "pos": "동사", "level": "초급", "sem": "z"}}
    assert word_features(50, "가하다", verb_stem).facts == (NO_ENTRY,) * 4  # stem not a noun


def test_old_multiple_choice_corrections_still_apply_to_old_records(tmp_path):
    from leveler.learner.log_annotations import CorrectionRecord
    from leveler.learner.observations import read_log

    path = tmp_path / "log.jsonl"
    old = make_observation(follow_up=FollowUp("multiple_choice", 0.25, True, CHECK, None))
    correction = CorrectionRecord(
        "a-1-correction-1", "2026-01-02T03:05:00+09:00", "test", "a-1", "multiple_choice", "y", "x"
    )
    append_records(path, [old, correction])
    assert read_log(path, apply_corrections=False).observations[0].follow_up.multiple_choice.correct
    effective = read_observations(path)[0].follow_up.multiple_choice
    assert effective.chosen == "x" and not effective.correct
