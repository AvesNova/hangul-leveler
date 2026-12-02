"""Observation log, dictionary features and cross-validation, on synthetic data only."""

import numpy as np
import pytest

from leveler.learner.crossval import cross_validate, logistic_model
from leveler.learner.dictionary_model import known_label
from leveler.learner.features import (
    DERIVED_FROM_NOUN,
    NO_ENTRY,
    FeatureEncoder,
    word_features,
)
from leveler.learner.observations import (
    Correction,
    MeaningCheck,
    Observation,
    append_observations,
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
        "answer": "know",
        "response_ms": 1200,
    }
    return Observation(**{**fields, **changes})


CHECK = MeaningCheck(
    version=3, options=("x", "y", "z"), correct_option="y", chosen="y", correct=True
)


def test_round_trip(tmp_path):
    path = tmp_path / "learner" / "observations.jsonl"
    first = make_observation(
        meaning_check=CHECK, check_probability=0.25, check_decided_before_answer=True
    )
    second = make_observation(
        "a-2",
        answer="dont_know",
        correction=Correction("know", "mis-tap"),
        context={"phrase": "p", "span": [0, 1]},
    )
    assert append_observations(path, [first, second]) == 2
    assert read_observations(path) == [first, second]


def test_duplicate_id_refused(tmp_path):
    path = tmp_path / "log.jsonl"
    append_observations(path, [make_observation()])
    with pytest.raises(ValueError, match="already"):
        append_observations(path, [make_observation()])


@pytest.mark.parametrize(
    "changes",
    [
        {"answer": "maybe"},
        {"kind": "tap"},
        {"time": "2026-01-02T03:04:05"},
        {"check_probability": 1.5},
        {"meaning_check": CHECK, "check_probability": 0.0},
    ],
)
def test_invalid_observation(changes):
    with pytest.raises(ValueError):
        make_observation(**changes)


def test_meaning_check_must_be_consistent():
    with pytest.raises(ValueError):
        MeaningCheck(1, ("a", "b"), "a", "b", True)
    with pytest.raises(ValueError):
        MeaningCheck(1, ("a", "b"), "c", None, False)


def test_known_label():
    wrong = MeaningCheck(1, ("a", "b"), "a", None, False)
    assert known_label(make_observation(), None) == 1
    assert known_label(make_observation(meaning_check=wrong), None) == 0
    assert known_label(make_observation(answer="unsure"), None) is None
    assert known_label(make_observation(answer="unsure"), True) == 1
    assert known_label(make_observation(answer="looks_made_up"), None) == 0
    corrected = make_observation(answer="looks_made_up", correction=Correction("know", "mis-tap"))
    assert known_label(corrected, None) == 1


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


def synthetic_problem(extra_matters: bool, size=400, seed=0):
    generator = np.random.default_rng(seed)
    log_rank = generator.uniform(2, 10, size)
    extra = generator.integers(0, 2, size).astype(float)
    logit = -1.5 * (log_rank - 6) + (3.0 * (extra - 0.5) if extra_matters else 0.0)
    labels = (generator.random(size) < 1 / (1 + np.exp(-logit))).astype(int)
    return labels, log_rank, extra


def compare(extra_matters: bool):
    labels, log_rank, extra = synthetic_problem(extra_matters)
    models = {
        "plain": logistic_model(labels, lambda a, b: (log_rank[a, None], log_rank[b, None])),
        "richer": logistic_model(
            labels,
            lambda a, b: (
                np.column_stack([log_rank[a], extra[a]]),
                np.column_stack([log_rank[b], extra[b]]),
            ),
        ),
    }
    return cross_validate(labels, models, repetitions=3).compare("plain", "richer")


def test_richer_model_wins_when_extra_feature_matters():
    comparison = compare(extra_matters=True)
    assert comparison.mean_difference < -0.05
    assert comparison.share_of_folds_second_better > 0.9


def test_richer_model_does_not_win_when_extra_feature_is_noise():
    comparison = compare(extra_matters=False)
    assert abs(comparison.mean_difference) < 0.02
    assert comparison.share_of_folds_second_better < 0.9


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
