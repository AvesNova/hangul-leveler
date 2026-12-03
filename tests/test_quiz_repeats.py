"""The general quiz's repeat batch: pool eligibility, weights, exact recorded probabilities and the
fallback when the pool is empty (synthetic data)."""

from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from leveler.learner.observations import FollowUp, Observation, Selection
from leveler.learner.quiz_repeats import (
    REPEAT_DESIGN,
    RepeatSetting,
    repeat_candidates,
    repeat_probabilities,
)
from leveler.learner.quiz_session import build_session
from leveler.learner.quiz_types import QUIZ_TYPES
from test_quiz_session import NOW, make_bank, make_model

SETTING = RepeatSetting()
MADE_UP_SHARE = QUIZ_TYPES["general"].made_up_share


def answered(word, answer="know", hours_ago=48, path="none", number=[0], **changes):  # noqa: B006
    number[0] += 1
    follow_up = FollowUp.none() if path == "none" else FollowUp(path, 0.5, True, None, None)
    fields = {
        "id": f"o-{number[0]}",
        "time": (NOW - timedelta(hours=hours_ago)).isoformat(),
        "source": "test",
        "kind": "vocabulary_answer",
        "word": word,
        "part_of_speech": "NOUN",
        "is_real_word": True,
        "answer": answer,
        "response_ms": 900,
        "purpose": "general",
        "selection": None,
        "follow_up": follow_up,
        "screen_times": None,
    }
    return Observation(**{**fields, **changes})


def candidate_words(history, now=NOW):
    return {c.word for c in repeat_candidates(history, SETTING, now)}


def test_pool_holds_only_unrevealed_real_words_whose_last_answer_is_old_enough():
    history = [
        answered("old_know"),
        answered("revealed", path="self_test"),
        answered("checked", path="multiple_choice"),
        answered("recent", hours_ago=11.9),
        answered("exactly_gap", hours_ago=12),
        answered("made_up", is_real_word=False),
        answered("once_revealed", hours_ago=100, path="self_test"),
        answered("once_revealed", hours_ago=30),  # a later unrevealed answer does not undo it
        answered("again", hours_ago=100),
        answered("again", hours_ago=5),  # the last answer is what counts for the gap
        answered("already_repeated", selection=Selection(REPEAT_DESIGN, {}, 0.1)),
    ]
    assert candidate_words(history) == {"old_know", "exactly_gap"}
    assert candidate_words(history, NOW + timedelta(hours=8)) == {
        "old_know",
        "exactly_gap",
        "recent",
        "again",
    }


def test_the_last_answer_is_the_effective_one_and_sets_the_weight():
    history = [answered("w", "know", hours_ago=90), answered("w", "unsure", hours_ago=60)]
    (candidate,) = repeat_candidates(history, SETTING, NOW)
    assert candidate.previous_answer == "unsure"
    assert candidate.previous_observation_id == history[1].id
    history = [answered(w, a) for w, a in [("a", "unsure"), ("b", "know"), ("c", "dont_know")]]
    probabilities = repeat_probabilities(repeat_candidates(history, SETTING, NOW), SETTING)
    assert probabilities == pytest.approx([4 / 6, 1 / 6, 1 / 6])


def pooled_bank(pool_answers):
    """A bank whose first words were answered (unrevealed, 2 days ago) with the given answers."""
    bank = make_bank()
    history = [answered(bank.items[i].word, a) for i, a in enumerate(pool_answers)]
    return bank, history, repeat_candidates(history, SETTING, NOW)


def session(bank, history, candidates, seed, length):
    return build_session(
        QUIZ_TYPES["general"],
        bank,
        [o.word for o in history],
        make_model(bank.items),
        np.random.default_rng(seed),
        length,
        NOW,
        candidates,
    )


def test_recorded_probabilities_are_exact_and_empirical_frequencies_agree():
    bank, history, candidates = pooled_bank(["unsure", "know", "dont_know", "unsure"])
    generator = np.random.default_rng(1)
    trials = 12_000
    first = [
        build_session(
            QUIZ_TYPES["general"],
            bank,
            [o.word for o in history],
            make_model(bank.items),
            generator,
            1,
            NOW,
            candidates,
        ).items[0]
        for _ in range(trials)
    ]
    chance = {}
    for item in first:
        chance.setdefault(item.word, item.selection.probability)
        assert chance[item.word] == pytest.approx(item.selection.probability)
    weights = dict(zip([c.word for c in candidates], [4, 1, 1, 4], strict=True))
    for word, weight in weights.items():  # (1 - made-up share) * repeat share * weight / total
        assert chance[word] == pytest.approx((1 - MADE_UP_SHARE) * 0.5 * weight / 10)
    repeats = [i for i in first if i.selection.design == REPEAT_DESIGN]
    assert len(repeats) / trials == pytest.approx((1 - MADE_UP_SHARE) * 0.5, abs=0.02)
    # all probabilities over the whole slot (normal words, repeats, made-up words) sum to 1
    normal = [w for w in chance if w not in weights and not w.startswith("m")]
    made_up = [w for w in chance if w.startswith("m")]
    total = sum(chance[w] for w in [*weights, *normal, *made_up])
    assert sum(chance[w] for w in weights) == pytest.approx((1 - MADE_UP_SHARE) * 0.5)
    assert sum(chance[w] for w in made_up) == pytest.approx(MADE_UP_SHARE)
    assert total == pytest.approx(1.0, abs=0.01)  # all normal words were seen in 12,000 draws
    counts = Counter(i.word for i in first)
    for word in weights:
        spread = (chance[word] * (1 - chance[word]) / trials) ** 0.5
        assert counts[word] / trials == pytest.approx(chance[word], abs=5 * spread)


def test_repeats_are_drawn_without_replacement_with_renormalised_probabilities():
    bank, history, candidates = pooled_bank(["unsure", "know", "dont_know", "unsure", "know"])
    weight = {c.word: SETTING.weight_of(c.previous_answer) for c in candidates}
    plan = session(bank, history, candidates, seed=2, length=40)
    repeats = [i for i in plan.items if i.selection.design == REPEAT_DESIGN]
    assert len(repeats) == 5  # 40 slots at 47% each: the five-word pool is used up
    assert len({i.word for i in repeats}) == 5
    remaining = dict(weight)
    for item in repeats:
        parameters = item.selection.parameters
        assert parameters["remaining_repeat_pool"] == len(remaining)
        expected = (1 - MADE_UP_SHARE) * 0.5 * remaining[item.word] / sum(remaining.values())
        assert item.selection.probability == pytest.approx(expected)
        del remaining[item.word]
    assert not set(weight) & {i.word for i in plan.items if i.selection.design != REPEAT_DESIGN}


def test_a_repeat_records_its_previous_answer_and_gap_and_gets_the_normal_follow_up_mix():
    bank = make_bank()
    history = [answered(bank.items[0].word, "unsure", hours_ago=30, id="the-previous")]
    candidates = repeat_candidates(history, SETTING, NOW)
    paths = Counter()
    for seed in range(60):
        plan = session(bank, history, candidates, seed, 1)
        item = plan.items[0]
        if item.selection.design != REPEAT_DESIGN:
            continue
        parameters = item.selection.parameters
        assert parameters["previous_observation_id"] == "the-previous"
        assert parameters["previous_answer"] == "unsure"
        assert parameters["gap_hours"] == pytest.approx(30.0)
        assert parameters["minimum_gap_hours"] == 12.0 and parameters["repeat_share"] == 0.5
        assert parameters["answer_weights"]["unsure"] == 4.0
        assert parameters["remaining_repeat_pool"] == 1
        assert item.is_real_word and item.part_of_speech == "NOUN"
        mix = {"none": 0.40, "self_test": 0.50, "multiple_choice": 0.10}
        assert item.follow_up.path_probability == pytest.approx(mix[item.follow_up.path])
        paths[item.follow_up.path] += 1
    assert sum(paths.values()) > 10 and len(paths) >= 2


def test_with_an_empty_pool_every_slot_is_a_normal_draw_with_the_repeat_chance_zero():
    bank = make_bank()
    plan = session(bank, [], [], seed=3, length=30)
    for item in plan.items:
        assert item.selection.design != REPEAT_DESIGN
        if item.is_real_word:
            parameters = item.selection.parameters
            assert parameters["repeat_share"] == 0.0
            weight = item.selection.probability / (1 - MADE_UP_SHARE)
            assert 0 < weight < 1  # no repeat factor folded in: as before the repeat batch


def test_the_pool_running_empty_mid_session_zeroes_the_repeat_chance_for_the_rest():
    bank, history, candidates = pooled_bank(["unsure"])
    plan = session(bank, history, candidates, seed=4, length=40)
    real = [i for i in plan.items if i.is_real_word]
    repeat_position = next(n for n, i in enumerate(real) if i.selection.design == REPEAT_DESIGN)
    before, after = real[:repeat_position], real[repeat_position + 1 :]
    assert all(i.selection.parameters["repeat_share"] == 0.5 for i in before)
    assert after and all(i.selection.parameters["repeat_share"] == 0.0 for i in after)


def test_normal_draw_probability_includes_the_chance_of_not_being_a_repeat():
    bank, history, candidates = pooled_bank(["know", "know"])
    plan = session(bank, history, candidates, seed=5, length=1)
    item = plan.items[0]
    if item.selection.design != REPEAT_DESIGN and item.is_real_word:
        parameters = item.selection.parameters
        assert parameters["repeat_share"] == 0.5
        mixture_weight = item.selection.probability / ((1 - MADE_UP_SHARE) * 0.5)
        assert 0 < mixture_weight < 1
    plan = session(bank, history, [], seed=5, length=1)  # without the repeat pool: no 0.5 factor
    assert plan.items[0].selection.parameters.get("repeat_share", 0.0) == 0.0


def test_the_validation_quiz_never_repeats():
    bank, history, candidates = pooled_bank(["unsure", "know"])
    plan = build_session(
        QUIZ_TYPES["validation"],
        bank,
        [o.word for o in history],
        None,
        np.random.default_rng(0),
        20,
        NOW,
        candidates,
    )
    assert all(i.selection.design != REPEAT_DESIGN for i in plan.items)
    assert all("repeat_share" not in i.selection.parameters for i in plan.items)


def test_repeat_setting_is_a_quiz_type_setting():
    general = QUIZ_TYPES["general"]
    assert general.repeats == RepeatSetting(0.5, 12.0, SETTING.answer_weights)
    assert QUIZ_TYPES["validation"].repeats is None
    never = replace(general, repeats=None)
    plan = build_session(
        never, make_bank(), [], make_model(make_bank().items), np.random.default_rng(1), 10, NOW,
        [],
    )  # fmt: skip
    assert all("repeat_share" not in i.selection.parameters for i in plan.items)


def test_gaps_are_absolute_whatever_offset_the_times_carry():
    history = [answered("w", time="2026-12-03T12:00:00+09:00")]  # 03:00 UTC
    assert candidate_words(history, datetime(2026, 12, 3, 16, 0, tzinfo=UTC)) == {"w"}
    assert candidate_words(history, datetime(2026, 12, 3, 14, 0, tzinfo=UTC)) == set()
