"""Quiz types, selection, follow-up paths and session -> observation records (synthetic data)."""

import json
import random
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator

from leveler.learner import quiz_design as design
from leveler.learner import validation_draw
from leveler.learner.current import NoObservations, cache_key, current_model
from leveler.learner.features import NO_ENTRY, WordFeatures
from leveler.learner.item_bank import (
    CHECK_VERSION,
    Item,
    MeaningOptions,
)
from leveler.learner.observations import (
    PURPOSE_VALIDATION,
    FollowUp,
    Observation,
    read_observations,
)
from leveler.learner.quiz_answers import (
    ChoiceResponse,
    PhoneAnswer,
    observations_from_answers,
    record_answers,
)
from leveler.learner.quiz_plan import SessionPlan
from leveler.learner.quiz_session import QuizBank, build_session
from leveler.learner.quiz_types import QUIZ_TYPES, PathChance, QuizType
from leveler.learner.screen_times import ScreenTime, ScreenTimes
from occasion_simulation import parametric_model

BAND_RANKS = (500, 3000, 12000, 35000, 80000)
BAND_SIZES = (6, 8, 10, 12, 14)
FOCUS_BANDS = QUIZ_TYPES["validation"].draw.focus_bands


def in_band(band, rank) -> bool:
    return band.lowest <= rank <= band.highest


NOW = datetime(2026, 12, 3, 9, 0, tzinfo=UTC)


def _name(n: int) -> str:
    return "w" + "".join(chr(97 + int(d)) for d in str(n))


def make_items() -> list[Item]:
    """Items spread over the five bands; every fourth word has no gloss, so no check."""
    items, number = [], 0
    for band, count in enumerate(BAND_SIZES):
        for k in range(count):
            gloss = f"the {_name(number)} thing" if k % 4 != 3 else None
            items.append(
                Item(
                    _name(number),
                    "NOUN",
                    BAND_RANKS[band] + k,
                    gloss,
                    "krdict" if gloss else None,
                    (),
                    "명사" if gloss else "",
                )
            )
            number += 1
    return items


class StubSource:
    """Gives every word its frequency rank as the only feature."""

    def __init__(self, items):
        self.rank = {i.word: i.rank for i in items}

    def features(self, word):
        return WordFeatures(self.rank[word], (NO_ENTRY,) * 4)


def make_model(items):
    # theta = sigmoid(8 - ln rank): about 0.5 near rank 3000, falling with rank
    return parametric_model(StubSource(items), 8.0, -1.0)


def make_bank(made_up_count=10) -> QuizBank:
    items = make_items()
    options = MeaningOptions(items, random.Random(0))
    made_up = [
        {"word": f"m{_name(i)}", "pos": "NOUN", "base": items[i].word, "base_rank": 500}
        for i in range(made_up_count)
    ]
    return QuizBank(items, made_up, options, design.checkable_words(items, options))


def pool_probabilities(items, model):
    return model.recall(
        [i.word for i in items], [StubSource(items).features(i.word) for i in items]
    )


def test_uncertainty_floor_weights_are_the_75_25_mixture_over_the_available_words():
    items = make_items()
    uncertainty = np.linspace(0.1, 0.5, len(items))
    floor = np.linspace(2.0, 1.0, len(items))
    available = np.ones(len(items), dtype=bool)
    available[:3] = False
    weights = design.uncertainty_floor_weights(uncertainty, floor, available, 0.75)
    assert weights.sum() == pytest.approx(1.0) and (weights[:3] == 0).all()
    expected = 0.75 * uncertainty[3:] / uncertainty[3:].sum() + 0.25 * floor[3:] / floor[3:].sum()
    assert weights[3:] == pytest.approx(expected)


def test_a_word_without_uncertainty_is_drawn_only_through_the_floor():
    uncertainty = np.array([0.0, 0.2, 0.2, 0.4])
    floor = np.ones(4)
    weights = design.uncertainty_floor_weights(uncertainty, floor, np.ones(4, dtype=bool), 0.75)
    assert weights[0] == pytest.approx(0.25 / 4)
    with pytest.raises(ValueError, match="uncertainty"):
        design.uncertainty_floor_weights(np.zeros(4), floor, np.ones(4, dtype=bool), 0.75)


def synthetic_ranks() -> np.ndarray:
    """Many words at low ranks, few at high ranks (like a real frequency list), with some below
    the minimum rank."""
    generator = np.random.default_rng(3)
    return np.unique(np.exp(generator.uniform(np.log(5), np.log(100_000), 3000)).astype(int))


def test_smooth_weights_are_positive_and_flat_below_the_minimum_rank():
    ranks = synthetic_ranks()
    weights = design.smooth_rank_weights(ranks)
    assert (weights > 0).all() and np.isfinite(weights).all()
    below = ranks < design.SMOOTH_TARGET.minimum_rank
    assert below.any() and weights[below] == pytest.approx(np.full(below.sum(), weights[below][0]))


def test_smooth_weights_follow_the_target_not_the_pool_crowding():
    ranks = synthetic_ranks()
    probability = design.normalised_weights(
        design.smooth_rank_weights(ranks), np.ones(len(ranks), dtype=bool)
    )
    assert probability.sum() == pytest.approx(1.0)
    band = np.array([design.band_of(r) for r in ranks])
    share = np.array([probability[band == b].sum() for b in range(5)])
    # the bump sits on the 1k-5k band (t 1-2), the floor keeps the rare bands in play
    assert share.argmax() == 1 and (share > 0.02).all()
    assert share[1] > share[4] > 0 and share[0] < share[1]


def test_the_flat_floor_is_the_smooth_target_without_its_bump_and_is_flat_along_the_coordinate():
    ranks = synthetic_ranks()
    flat = design.smooth_rank_weights(ranks, design.FLAT_RANK_TARGET)
    no_bump = design.smooth_rank_weights(ranks, replace(design.SMOOTH_TARGET, bump_height=0.0))
    assert flat / flat.sum() == pytest.approx(no_bump / no_bump.sum())  # g constant: scale only
    assert QUIZ_TYPES["general"].draw.rank_target == design.FLAT_RANK_TARGET
    assert QUIZ_TYPES["validation"].draw.rank_target == design.SMOOTH_TARGET
    knots = np.log(np.array(design.FLAT_RANK_TARGET.knots, dtype=float))
    coordinate = PchipInterpolator(knots, np.arange(len(knots)))
    t = coordinate(np.log(np.maximum(ranks, design.FLAT_RANK_TARGET.minimum_rank)))
    mass = np.array([flat[(t >= k) & (t < k + 1)].sum() for k in range(5)]) / flat.sum()
    assert mass == pytest.approx(np.full(5, 0.2), abs=0.05)  # equal mass per band unit


def test_smooth_density_matches_the_exact_kernel_sum():
    ranks = synthetic_ranks()
    log_ranks = np.log(ranks.astype(float))
    at = np.log(np.array([100.0, 1_000.0, 20_000.0]))
    bandwidth = design.SMOOTH_TARGET.bandwidth
    exact = [
        np.exp(-0.5 * ((x - log_ranks) / bandwidth) ** 2).sum()
        / (bandwidth * np.sqrt(2 * np.pi) * len(log_ranks))
        for x in at
    ]
    assert design._pool_density(log_ranks, at, bandwidth) == pytest.approx(exact, rel=0.01)


def test_smooth_draw_is_deterministic_given_a_seed_and_records_its_parameters():
    bank = make_bank()
    first = plan_of("validation", bank, None, 11, 20)
    again = plan_of("validation", bank, None, 11, 20)
    assert [i.word for i in first.items] == [i.word for i in again.items]
    real = next(i for i in first.items if i.is_real_word)
    assert real.selection.design == validation_draw.DESIGN
    recorded = real.selection.parameters
    assert (
        recorded["floor"] == 0.3
        and recorded["bump_height"] == 1.0
        and recorded["centre"] == 1.9
        and recorded["bandwidth"] == 0.25
    )
    assert recorded["knots"] == (100, 1_000, 5_000, 20_000, 50_000, 100_000)
    assert recorded["remaining_pool"] > 0


def history_of(words, **changes):
    """One synthetic answer per word (real or made-up, as the bank says)."""
    return [synthetic_observation(f"h{n}", word=w, **changes) for n, w in enumerate(words)]


def plan_of(purpose, bank, model, seed, length, answered=(), history=None):
    history = history_of(answered) if history is None else history
    return build_session(
        QUIZ_TYPES[purpose], bank, history, model, np.random.default_rng(seed), length, NOW
    )


def first_items(purpose, trials, bank, model, seed=0):
    generator = np.random.default_rng(seed)
    quiz_type = QUIZ_TYPES[purpose]
    return [
        build_session(quiz_type, bank, [], model, generator, length=1, now=NOW).items[0]
        for _ in range(trials)
    ]


@pytest.mark.parametrize("purpose", ["general", "validation"])
def test_recorded_probabilities_match_empirical_frequencies(purpose):
    bank = make_bank()
    trials = 20_000
    drawn = first_items(purpose, trials, bank, make_model(bank.items))
    probability = {}
    for item in drawn:
        probability.setdefault(item.word, item.selection.probability)
        assert probability[item.word] == pytest.approx(item.selection.probability)
    counts = Counter(item.word for item in drawn)
    pool = [i for i in bank.items if purpose == "general" or i.gloss]
    # all real words and all made-up words together carry probability 1
    made_up = [i.word for i in drawn if not i.is_real_word]
    share = QUIZ_TYPES[purpose].made_up_share
    assert len(set(made_up)) == (10 if share else 0)
    assert sum(probability[i.word] for i in pool) == pytest.approx(1 - share)
    assert sum(probability[w] for w in set(made_up)) == pytest.approx(share)
    for word, chance in probability.items():
        spread = (chance * (1 - chance) / trials) ** 0.5
        assert counts[word] / trials == pytest.approx(chance, abs=5 * spread)
    assert len(made_up) / trials == pytest.approx(share, abs=0.015)
    if purpose == "validation":
        weights = design.smooth_rank_weights(np.array([i.rank for i in pool]))
        members = [np.array([in_band(band, i.rank) for i in pool]) for band in FOCUS_BANDS]
        populated = [(band, m) for band, m in zip(FOCUS_BANDS, members, strict=True) if m.any()]
        focus_share = sum(band.share for band, _ in populated)
        for index, (item, weight) in enumerate(zip(pool, weights, strict=True)):
            expected = (1 - focus_share) * weight / weights.sum()
            expected += sum(band.share / m.sum() * m[index] for band, m in populated)
            assert probability[item.word] == pytest.approx((1 - share) * expected)


def test_path_chances_sum_to_one_and_follow_the_settings():
    general, validation = QUIZ_TYPES["general"], QUIZ_TYPES["validation"]
    both = frozenset({"multiple_choice", "self_test"})
    fixed_mix = {"self_test": 0.50, "multiple_choice": 0.10, "none": 0.40}
    for probability_known in (0.0, 0.5, 0.9):  # the general mix does not depend on P(known)
        assert general.path_chances(probability_known, both) == pytest.approx(fixed_mix)
    assert general.path_chances(0.5, frozenset()) == {"none": 1.0}  # no follow-up can be built
    assert validation.path_chances(0.5, both) == {
        "self_test": 1.0,
        "none": 0.0,
    }


def test_screens_per_path():
    general, validation = QUIZ_TYPES["general"], QUIZ_TYPES["validation"]
    assert general.screens("none", True) == ("answer",)
    assert general.screens("multiple_choice", True) == ("answer", "multiple_choice", "reveal")
    assert validation.screens("multiple_choice", True) == ("answer", "multiple_choice", "reveal")
    assert general.screens("self_test", True) == ("answer", "reveal", "self_grade")
    for path in ("none", "multiple_choice", "self_test"):  # a made-up word: no follow-up
        assert general.screens(path, False) == ("answer",)  # general: no card, next word


def test_a_quiz_type_is_changed_by_its_settings_alone():
    self_testing = QuizType(
        **{**QUIZ_TYPES["general"].__dict__, "follow_ups": (PathChance("self_test", 0.1, 0.2),)}
    )
    plan = build_session(
        self_testing, make_bank(), [], make_model(make_items()), np.random.default_rng(6), 30, NOW
    )
    paths = {i.follow_up.path for i in plan.items if i.is_real_word}
    assert paths <= {"none", "self_test"} and "self_test" in paths


def test_uncheckable_words_are_those_without_a_gloss():
    bank = make_bank()
    unglossed = {i.word for i in bank.items if not i.gloss}
    assert unglossed and not unglossed & bank.checkable
    assert bank.checkable == {i.word for i in bank.items if i.gloss}


def test_validation_reveals_and_grades_every_word():
    bank = make_bank()
    plan = plan_of("validation", bank, None, 1, 36)
    for item in plan.items:
        assert item.is_real_word
        assert item.follow_up.path == "self_test"
        assert item.follow_up.path_probability == 1
        assert item.follow_up.screens == ("answer", "reveal", "self_grade")
        assert item.follow_up.multiple_choice is None and item.follow_up.meaning


def test_general_items_record_path_probability_honestly():
    bank = make_bank()
    plan = plan_of("general", bank, make_model(bank.items), 2, 50)
    mix = {"self_test": 0.50, "multiple_choice": 0.10, "none": 0.40}
    seen = set()
    for item in plan.items:
        follow_up = item.follow_up
        seen.add(follow_up.path)
        if item.is_real_word and item.word not in bank.checkable:  # no gloss: nothing to show
            assert follow_up.path == "none" and follow_up.path_probability == 1.0
            continue
        assert follow_up.path_probability == pytest.approx(mix[follow_up.path])
        if follow_up.multiple_choice:
            choice = follow_up.multiple_choice
            assert choice.version == CHECK_VERSION and choice.offers_dont_know
            assert choice.correct_option in choice.options
            assert follow_up.screens == ("answer", "multiple_choice", "reveal")
        if item.is_real_word and follow_up.path == "self_test":
            assert follow_up.screens == ("answer", "reveal", "self_grade")
            assert follow_up.meaning
    assert seen == {"none", "self_test", "multiple_choice"}


def test_path_frequency_follows_the_general_mix():
    bank = make_bank()
    drawn = first_items("general", 4000, bank, make_model(bank.items), seed=3)
    real = [i for i in drawn if i.is_real_word and i.word in bank.checkable]
    counts = Counter(i.follow_up.path for i in real)
    for path, share in {"none": 0.40, "self_test": 0.50, "multiple_choice": 0.10}.items():
        assert counts[path] / len(real) == pytest.approx(share, abs=0.03)


def test_a_prefix_of_a_plan_is_a_plan():
    bank = make_bank()
    plan = plan_of("general", bank, make_model(bank.items), 8, 30)
    shorter = plan.first(12)
    assert shorter.session_id == plan.session_id and shorter.items == plan.items[:12]


def test_broad_validation_draw_excludes_previously_answered_words():
    bank = make_bank()
    model = make_model(bank.items)
    answered = {i.word for i in bank.items[:-10]} | {m["word"] for m in bank.made_up[:5]}
    plan = plan_of("validation", bank, model, 4, 6, answered)
    assert not {i.word for i in plan.items} & answered
    general = plan_of("general", bank, model, 4, 45, answered)
    assert {i.word for i in general.items if i.is_real_word} & answered


def test_a_session_has_no_duplicate_words_and_a_small_pool_is_an_error():
    bank = make_bank()
    model = make_model(bank.items)
    plan = plan_of("general", bank, model, 9, 50)
    assert len({i.word for i in plan.items}) == len(plan.items) == 50
    with pytest.raises(ValueError, match="too few"):
        plan_of("general", bank, model, 0, 80)
    answered = [i.word for i in bank.items[:-1]]
    with pytest.raises(ValueError, match="too few"):
        plan_of("validation", bank, model, 0, 40, answered)


def expected_probabilities(plan, bank, model):
    """The recorded probability of each real item, recomputed from the definition: every draw is
    0.94 * (0.75 sd / sum sd + 0.25 floor / sum floor) over the words not yet drawn."""
    items = bank.items
    readout = model.readout(
        [i.word for i in items], [StubSource(items).features(i.word) for i in items]
    )
    sd = np.sqrt(readout.recall_variance)
    floor = design.smooth_rank_weights(np.array([i.rank for i in items]), design.FLAT_RANK_TARGET)
    position = {i.word: n for n, i in enumerate(items)}
    available = np.ones(len(items), dtype=bool)
    result = []
    for item in plan.items:
        if not item.is_real_word:
            continue
        n = position[item.word]
        mix = 0.75 * sd[n] / sd[available].sum() + 0.25 * floor[n] / floor[available].sum()
        result.append((item, 0.94 * mix))
        available[n] = False
    return result


def test_general_probabilities_are_exact_per_draw_without_replacement():
    bank = make_bank()
    model = make_model(bank.items)
    plan = plan_of("general", bank, model, 12, 40)
    expected = expected_probabilities(plan, bank, model)
    assert len(expected) > 30
    for item, probability in expected:
        assert item.selection.probability == pytest.approx(probability)
        assert item.selection.design == design.UNCERTAINTY_FLOOR_DESIGN


def test_words_with_a_shown_meaning_are_drawn_like_any_other_and_flagged():
    bank = make_bank()
    model = make_model(bank.items)
    shown = {i.word for i in bank.items[10:20]}
    revealed = FollowUp("self_test", 0.5, True, None, "match")
    plan = plan_of(
        "general", bank, model, 12, 40, history=history_of(sorted(shown), follow_up=revealed)
    )
    for item, probability in expected_probabilities(plan, bank, model):
        assert item.selection.probability == pytest.approx(probability)
        recorded = item.selection.parameters
        assert recorded["meaning_shown_before"] == (item.word in shown)
        assert recorded["earlier_answer_count"] == (item.word in shown)
    assert any(i.word in shown for i in plan.items)


def test_the_general_draw_records_what_it_knew_about_the_word():
    bank = make_bank()
    model = make_model(bank.items)
    word = bank.items[3].word
    five_hours_ago = (NOW - timedelta(hours=5)).isoformat()
    history = history_of([word, word], time=five_hours_ago, answer="familiar")
    history[0] = replace(history[0], answer="know", time=(NOW - timedelta(hours=9)).isoformat())
    plan = plan_of("general", bank, model, 2, 50, history=history)
    recorded = {i.word: i.selection.parameters for i in plan.items if i.is_real_word}
    parameters = recorded[word]
    assert parameters["earlier_answer_count"] == 2 and parameters["last_answer"] == "familiar"
    assert parameters["hours_since_last_answer"] == pytest.approx(5.0)
    assert parameters["meaning_shown_before"] is False
    assert parameters["uncertainty_share"] == 0.75 and parameters["made_up_share"] == 0.06
    assert parameters["floor_design"] == design.SMOOTH_DESIGN
    assert parameters["floor"] == design.FLAT_RANK_TARGET.parameters()
    assert 0 < parameters["recall"] < 1 and parameters["recall_sd"] > 0
    fresh = next(p for w, p in recorded.items() if w != word)
    assert fresh["earlier_answer_count"] == 0 and fresh["last_answer"] is None
    assert fresh["hours_since_last_answer"] is None
    assert "probability_known" not in parameters


def test_a_quiz_that_needs_the_model_refuses_without_one():
    with pytest.raises(ValueError, match="learner model"):
        plan_of("general", make_bank(), None, 0, 5)


def timeline_for(item, offset="+09:00") -> ScreenTimes:
    """A plausible timeline of the item's planned screens, one second apart."""
    screens = tuple(
        ScreenTime(
            name,
            f"2026-12-03T09:14:0{number}.100{offset}",
            f"2026-12-03T09:14:0{number}.900{offset}",
            800,
            None,
        )
        for number, name in enumerate(item.follow_up.screens)
    )
    return ScreenTimes(f"2026-12-03T09:10:00.000{offset}", "Asia/Seoul", screens)


def plan_and_answers(purpose="general", seed=5):
    bank = make_bank()
    model = make_model(bank.items)
    plan = plan_of(purpose, bank, model, seed, 36)
    answers = []
    for index, item in enumerate(plan.items):
        follow_up = item.follow_up
        response = grade = None
        answer = "know" if index % 3 else "new"
        if "multiple_choice" in follow_up.screens:
            response = ChoiceResponse(
                follow_up.multiple_choice.correct_option if index % 2 else None
            )
            if not follow_up.multiple_choice.offers_dont_know and response.chosen is None:
                response = ChoiceResponse(follow_up.multiple_choice.options[0])
        if "self_grade" in follow_up.screens:
            grade = "unrecognized" if answer == "new" else ("miss", "match")[index % 2]
        times = timeline_for(item)
        answers.append(PhoneAnswer(item.word, answer, 1500 + index, response, grade, times))
    return plan, answers


@pytest.mark.parametrize("purpose", ["general", "validation"])
def test_session_round_trip_through_json_and_the_log(tmp_path, purpose):
    plan, answers = plan_and_answers(purpose)
    revived = SessionPlan.from_dict(json.loads(json.dumps(plan.to_dict())))
    assert json.loads(json.dumps(revived.to_dict())) == json.loads(json.dumps(plan.to_dict()))
    log = tmp_path / "learner" / "observations.jsonl"
    assert record_answers(log, revived, answers, recorded_at=NOW) == len(plan.items)
    observations = read_observations(log)
    assert [o.word for o in observations] == [i.word for i in plan.items]
    paths = set()
    for observation, item, answer in zip(observations, plan.items, answers, strict=True):
        planned, recorded = item.follow_up, observation.follow_up
        paths.add(recorded.path)
        assert observation.purpose == purpose
        assert observation.selection.probability == item.selection.probability
        assert observation.selection.design == item.selection.design
        assert recorded.path == planned.path and recorded.decided_before_answer is True
        assert recorded.path_probability == planned.path_probability
        assert observation.is_real_word == item.is_real_word
        assert observation.base_word == item.base_word
        assert observation.answer == answer.answer
        assert recorded.self_grade == answer.self_grade
        if planned.multiple_choice and "multiple_choice" in planned.screens:
            choice = recorded.multiple_choice
            assert choice.options == planned.multiple_choice.options
            assert choice.version == planned.multiple_choice.version
            assert choice.chosen == answer.multiple_choice.chosen
            assert choice.correct == (choice.chosen == planned.multiple_choice.correct_option)
        else:
            assert recorded.multiple_choice is None
    assert {"none", "multiple_choice"} <= paths if purpose == "general" else paths == {"self_test"}
    assert (
        record_answers(log, revived, answers, recorded_at=NOW) == 0
    )  # resending records nothing new
    assert len(read_observations(log)) == len(plan.items)


def test_a_made_up_word_keeps_its_drawn_path_but_has_no_follow_up_record():
    plan, answers = plan_and_answers("general", seed=11)
    made_up = [
        (i, item, answer)
        for i, (item, answer) in enumerate(zip(plan.items, answers, strict=True))
        if not item.is_real_word
    ]
    assert made_up
    records = observations_from_answers(plan, answers, NOW)
    for index, item, _ in made_up:
        recorded = records[index].follow_up
        assert recorded.path == item.follow_up.path
        assert recorded.path_probability == item.follow_up.path_probability
        assert recorded.multiple_choice is None and recorded.self_grade is None
        assert not records[index].is_real_word


def test_answer_validation():
    plan, answers = plan_and_answers("general")
    with pytest.raises(ValueError, match="not in session"):
        observations_from_answers(plan, [PhoneAnswer("nonsense", "know", 1)])
    with pytest.raises(ValueError, match="twice"):
        observations_from_answers(plan, [answers[0], answers[0]])
    with pytest.raises(ValueError, match="unknown answer"):
        observations_from_answers(plan, [PhoneAnswer(plan.items[0].word, "maybe", 1)])

    def first_with(screen):
        return next(
            (a, i)
            for a, i in zip(answers, plan.items, strict=True)
            if screen in i.follow_up.screens
        )

    choice_answer, choice_item = first_with("multiple_choice")
    bare = PhoneAnswer(choice_answer.word, "know", 1, None, None)
    with pytest.raises(ValueError, match="multiple-choice response"):
        observations_from_answers(plan, [bare])
    unasked = next(
        a for a, i in zip(answers, plan.items, strict=True) if i.follow_up.path == "self_test"
    )
    extra = PhoneAnswer(unasked.word, "know", 1, ChoiceResponse("x"), unasked.self_grade)
    with pytest.raises(ValueError, match="multiple-choice response"):
        observations_from_answers(plan, [extra])
    wrong = PhoneAnswer(choice_answer.word, "know", 1, ChoiceResponse("not an option"))
    with pytest.raises(ValueError, match="not among the options"):
        observations_from_answers(plan, [wrong])
    ungraded = PhoneAnswer(unasked.word, "know", 1, None, None)
    with pytest.raises(ValueError, match="self-grade"):
        observations_from_answers(plan, [ungraded])
    graded_choice = PhoneAnswer(
        choice_answer.word, "know", 1, choice_answer.multiple_choice, "match"
    )
    with pytest.raises(ValueError, match="self-grade"):
        observations_from_answers(plan, [graded_choice])  # this choice has no self-grade
    bad_grade = PhoneAnswer(unasked.word, "know", 1, None, "recognized")
    with pytest.raises(ValueError, match="was not offered"):
        observations_from_answers(plan, [bad_grade])
    assert len(observations_from_answers(plan, answers[:3], NOW)) == 3  # partial is fine


def test_screen_times_are_required_and_must_match_the_plan():
    plan, answers = plan_and_answers("validation")
    answer = next(a for a in answers if len(a.screen_times.screens) > 1)
    with pytest.raises(ValueError, match="screen times are missing"):
        observations_from_answers(plan, [replace(answer, screen_times=None)])
    times = answer.screen_times
    short = replace(times, screens=times.screens[:-1])
    with pytest.raises(ValueError, match="do not match the plan"):
        observations_from_answers(plan, [replace(answer, screen_times=short)])
    (record,) = observations_from_answers(plan, [answer], NOW)
    assert record.screen_times == times
    assert [s.screen for s in record.screen_times.screens] == list(
        plan.items[[i.word for i in plan.items].index(answer.word)].follow_up.screens
    )


def test_a_timestamp_without_a_utc_offset_is_refused():
    with pytest.raises(ValueError, match="no UTC offset"):
        ScreenTime("answer", "2026-12-03T09:14:05.123", "2026-12-03T09:14:06.000+09:00", 5, None)
    with pytest.raises(ValueError, match="no UTC offset"):
        ScreenTimes("2026-12-03T09:14:05", "Asia/Seoul", ())


def synthetic_observation(identifier, **changes) -> Observation:
    fields = {
        "id": identifier,
        "time": "2026-01-02T03:04:05+00:00",
        "source": "test",
        "kind": "vocabulary_answer",
        "word": "w" + identifier,
        "part_of_speech": None,
        "is_real_word": True,
        "answer": "know",
        "response_ms": 1000,
        "purpose": "general",
        "selection": None,
        "follow_up": FollowUp.none(),
        "screen_times": None,
    }
    return Observation(**{**fields, **changes})


def test_every_answer_enters_the_fit_and_its_cache_key(tmp_path, lexicon):
    general = [synthetic_observation("a"), synthetic_observation("b", answer="new")]
    validation = synthetic_observation("c", purpose=PURPOSE_VALIDATION)
    facts = tmp_path / "facts.json"
    facts.write_text("{}", encoding="utf-8")
    key = cache_key(general, facts, lexicon)
    assert key != cache_key([*general, validation], facts, lexicon)
    assert key != cache_key(general[:1], facts, lexicon)
    log = tmp_path / "observations.jsonl"  # no answers at all: nothing to fit
    log.write_text("", encoding="utf-8")
    with pytest.raises(NoObservations):
        current_model(lexicon, log, facts, tmp_path / "cache")


def test_validation_mixes_balanced_reading_probes_with_the_broad_draw():
    from leveler.learner.reading_evidence import ReadingEvidence

    bank = make_bank()
    words = [item.word for item in bank.items if item.gloss][:3]
    recent = NOW - timedelta(hours=5)
    older = NOW - timedelta(days=8)
    reading = [
        ReadingEvidence(words[0], "book", 0, recent, recent, "tap"),
        ReadingEvidence(words[1], "book", 1, older, older, "no_tap"),
        ReadingEvidence(words[2], "book", 2, older, older, "tap"),
    ]
    history = history_of([words[0]], time=(NOW - timedelta(days=1)).isoformat())
    history += [replace(history[0], id="subsequent-quiz", word=words[2], time=recent.isoformat())]
    plan = build_session(
        QUIZ_TYPES["validation"],
        bank,
        history,
        None,
        np.random.default_rng(12),
        length=25,
        now=NOW,
        reading=reading,
    )
    by_word = {item.word: item for item in plan.items}
    assert words[2] not in by_word
    assert "broad" in {item.selection.parameters["branch"] for item in plan.items}
    assert by_word[words[0]].selection.parameters["branch"] == "reading"
    assert by_word[words[1]].selection.parameters["reading_outcome"] == "no_tap"
    assert by_word[words[1]].selection.parameters["delay_band"] == "seven_days_or_more"
    for item in plan.items:
        params = item.selection.parameters
        share = params["reading_share"]
        expected = (
            share * params["reading_probability"]
            + params["focus_share"] * params["focus_probability"]
            + params["broad_share"] * params["broad_probability"]
        )
        assert item.selection.probability == pytest.approx(expected)
        assert share + params["focus_share"] + params["broad_share"] == pytest.approx(1.0)
        assert params["focus_bands"] == [[b.lowest, b.highest, b.share] for b in FOCUS_BANDS]


def test_validation_focus_band_is_oversampled_and_recorded():
    bank = make_bank()
    plan = build_session(
        QUIZ_TYPES["validation"], bank, [], None, np.random.default_rng(5), length=20, now=NOW
    )
    rank = {item.word: item.rank for item in bank.items}
    focus = [i for i in plan.items if i.selection.parameters["branch"] == "focus"]
    assert focus and all(any(in_band(b, rank[i.word]) for b in FOCUS_BANDS) for i in focus)
    populated = [b for b in FOCUS_BANDS if any(in_band(b, i.rank) for i in bank.items if i.gloss)]
    for item in plan.items:
        parameters = item.selection.parameters
        assert parameters["focus_share"] == pytest.approx(sum(b.share for b in populated))
        assert parameters["reading_share"] == 0.0
        assert item.selection.design == validation_draw.DESIGN
        assert parameters["focus_probability"] > 0 or not any(
            in_band(b, rank[item.word]) for b in FOCUS_BANDS
        )


def test_multiple_choice_corrections_preserve_original_tap_and_validate_the_chain(tmp_path):
    from leveler.learner.observations import read_log
    from leveler.learner.quiz_answers import PhoneCorrection

    plan, answers = plan_and_answers("general", seed=5)
    answer = next(answer for answer in answers if answer.multiple_choice)
    item = next(item for item in plan.items if item.word == answer.word)
    choice = item.follow_up.multiple_choice
    wrong = next(option for option in choice.options if option != choice.correct_option)
    answer = replace(answer, multiple_choice=ChoiceResponse(wrong))
    log = tmp_path / "observations.jsonl"
    correct = PhoneCorrection(
        item.word, "multiple_choice", wrong, choice.correct_option, 1, NOW.isoformat()
    )
    unknown = replace(correct, old=correct.new, new=None, number=2)
    assert record_answers(log, plan, [answer], [correct], recorded_at=NOW) == 2
    assert read_observations(log)[0].follow_up.multiple_choice.correct
    assert record_answers(log, plan, [], [correct, unknown], recorded_at=NOW) == 1
    effective = read_observations(log)[0].follow_up.multiple_choice
    assert effective.chosen is None and not effective.correct
    original = read_log(log, apply_corrections=False).observations[0].follow_up.multiple_choice
    assert original.chosen == wrong and not original.correct
    with pytest.raises(ValueError, match="previous multiple choice"):
        record_answers(log, plan, [], [replace(correct, number=3)], recorded_at=NOW)
    with pytest.raises(ValueError, match="unknown multiple_choice"):
        record_answers(
            log,
            plan,
            [],
            [replace(unknown, old=None, new="not an option", number=3)],
            recorded_at=NOW,
        )
    assert len(read_log(log).corrections) == 2
