"""Quiz types, selection, follow-up paths and session -> observation records (synthetic data)."""

import json
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator

from dictionary_tables import write_headwords
from leveler.learner import quiz_design as design
from leveler.learner import validation_draw
from leveler.learner.current import NoObservations, cache_key, current_model
from leveler.learner.features import NO_ENTRY, WordFeatures
from leveler.learner.item_bank import Bank, Item
from leveler.learner.observations import (
    FOUR_BUTTON_SCALE,
    PURPOSE_VALIDATION,
    FollowUp,
    Observation,
    quiz_window,
    read_observations,
)
from leveler.learner.quiz_answers import (
    PhoneAnswer,
    observations_from_answers,
    record_answers,
)
from leveler.learner.quiz_plan import SessionPlan
from leveler.learner.quiz_session import QuizBank, build_session, load_quiz_bank
from leveler.learner.quiz_types import QUIZ_TYPES, PathChance, QuizType
from leveler.learner.screen_times import ScreenAction, ScreenTime, ScreenTimes
from leveler.text.lexicon.krdict import KRDICT_FILE
from leveler.text.lexicon.words import WordIndex
from occasion_simulation import parametric_model
from test_distinct_words import EYE, SNOW, TODAY_ADVERB, TODAY_NOUN, WEAR, WRITE, index_of

BAND_RANKS = (500, 3000, 12000, 35000, 80000)
BAND_SIZES = (6, 8, 10, 12, 14)
MIXTURE = QUIZ_TYPES["validation"].draw.mixture
FOCUS_BANDS = MIXTURE.focus_bands


def in_band(band, rank) -> bool:
    return band.lowest <= rank <= band.highest


NOW = datetime(2026, 12, 3, 9, 0, tzinfo=UTC)


def _name(n: int) -> str:
    return "w" + "".join(chr(97 + int(d)) for d in str(n))


def make_items() -> list[Item]:
    """Items spread over the five bands; every fourth word has no gloss, so no meaning to show."""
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
    made_up = [
        {"word": f"m{_name(i)}", "pos": "NOUN", "base": items[i].word, "base_rank": 500}
        for i in range(made_up_count)
    ]
    return QuizBank(items, made_up)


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


def on_four_buttons(words):
    """One answer per word on the four buttons: such a word is not retested (validation)."""
    return history_of(words, answer_scale=FOUR_BUTTON_SCALE, answer="known")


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


@pytest.fixture
def rank_weights_worked_out_once(monkeypatch):
    """The draw weights by rank kept for each list of ranks: the same in all of many thousand draws
    from one bank."""
    weights_of = design.smooth_rank_weights
    kept = {}

    def kept_weights(ranks, target=design.SMOOTH_TARGET):
        key = (np.asarray(ranks).tobytes(), target)
        if key not in kept:
            kept[key] = weights_of(ranks, target)
            kept[key].setflags(write=False)  # a draw that changed them would change the next ones
        return kept[key]

    monkeypatch.setattr(design, "smooth_rank_weights", kept_weights)


@pytest.mark.parametrize("purpose", ["general", "validation"])
def test_recorded_probabilities_match_empirical_frequencies(purpose, rank_weights_worked_out_once):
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
        # nothing answered or read: the focus bands and the broad draw share the slots
        total = sum(band.share for band, _ in populated) + MIXTURE.broad
        for index, (item, weight) in enumerate(zip(pool, weights, strict=True)):
            expected = MIXTURE.broad * weight / weights.sum()
            expected += sum(band.share / m.sum() * m[index] for band, m in populated)
            assert probability[item.word] == pytest.approx((1 - share) * expected / total)


def test_path_chances_sum_to_one_and_follow_the_settings():
    general, validation = QUIZ_TYPES["general"], QUIZ_TYPES["validation"]
    both = frozenset({"self_test"})
    fixed_mix = {"self_test": 0.50, "none": 0.50}
    for probability_known in (0.0, 0.5, 0.9):  # the general mix does not depend on P(known)
        assert general.path_chances(probability_known, both) == pytest.approx(fixed_mix)
    assert general.path_chances(0.5, frozenset()) == {"none": 1.0}  # no follow-up can be built
    assert validation.path_chances(0.5, both) == {
        "self_test": 1.0,
        "none": 0.0,
    }


def test_screens_per_path():
    general = QUIZ_TYPES["general"]
    assert general.screens("none", True) == ("answer",)
    assert general.screens("self_test", True) == ("answer", "reveal")
    for path in ("none", "self_test"):  # a made-up word: no follow-up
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


def test_validation_reveals_every_real_word():
    bank = make_bank()
    plan = plan_of("validation", bank, None, 1, 36)
    for item in plan.items:
        if not item.is_real_word:
            assert item.follow_up.screens == ("answer",)
            continue
        assert item.follow_up.path == "self_test"
        assert item.follow_up.path_probability == 1
        assert item.follow_up.screens == ("answer", "reveal")
        assert item.follow_up.meaning


def test_general_items_record_path_probability_honestly():
    bank = make_bank()
    plan = plan_of("general", bank, make_model(bank.items), 2, 50)
    mix = {"self_test": 0.50, "none": 0.50}
    by_word = {i.word: i for i in bank.items}
    seen = set()
    for item in plan.items:
        follow_up = item.follow_up
        seen.add(follow_up.path)
        if item.is_real_word and not by_word[item.word].gloss:  # no gloss: nothing to show
            assert follow_up.path == "none" and follow_up.path_probability == 1.0
            continue
        assert follow_up.path_probability == pytest.approx(mix[follow_up.path])
        if item.is_real_word and follow_up.path == "self_test":
            assert follow_up.screens == ("answer", "reveal")
            assert follow_up.meaning
    assert seen == {"none", "self_test"}


def test_path_frequency_follows_the_general_mix():
    bank = make_bank()
    drawn = first_items("general", 4000, bank, make_model(bank.items), seed=3)
    glossed = {i.word for i in bank.items if i.gloss}
    real = [i for i in drawn if i.is_real_word and i.word in glossed]
    counts = Counter(i.follow_up.path for i in real)
    for path, share in {"none": 0.50, "self_test": 0.50}.items():
        assert counts[path] / len(real) == pytest.approx(share, abs=0.03)


def test_a_prefix_of_a_plan_is_a_plan():
    bank = make_bank()
    plan = plan_of("general", bank, make_model(bank.items), 8, 30)
    shorter = plan.first(12)
    assert shorter.session_id == plan.session_id and shorter.items == plan.items[:12]


def test_validation_never_asks_a_word_answered_on_the_four_buttons_again():
    bank = make_bank()
    model = make_model(bank.items)
    answered = {i.word for i in bank.items[:-10]} | {m["word"] for m in bank.made_up[:5]}
    plan = plan_of("validation", bank, model, 4, 6, history=on_four_buttons(answered))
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
        plan_of("validation", bank, model, 0, 40, history=on_four_buttons(answered))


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
    # "familiar" on three buttons and on four are different answers: the scale is recorded
    assert parameters["last_answer_scale"] == "know_familiar_new"
    assert parameters["hours_since_last_answer"] == pytest.approx(5.0)
    assert parameters["meaning_shown_before"] is False
    assert parameters["uncertainty_share"] == 0.75 and parameters["made_up_share"] == 0.06
    assert parameters["floor_design"] == design.SMOOTH_DESIGN
    assert parameters["floor"] == design.FLAT_RANK_TARGET.parameters()
    assert 0 < parameters["recall"] < 1 and parameters["recall_sd"] > 0
    fresh = next(p for w, p in recorded.items() if w != word)
    assert fresh["earlier_answer_count"] == 0 and fresh["last_answer"] is None
    assert fresh["last_answer_scale"] is None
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
        second_tap = None
        answer = ("unknown", "familiar", "guess", "known")[index % 4]
        if "reveal" in follow_up.screens:  # either second tap after any first tap
            second_tap = ("unknown", "known")[(index // 4) % 2]
        times = timeline_for(item)
        answers.append(PhoneAnswer(item.word, answer, 1500 + index, second_tap, times))
    return plan, answers


@pytest.mark.parametrize("purpose", ["general", "validation"])
def test_session_round_trip_through_json_and_the_log(tmp_path, purpose):
    plan, answers = plan_and_answers(purpose)
    revived = SessionPlan.from_dict(json.loads(json.dumps(plan.to_dict())))
    assert json.loads(json.dumps(revived.to_dict())) == json.loads(json.dumps(plan.to_dict()))
    log = tmp_path / "learner" / "observations.jsonl"
    assert record_answers(log, WordIndex(), revived, answers, recorded_at=NOW) == len(plan.items)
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
        assert observation.answer_scale == "unknown_familiar_guess_known"
        assert observation.answer == answer.answer
        assert recorded.self_grade == answer.self_grade
        assert recorded.multiple_choice is None and recorded.reveal_protocol is None
    assert {"none", "self_test"} <= paths if purpose == "general" else paths == {"self_test"}
    assert (
        record_answers(log, WordIndex(), revived, answers, recorded_at=NOW) == 0
    )  # resending records nothing new
    assert len(read_observations(log)) == len(plan.items)


def test_an_answer_to_a_spelling_several_words_share_is_refused_and_nothing_is_written(tmp_path):
    plan, answers = plan_and_answers("general")
    shared = next(item.word for item in plan.items if item.is_real_word)
    made_up = next(item.word for item in plan.items if not item.is_real_word)
    index = index_of(
        replace(EYE, headword=shared),
        replace(SNOW, headword=shared),
        # a made-up word is about no word, whatever the dictionary holds
        replace(WRITE, headword=made_up),
        replace(WEAR, headword=made_up),
    )
    log = tmp_path / "observations.jsonl"
    with pytest.raises(ValueError, match=f"several words are spelled '{shared}'"):
        record_answers(log, index, plan, answers, recorded_at=NOW)
    assert not log.exists()
    others = [answer for answer in answers if answer.word != shared]
    assert record_answers(log, index, plan, others, recorded_at=NOW) == len(others)


@pytest.mark.parametrize("purpose", ["general", "validation"])
def test_no_quiz_draws_a_spelling_that_several_words_share(purpose):
    items = make_items()
    shared = {item.word for item in items[::3]}
    two_words = [
        replace(entry, entry_id=f"{word}-{entry.entry_id}", headword=word)
        for word in shared
        for entry in (EYE, SNOW)
    ]
    two_classes = [replace(entry, headword=items[1].word) for entry in (TODAY_NOUN, TODAY_ADVERB)]
    bank = QuizBank.from_bank(Bank(items), index_of(*two_words, *two_classes))
    assert {item.word for item in bank.items} == {item.word for item in items} - shared
    model = make_model(items) if QUIZ_TYPES[purpose].needs_model else None
    # answered before the change, so retests of the validation draw, were they let in
    history = history_of(sorted(shared))
    drawn = [
        item.word
        for seed in range(50)
        for item in build_session(
            QUIZ_TYPES[purpose], bank, history, model, np.random.default_rng(seed), 20, NOW
        ).items
    ]
    assert len(drawn) == 1000 and not set(drawn) & shared


def test_the_quiz_bank_is_loaded_without_the_shared_spellings_of_the_dictionary(
    tmp_path, monkeypatch
):
    table = tmp_path / KRDICT_FILE
    table.parent.mkdir(parents=True)
    table.write_text(
        "lemma,pos,homonym,sense,equivalent,definition,level,krdict_id,source\n"
        "눈,명사,1,1,eye,An organ.,초급,1,test\n"
        "눈,명사,2,1,snow,Frozen rain.,초급,2,test\n"
        "학교,명사,1,1,school,A place.,초급,3,test\n",
        encoding="utf-8",
    )
    write_headwords(tmp_path)
    bank = Bank([Item("눈", "NOUN", 300, "eye"), Item("학교", "NOUN", 400, "school")])
    monkeypatch.setattr("leveler.learner.item_bank.load_or_build", lambda *paths: bank)
    loaded = load_quiz_bank(tmp_path / "lexicon.csv", tmp_path, tmp_path / "item_bank.json")
    assert [item.word for item in loaded.items] == ["학교"]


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
        assert recorded.self_grade is None
        assert not records[index].is_real_word


def test_answer_validation():
    plan, answers = plan_and_answers("general")
    with pytest.raises(ValueError, match="not in session"):
        observations_from_answers(plan, [PhoneAnswer("nonsense", "known", 1)])
    with pytest.raises(ValueError, match="twice"):
        observations_from_answers(plan, [answers[0], answers[0]])
    with pytest.raises(ValueError, match="unknown answer"):
        observations_from_answers(plan, [PhoneAnswer(plan.items[0].word, "maybe", 1)])
    with pytest.raises(ValueError, match="unknown answer 'know'"):  # a button of the old scale
        observations_from_answers(plan, [PhoneAnswer(plan.items[0].word, "know", 1)])

    graded = next(
        a
        for a, i in zip(answers, plan.items, strict=True)
        if i.is_real_word and i.follow_up.path == "self_test"
    )
    ungraded = PhoneAnswer(graded.word, "known", 1, None)
    with pytest.raises(ValueError, match="second tap does not match the plan"):
        observations_from_answers(plan, [ungraded])
    ungradable = next(
        a
        for a, i in zip(answers, plan.items, strict=True)
        if i.is_real_word and i.follow_up.path == "none"
    )
    extra = PhoneAnswer(ungradable.word, "known", 1, "known")
    with pytest.raises(ValueError, match="second tap does not match the plan"):
        observations_from_answers(plan, [extra])  # no reveal was planned
    for not_a_second_tap in ("match", "guess"):  # a self-grade of the old scale, a first tap
        bad_grade = PhoneAnswer(graded.word, "known", 1, not_a_second_tap)
        with pytest.raises(ValueError, match="unknown second tap"):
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


def test_opened_dictionary_sections_change_nothing_but_the_screen_times():
    plan, answers = plan_and_answers("validation")
    answer = next(a for a in answers if len(a.screen_times.screens) > 1)
    opened = ScreenAction("examples_opened", "2026-12-03T09:14:01.500+09:00")
    last = replace(answer.screen_times.screens[-1], actions=(opened,))
    times = replace(answer.screen_times, screens=(*answer.screen_times.screens[:-1], last))
    (plain,) = observations_from_answers(plan, [answer], NOW)
    (with_action,) = observations_from_answers(plan, [replace(answer, screen_times=times)], NOW)
    assert with_action.screen_times.screens[-1].actions == (opened,)
    assert replace(with_action, screen_times=None) == replace(plain, screen_times=None)
    assert quiz_window(with_action) == quiz_window(plain)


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
        "answer_scale": "know_familiar_new",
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


def test_validation_mixes_retests_reading_probes_focus_bands_and_the_broad_draw():
    from leveler.learner.reading_evidence import ReadingEvidence

    bank = make_bank()
    words = [item.word for item in bank.items if item.gloss][:8]
    recent = NOW - timedelta(hours=5)
    older = NOW - timedelta(days=8)
    reading = [
        ReadingEvidence(words[0], "book", 0, recent, recent, "tap"),
        ReadingEvidence(words[1], "book", 1, older, older, "no_tap"),
        ReadingEvidence(words[2], "book", 2, older, older, "tap"),
    ]
    long_ago = (NOW - timedelta(days=20)).isoformat()
    # words[2] was quizzed after it was read (no probe); on the four buttons, so no retest either
    history = on_four_buttons([words[2]])
    history = [replace(history[0], id="subsequent-quiz", time=recent.isoformat())]
    # three-button answers: words[0] before it was read (probe and retest), the others never read
    history += history_of([words[0], words[3], words[4]], time=long_ago)
    history += history_of([words[5]], time=long_ago, answer="new", id="old-new")
    shown = FollowUp("self_test", 1.0, True, None, "match")
    history += history_of([words[6]], time=long_ago, follow_up=shown, id="old-shown")
    plan = build_session(
        QUIZ_TYPES["validation"],
        QuizBank(bank.items, []),
        history,
        None,
        np.random.default_rng(12),
        length=30,
        now=NOW,
        reading=reading,
    )
    by_word = {item.word: item for item in plan.items}
    assert words[2] not in by_word
    branch = {word: item.selection.parameters["branch"] for word, item in by_word.items()}
    assert set(branch.values()) == {"retest", "reading", "focus", "broad"}
    assert branch[words[0]] in {"retest", "reading"}
    never_answered = by_word[words[1]].selection.parameters  # read, so also a reading probe
    assert never_answered["reading_probability"] > 0 == never_answered["retest_probability"]
    assert {branch[word] for word in words[3:7]} == {"retest"}
    assert by_word[words[1]].selection.parameters["reading_outcome"] == "no_tap"
    assert by_word[words[1]].selection.parameters["delay_band"] == "seven_days_or_more"
    recorded = by_word[words[6]].selection.parameters
    assert recorded["last_answer"] == "know" and recorded["meaning_shown_before"]
    assert recorded["last_answer_scale"] == "know_familiar_new"
    assert recorded["earlier_answer_count"] == 1
    assert recorded["hours_since_last_answer"] == pytest.approx(20 * 24)
    first = plan.items[0].selection.parameters
    assert first["retest_strata"] == 3  # know unshown, new unshown, know shown
    assert first["reading_strata"] == 2  # tap under a day, no tap after seven days
    assert (first["retest_share"], first["reading_share"]) == (MIXTURE.retest, MIXTURE.reading)
    assert first["broad_share"] == pytest.approx(MIXTURE.broad)
    names = ("retest", "reading", "focus", "broad")
    for item in plan.items:
        params = item.selection.parameters
        expected = sum(params[f"{name}_share"] * params[f"{name}_probability"] for name in names)
        assert item.selection.probability == pytest.approx(expected)
        assert sum(params[f"{name}_share"] for name in names) == pytest.approx(1.0)
        assert params["focus_bands"] == [[b.lowest, b.highest, b.share] for b in FOCUS_BANDS]
        assert item.selection.design == validation_draw.DESIGN
    # the first retest slot: the strata that still have a word are equally likely, and the
    # words of a stratum not yet drawn (a retest word may have come up as a reading probe)
    first_retest = next(i for i in plan.items if i.selection.parameters["branch"] == "retest")
    drawn_before = {item.word for item in plan.items[: plan.items.index(first_retest)]}
    strata = ({words[0], words[3], words[4]}, {words[5]}, {words[6]})
    (stratum,) = [members for members in strata if first_retest.word in members]
    parameters = first_retest.selection.parameters
    assert parameters["retest_probability"] == pytest.approx(
        1 / (parameters["retest_strata"] * len(stratum - drawn_before))
    )


def test_a_validation_component_without_words_hands_its_share_to_the_others():
    bank = QuizBank(make_items(), [])
    history = history_of([item.word for item in bank.items if item.gloss][:2])
    plan = build_session(
        QUIZ_TYPES["validation"], bank, history, None, np.random.default_rng(3), length=12, now=NOW
    )
    for item in plan.items:  # nothing was read: the others keep their proportions
        params = item.selection.parameters
        assert params["reading_share"] == 0.0
        assert params["broad_share"] > MIXTURE.broad
        if params["retest_strata"]:
            assert params["retest_share"] / params["broad_share"] == pytest.approx(
                MIXTURE.retest / MIXTURE.broad
            )
        else:
            assert params["retest_share"] == 0.0
    assert {item.selection.parameters["retest_strata"] for item in plan.items} == {0, 1}


def test_mixture_shares_must_leave_the_broad_draw_a_share():
    with pytest.raises(ValueError, match="exceed 1"):
        validation_draw.MixtureShares(0.5, 0.4, (validation_draw.FocusBand(1, 10, 0.2),))


@pytest.mark.parametrize("purpose", ["general", "validation"])
def test_a_word_kept_out_is_in_no_pool(purpose):
    from leveler.learner.reading_evidence import ReadingEvidence

    items = make_items()
    bank = QuizBank(items, [])
    glossed = [item.word for item in items if item.gloss]
    kept_out = frozenset(glossed[:10])
    older = NOW - timedelta(days=8)
    # a word read before would be a reading probe of the validation draw, were it let in
    reading = [ReadingEvidence(glossed[0], "book", 0, older, older, "tap")]
    pool = [i.word for i in items if i.word not in kept_out and (purpose == "general" or i.gloss)]
    plan = build_session(
        QUIZ_TYPES[purpose],
        bank,
        [],
        make_model(items) if QUIZ_TYPES[purpose].needs_model else None,
        np.random.default_rng(4),
        length=len(pool),
        now=NOW,
        reading=reading,
        kept_out=kept_out,
    )
    assert sorted(item.word for item in plan.items) == sorted(pool)
    with pytest.raises(ValueError, match="too few"):
        build_session(
            QUIZ_TYPES[purpose],
            bank,
            [],
            make_model(items) if QUIZ_TYPES[purpose].needs_model else None,
            np.random.default_rng(4),
            length=len(pool) + 1,
            now=NOW,
            reading=reading,
            kept_out=kept_out,
        )


def test_validation_focus_band_is_oversampled_and_recorded():
    bank = make_bank()
    plan = build_session(
        QUIZ_TYPES["validation"], bank, [], None, np.random.default_rng(5), length=20, now=NOW
    )
    rank = {item.word: item.rank for item in bank.items}
    real = [i for i in plan.items if i.is_real_word]
    focus = [i for i in real if i.selection.parameters["branch"] == "focus"]
    assert focus and all(any(in_band(b, rank[i.word]) for b in FOCUS_BANDS) for i in focus)
    populated = [b for b in FOCUS_BANDS if any(in_band(b, i.rank) for i in bank.items if i.gloss)]
    focus_share = sum(b.share for b in populated)
    for item in real:
        parameters = item.selection.parameters
        # nothing answered or read: the focus bands and the broad draw share the slots
        assert parameters["focus_share"] == pytest.approx(
            focus_share / (focus_share + MIXTURE.broad)
        )
        assert parameters["reading_share"] == parameters["retest_share"] == 0.0
        assert item.selection.design == validation_draw.DESIGN
        assert parameters["focus_probability"] > 0 or not any(
            in_band(b, rank[item.word]) for b in FOCUS_BANDS
        )
