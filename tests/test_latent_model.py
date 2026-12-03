"""The latent-class learner model on simulated learners (synthetic data only)."""

import numpy as np
import pytest

from leveler.learner.features import WordFeatureSource
from leveler.learner.latent import (
    NOT_A_WORD,
    build_latent_data,
    fit_latent,
    posterior_known,
)
from leveler.learner.latent_validation import calibration_bands, expected_calibration_error
from leveler.learner.model import (
    LearnerModel,
    estimate_known_words,
    expected_known_words,
    top_population,
)
from leveler.learner.observations import FollowUp, MultipleChoice, Observation
from leveler.text.lexicon.table import Entry, Lexicon

# The simulated learner
TRUE_INTERCEPT = 2.0
TRUE_LOG_RANK_SLOPE = -0.9  # per unit of ln(rank)
TRUE_ORIGIN_EFFECT = 1.5  # origin "loan" against "native"
TRUE_ANSWER_GIVEN_KNOWN = np.array([0.85, 0.10, 0.05])
TRUE_ANSWER_GIVEN_UNKNOWN = np.array([0.04, 0.10, 0.86])
TRUE_SLIP = 0.08
TRUE_GUESS = 0.30
CHECK_CHANCE = 0.4
ANSWER_NAMES = ("know", "unsure", "dont_know")


TRUE_DONT_KNOW_GIVEN_KNOWN = 0.04
TRUE_SPLIT_INTERCEPT, TRUE_SPLIT_SLOPE = 1.0, 0.8


def known_answer_rates(difficulty: float) -> np.ndarray:
    """P(answer | known) when easy words (high prior logit) get "know" more often."""
    know_share = 1 / (1 + np.exp(-(TRUE_SPLIT_INTERCEPT + TRUE_SPLIT_SLOPE * difficulty)))
    rest = 1 - TRUE_DONT_KNOW_GIVEN_KNOWN
    return np.array([rest * know_share, rest * (1 - know_share), TRUE_DONT_KNOW_GIVEN_KNOWN])


def make_source(size: int) -> WordFeatureSource:
    ranks = np.exp(np.linspace(np.log(5), np.log(60000), size))
    entries = [Entry(f"w{i}", "", int(r), "test", {}, {}) for i, r in enumerate(ranks)]
    facts = {
        f"w{i}": {
            "origin_kind": "loan" if i % 2 else "native",
            "pos": "N",
            "level": "L",
            "sem": "t",
        }
        for i in range(size)
    }
    return WordFeatureSource(Lexicon(entries), facts)


def observation(identifier, word, answer, real=True, check=None) -> Observation:
    path = "multiple_choice" if check else "none"
    return Observation(
        id=identifier,
        time="2026-01-01T00:00:00+00:00",
        source="simulation",
        kind="vocabulary_answer",
        word=word,
        part_of_speech=None,
        is_real_word=real,
        answer=answer,
        response_ms=None,
        purpose="general",
        selection=None,
        follow_up=FollowUp(path, 0.4 if check else 0.6, True, check, None),
        screen_times=None,
    )


def check_result(correct: bool) -> MultipleChoice:
    options = ("a", "b", "c", "d")
    return MultipleChoice(1, options, "a", "a" if correct else "b", correct)


def simulate(size=4000, made_up=800, seed=0, easy_words_say_know=False):
    generator = np.random.default_rng(seed)
    source = make_source(size)
    observations = []
    truth = []
    for i in range(size):
        features = source.features(f"w{i}")
        logit = TRUE_INTERCEPT + TRUE_LOG_RANK_SLOPE * features.log_rank
        logit += TRUE_ORIGIN_EFFECT * (i % 2) - TRUE_ORIGIN_EFFECT / 2
        known = generator.random() < 1 / (1 + np.exp(-logit))
        truth.append(known)
        rates = TRUE_ANSWER_GIVEN_KNOWN if known else TRUE_ANSWER_GIVEN_UNKNOWN
        if known and easy_words_say_know:
            rates = known_answer_rates(logit)
        answer = ANSWER_NAMES[generator.choice(3, p=rates)]
        check = None
        if generator.random() < CHECK_CHANCE:
            chance_right = 1 - TRUE_SLIP if known else TRUE_GUESS
            check = check_result(generator.random() < chance_right)
        observations.append(observation(f"r{i}", f"w{i}", answer, check=check))
    for j in range(made_up):
        answer = ANSWER_NAMES[generator.choice(3, p=TRUE_ANSWER_GIVEN_UNKNOWN)]
        observations.append(observation(f"m{j}", f"fake{j}", answer, real=False))
    return source, observations, np.array(truth)


@pytest.fixture(scope="module")
def simulated():
    source, observations, truth = simulate()
    data = build_latent_data(observations, source)
    return (
        source,
        observations,
        data,
        fit_latent(data, strength=1.0, difficulty_dependent=False),
        truth,
    )


def test_recovers_error_rates(simulated):
    _, _, _, fit, _ = simulated
    assert fit.converged
    assert fit.answer_given_known(0.0) == pytest.approx(TRUE_ANSWER_GIVEN_KNOWN, abs=0.05)
    assert fit.answer_given_unknown == pytest.approx(TRUE_ANSWER_GIVEN_UNKNOWN, abs=0.03)
    assert fit.slip == pytest.approx(TRUE_SLIP, abs=0.05)
    assert fit.guess[0] == pytest.approx(TRUE_GUESS, abs=0.05)


def test_recovers_prior_coefficients(simulated):
    _, _, _, fit, _ = simulated
    coefficients = dict(fit.named_coefficients())
    assert coefficients["ln rank"] == pytest.approx(TRUE_LOG_RANK_SLOPE, abs=0.25)
    effect = coefficients["origin=loan"] - coefficients["origin=native"]
    assert effect == pytest.approx(TRUE_ORIGIN_EFFECT, abs=0.5)


def test_posterior_beats_nothing_on_truth(simulated):
    _, _, data, fit, truth = simulated
    posterior = posterior_known(fit, data)
    assert posterior[truth].mean() > 0.8 > posterior[~truth].mean() + 0.3


def test_posterior_logic(simulated):
    source, _, _, fit, _ = simulated
    cases = {
        "prior": [],
        "know": [observation("a", "w700", "know")],
        "know_passed": [observation("b", "w700", "know", check=check_result(True))],
        "know_failed": [observation("c", "w700", "know", check=check_result(False))],
        "dont_know": [observation("d", "w700", "dont_know")],
    }
    probability = {}
    for name, rows in cases.items():
        data = build_latent_data([*rows, observation("x", "w1", "know")], source)
        index = data.lemmas.index("w700") if rows else None
        probability[name] = (
            posterior_known(fit, data)[index]
            if rows
            else float(fit.prior([source.features("w700")])[0])
        )
    assert probability["know_passed"] > probability["know"] > probability["prior"]
    assert probability["prior"] > probability["dont_know"]
    assert probability["know_failed"] < probability["know"]


def test_made_up_words_are_never_known(simulated):
    source, observations, data, fit, _ = simulated
    made_up_answers = [o for o in observations if not o.is_real_word]
    assert (data.word_index[data.made_up_rows] == NOT_A_WORD).all()
    assert len(data.made_up_rows) == len(made_up_answers)
    model = LearnerModel.from_fit(fit, data, source)
    assert not any(word.startswith("fake") for word in model.posterior_by_word)
    # Claiming to know made-up words raises the false-alarm rate of the "not known" state
    overclaiming = [observation(f"o{i}", f"fake{i}", "know", real=False) for i in range(100)]
    extra = build_latent_data([*observations, *overclaiming], source)
    refit = fit_latent(extra, strength=1.0)
    assert refit.answer_given_unknown[0] > fit.answer_given_unknown[0]


def test_bootstrap_range_contains_estimate(simulated):
    source, _, data, fit, _ = simulated
    model = LearnerModel.from_fit(fit, data, source)
    population = top_population(source, top=100_000)
    result = estimate_known_words(model, population, bootstrap_repetitions=12)
    assert result.low <= result.estimate <= result.high
    assert result.estimate == pytest.approx(expected_known_words(model, population))
    assert 0 < result.estimate < len(population.lemmas)


def test_probability_known_uses_posterior_then_prior(simulated):
    source, _, data, fit, _ = simulated
    model = LearnerModel.from_fit(fit, data, source)
    assert model.probability_known("w5") == model.posterior_by_word["w5"]
    assert model.probability_known("unseen") is None  # no frequency rank
    source.lexicon.by_lemma["fresh"] = [Entry("fresh", "", 100, "test", {}, {})]
    assert 0 < model.probability_known("fresh") < 1


def test_calibration_bands():
    predicted = np.linspace(0.05, 0.95, 100)
    observed = np.random.default_rng(1).random(100) < predicted
    bands = calibration_bands(predicted, observed, bands=5)
    assert sum(b.n for b in bands) == 100
    assert [b.mean_predicted for b in bands] == sorted(b.mean_predicted for b in bands)
    perfect = calibration_bands(predicted, predicted, bands=5)
    assert expected_calibration_error(perfect) < 0.01


def test_recovers_difficulty_dependent_answer_rates():
    source, observations, _ = simulate(easy_words_say_know=True)
    fit = fit_latent(build_latent_data(observations, source), strength=1.0)
    assert fit.converged
    for difficulty in (-1.0, 1.0, 3.0):
        recovered = fit.answer_given_known(difficulty)
        assert recovered == pytest.approx(known_answer_rates(difficulty), abs=0.08)
    assert fit.know_split_slope == pytest.approx(TRUE_SPLIT_SLOPE, abs=0.3)
    assert fit.dont_know_given_known == pytest.approx(TRUE_DONT_KNOW_GIVEN_KNOWN, abs=0.03)


def test_forced_choice_is_fitted_as_its_own_check_version():
    source = make_source(4)
    options = ("a", "b", "c", "d", "e")
    with_dont_know = MultipleChoice(3, options, "a", "a", True)
    forced = MultipleChoice(4, options, "a", "b", False)
    rows = [
        observation("a", "w0", "know", check=with_dont_know),
        observation("b", "w1", "know", check=forced),
        observation("c", "w2", "know"),
    ]
    data = build_latent_data(rows, source)
    assert data.check_versions == (3, 4)
    assert list(data.check_index) == [0, 1, -1] and list(data.check_correct) == [True, False, False]
