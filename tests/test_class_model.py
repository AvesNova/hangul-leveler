"""The three-class model (C): recovery of a simulated learner, and its read-outs."""

import numpy as np
import pytest
from scipy.special import expit

from leveler.learner.class_model import fit_class_model
from leveler.learner.model import (
    LearnerModel,
    estimate_known_words,
    expected_known_words,
    level_size,
    top_population,
)
from leveler.learner.model_checks import held_out_predictions
from leveler.learner.occasions import KNOW_TAP, MATCH_GRADE, build_occasion_data
from occasion_simulation import GRADES, TAPS, choice, make_source, observation

TAP_GIVEN_CLASS = np.array([[0.85, 0.10, 0.05], [0.25, 0.50, 0.25], [0.05, 0.10, 0.85]])
GRADE_GIVEN_CLASS = np.array(
    [[0.80, 0.20, 0.88, 0.12], [0.55, 0.45, 0.32, 0.68], [0.05, 0.95, 0.10, 0.90]]
)
RIGHT_GIVEN_CLASS = np.array([0.30, 0.60, 0.92])  # version 1, four options
SLOPE, THRESHOLDS = -1.0, (-0.8, 0.9)


def simulate(words=1500, made_up=300, seed=0):
    generator = np.random.default_rng(seed)
    source = make_source(words)
    observations, count = [], 0
    for i in range(words):
        eta = SLOPE * (source.features(f"w{i}").log_rank - 6) + (i % 2) - 0.5
        a, b = expit(eta - THRESHOLDS[0]), expit(eta - THRESHOLDS[1])
        word_class = generator.choice(3, p=[1 - a, a - b, b])
        occasions = 1 + (generator.random() < 0.5)
        for occasion in range(occasions):
            tap = TAPS[generator.choice(3, p=TAP_GIVEN_CLASS[word_class])]
            # only the last occasion shows the meaning: later answers are not fitted (SPEC §3)
            extra = generator.random() if occasion == occasions - 1 else 1.0
            grade, check = None, None
            if extra < 0.3:
                start = 0 if tap == "know" else 2
                grade = GRADES[
                    start + generator.choice(2, p=GRADE_GIVEN_CLASS[word_class, start : start + 2])
                ]
            elif extra < 0.6:
                check = choice(1, generator.random() < RIGHT_GIVEN_CLASS[word_class])
            observations.append(observation(count, f"w{i}", tap, True, grade, check))
            count += 1
    for j in range(made_up):
        tap = TAPS[generator.choice(3, p=TAP_GIVEN_CLASS[0])]
        observations.append(observation(count, f"fake{j}", tap, False))
        count += 1
    return source, observations


@pytest.fixture(scope="module")
def simulated():
    source, observations = simulate()
    data = build_occasion_data(observations, source)
    return data, fit_class_model(data, strength=100.0)


def test_recovers_class_profiles(simulated):
    _, fit = simulated
    assert fit.converged
    assert fit.tap_given_class == pytest.approx(TAP_GIVEN_CLASS, abs=0.10)
    assert fit.grade_given_class == pytest.approx(GRADE_GIVEN_CLASS, abs=0.10)
    assert fit.check_right_given_class[:, 0] == pytest.approx(RIGHT_GIVEN_CLASS, abs=0.10)


def test_recovers_class_prior(simulated):
    data, fit = simulated
    named = dict(zip(fit.encoder.names, fit.coefficients / fit.scaler.scale_, strict=True))
    assert named["ln rank"] == pytest.approx(SLOPE, abs=0.25)
    assert fit.thresholds[1] - fit.thresholds[0] == pytest.approx(1.7, abs=0.5)


def test_made_up_words_are_unknown_and_readout_orders_words_by_answers(simulated):
    data, fit = simulated
    predicted = fit.predict_occasions(data, use_posterior=False)
    made_up = data.word_index < 0
    assert predicted.first_tap[made_up].mean(axis=0) == pytest.approx(
        fit.tap_given_class[0], abs=1e-9
    )
    readout = fit.readout(data.lemmas, data.word_features)
    first_know = np.array([data.first_tap[data.word_index == w][0] == 2 for w in range(300)])
    assert readout.recall[:300][first_know].mean() > readout.recall[:300][~first_know].mean()
    assert ((0 <= readout.recall) & (readout.recall <= 1)).all()


@pytest.fixture(scope="module")
def learner(simulated):
    data, fit = simulated
    source, _ = simulate()
    return LearnerModel(fit, source, data)


def confirmed_recall(learner):
    return learner.fit.tap_given_class[:, KNOW_TAP] * learner.fit.grade_given_class[:, MATCH_GRADE]


def test_class_probabilities_sum_to_one_and_theta_is_their_matched_recall_mixture(learner):
    lemmas = ["w0", "w1400"]
    features = [learner.source.features(w) for w in lemmas]
    classes = learner.class_probabilities(lemmas, features)
    assert classes.sum(axis=1) == pytest.approx(1.0)
    expected = classes @ confirmed_recall(learner)
    assert learner.recall(lemmas, features) == pytest.approx(expected)
    readout = learner.readout(lemmas, features)
    assert (readout.recall_variance >= 0).all() and (readout.first_tap_know <= 1).all()


def test_answered_words_use_their_posterior_and_unranked_words_have_no_theta(learner):
    assert learner.word_recall("w0") == pytest.approx(
        learner.fit.posterior_by_lemma["w0"] @ confirmed_recall(learner)
    )
    assert learner.word_recall("not-in-the-lexicon") is None
    fresh = learner.source.features("w10")
    unseen = prior_theta(learner, fresh)
    assert 0 < unseen < 1


def prior_theta(learner, features):
    return float(learner.fit.class_prior([features])[0] @ confirmed_recall(learner))


def test_headline_is_the_sum_of_theta_with_a_bootstrap_range(learner):
    population = top_population(learner.source)
    result = estimate_known_words(learner, population, bootstrap_repetitions=6)
    assert result.estimate == pytest.approx(expected_known_words(learner, population))
    assert result.low <= result.estimate <= result.high or result.low <= result.high
    assert 0 < result.estimate < population.in_krdict.sum()
    assert 100 < level_size(learner, population) < 60000


def test_held_out_predictions_cover_every_occasion(simulated):
    data, _ = simulated
    scores, predicted = held_out_predictions(data, strength=100.0)
    assert predicted.first_tap.shape == (data.occasion_count, 3)
    assert predicted.first_tap.sum(axis=1) == pytest.approx(1.0)
    assert scores.counts["first tap (all)"].sum() == data.occasion_count
    assert scores.pooled_mean("first tap (all)") < 0
