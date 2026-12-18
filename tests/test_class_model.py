"""The three-class model (C): recovery of a simulated learner, and its read-outs."""

import numpy as np
import pytest
from scipy.special import expit

from leveler.learner.class_model import fit_class_model, prior_answer_probabilities
from leveler.learner.model import (
    LearnerModel,
    estimate_known_words,
    expected_known_words,
    level_size,
    top_population,
)
from leveler.learner.model_checks import channel_calibrations, held_out_predictions
from leveler.learner.observations import FOUR_BUTTON_ANSWERS, FOUR_BUTTON_SCALE, SECOND_TAPS
from leveler.learner.occasions import KNOW_TAP, MATCH_GRADE, NO_GRADE, build_occasion_data
from occasion_simulation import GRADES, TAPS, make_source, observation

TAP_GIVEN_CLASS = np.array([[0.85, 0.10, 0.05], [0.25, 0.50, 0.25], [0.05, 0.10, 0.85]])
GRADE_GIVEN_CLASS = np.array(
    [[0.80, 0.20, 0.88, 0.12], [0.55, 0.45, 0.32, 0.68], [0.05, 0.95, 0.10, 0.90]]
)
# Four buttons: P(unknown / familiar / guess / known | class), and P(second tap "known" | class)
# after any first tap.
FOUR_BUTTON_TAP_GIVEN_CLASS = np.array(
    [[0.80, 0.10, 0.05, 0.05], [0.15, 0.35, 0.35, 0.15], [0.03, 0.07, 0.15, 0.75]]
)
SECOND_TAP_KNOWN_GIVEN_CLASS = np.array([0.08, 0.50, 0.95])
SLOPE, THRESHOLDS = -1.0, (-0.8, 0.9)


def first_tap(generator, word_class, on_four):
    """The first tap of a simulated word of this class, on three buttons or on four."""
    if on_four:
        return FOUR_BUTTON_ANSWERS[generator.choice(4, p=FOUR_BUTTON_TAP_GIVEN_CLASS[word_class])]
    return TAPS[generator.choice(3, p=TAP_GIVEN_CLASS[word_class])]


def answer_after_the_meaning(generator, word_class, tap, on_four):
    """The second tap (four buttons) or the answer to the reveal question (three buttons)."""
    if on_four:
        return SECOND_TAPS[int(generator.random() < SECOND_TAP_KNOWN_GIVEN_CLASS[word_class])]
    start = 0 if tap == "know" else 2
    return GRADES[start + generator.choice(2, p=GRADE_GIVEN_CLASS[word_class, start : start + 2])]


def simulate(words=1500, made_up=300, seed=0, four_button_share=0.0):
    """A simulated learner's answers; each answer is on four buttons with `four_button_share`."""
    generator = np.random.default_rng(seed)
    scale_generator = np.random.default_rng(seed + 1000)  # apart: the answers' own draws stay
    source = make_source(words)
    observations = []

    def add(word, word_class, real, reveal_chance):
        on_four = scale_generator.random() < four_button_share
        tap = first_tap(generator, word_class, on_four)
        grade = None
        if reveal_chance and generator.random() < reveal_chance:
            grade = answer_after_the_meaning(generator, word_class, tap, on_four)
        scale = FOUR_BUTTON_SCALE if on_four else "know_familiar_new"
        observations.append(observation(len(observations), word, tap, real, grade, scale=scale))

    for i in range(words):
        eta = SLOPE * (source.features(f"w{i}").log_rank - 6) + (i % 2) - 0.5
        a, b = expit(eta - THRESHOLDS[0]), expit(eta - THRESHOLDS[1])
        word_class = generator.choice(3, p=[1 - a, a - b, b])
        occasions = 1 + (generator.random() < 0.5)
        for occasion in range(occasions):
            # only the last occasion shows the meaning: later answers are not fitted (SPEC §3)
            add(f"w{i}", word_class, True, 0.9 if occasion == occasions - 1 else 0.0)
    for j in range(made_up):
        add(f"fake{j}", 0, False, 0.0)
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


def test_three_button_answers_alone_leave_the_four_button_readouts_at_their_prior(simulated):
    data, fit = simulated
    prior = prior_answer_probabilities()
    assert fit.four_button_tap_given_class == pytest.approx(prior.four_button_tap, abs=1e-12)
    assert fit.second_tap_given_class == pytest.approx(prior.second_tap, abs=1e-12)
    predicted = fit.predict_occasions(data, use_posterior=False)
    assert np.isnan(predicted.four_button_tap).all() and np.isnan(predicted.second_tap).all()
    assert not np.isnan(predicted.first_tap).any()


@pytest.fixture(scope="module")
def mixed():
    """The same learner answering half the time on three buttons and half on four."""
    source, observations = simulate(words=6000, made_up=400, seed=1, four_button_share=0.5)
    data = build_occasion_data(observations, source)
    return data, fit_class_model(data, strength=100.0)


def test_answers_on_both_scales_recover_each_scale_s_own_profile(mixed):
    data, fit = mixed
    assert fit.converged
    assert data.three_button.sum() > 3000 and data.four_button.sum() > 3000
    assert fit.tap_given_class == pytest.approx(TAP_GIVEN_CLASS, abs=0.08)
    # the unknown class rarely taps Know: its Match share rests on few answers
    assert fit.grade_given_class == pytest.approx(GRADE_GIVEN_CLASS, abs=0.15)
    assert fit.four_button_tap_given_class == pytest.approx(FOUR_BUTTON_TAP_GIVEN_CLASS, abs=0.08)
    # P(second tap "known" | class, first tap): the planted value where the class often gives
    # that first tap (elsewhere the few answers leave it near its pseudo-counts)
    second_known = fit.second_tap_given_class[:, :, 1]
    assert fit.second_tap_given_class.sum(axis=2) == pytest.approx(1.0)
    assert second_known[0, 0] == pytest.approx(SECOND_TAP_KNOWN_GIVEN_CLASS[0], abs=0.10)
    assert second_known[1, 1:3] == pytest.approx(SECOND_TAP_KNOWN_GIVEN_CLASS[1], abs=0.15)
    assert second_known[2, 3] == pytest.approx(SECOND_TAP_KNOWN_GIVEN_CLASS[2], abs=0.10)
    named = dict(zip(fit.encoder.names, fit.coefficients / fit.scaler.scale_, strict=True))
    assert named["ln rank"] == pytest.approx(SLOPE, abs=0.25)


def test_a_four_button_answer_moves_the_three_button_recall_readout(mixed):
    """Theta stays P(Know then Match), and a word answered only on four buttons still gets its
    posterior from those taps: "known" words read out higher than "unknown" ones."""
    data, fit = mixed
    readout = fit.readout(data.lemmas, data.word_features)
    first_rows = np.flatnonzero(~data.is_later_answer & data.four_button & (data.word_index >= 0))
    words, taps = data.word_index[first_rows], data.first_tap[first_rows]
    recall_after = [readout.recall[words[taps == tap]].mean() for tap in range(4)]
    assert recall_after[0] < recall_after[1] < recall_after[3]
    assert recall_after[0] < recall_after[2] < recall_after[3]
    posterior = fit.posterior_by_lemma[data.lemmas[words[0]]]
    assert readout.recall[words[0]] == pytest.approx(
        posterior @ (fit.tap_given_class[:, KNOW_TAP] * fit.grade_given_class[:, MATCH_GRADE])
    )


def test_held_out_predictions_score_each_occasion_on_its_own_scale(mixed):
    data, _ = mixed
    scores, predicted = held_out_predictions(data, strength=100.0)
    three, four = data.three_button, data.four_button
    assert predicted.first_tap[three].sum(axis=1) == pytest.approx(1.0)
    assert predicted.four_button_tap[four].sum(axis=1) == pytest.approx(1.0)
    assert predicted.second_tap[four].sum(axis=1) == pytest.approx(1.0)
    assert np.isnan(predicted.first_tap[four]).all() and np.isnan(predicted.self_grade[four]).all()
    assert np.isnan(predicted.four_button_tap[three]).all()
    assert scores.counts["first tap (all)"].sum() == three.sum()
    assert scores.counts["four-button first tap (all)"].sum() == four.sum()
    assert scores.counts["second tap"].sum() == (four & (data.self_grade != NO_GRADE)).sum()
    for channel in ("first tap (all)", "four-button first tap (all)", "second tap", "match"):
        assert np.isfinite(scores.pooled_mean(channel)) and scores.pooled_mean(channel) < 0
    calibrations = channel_calibrations(predicted, data, np.ones(data.occasion_count, bool))
    for name in ('first tap "know"', 'four-button first tap "known"', 'second tap "Known"'):
        bins = calibrations[name].bins
        assert sum(b.count for b in bins) > 500
        populated = [b for b in bins if b.count >= 100]
        assert all(abs(b.observed_rate - b.mean_predicted) < 0.12 for b in populated)


def test_the_check_report_covers_both_scales(monkeypatch):
    """The whole report runs on answers of both scales and gives each scale its own rows."""
    from leveler.learner import model, model_checks
    from leveler.learner.check_report import format_report, run_checks

    for module in (model, model_checks):  # the strength search is not what is tested here
        monkeypatch.setattr(module, "choose_strength", lambda data, **_: (100.0, {}))
    source, observations = simulate(words=500, made_up=80, seed=2, four_button_share=0.5)
    report = format_report(run_checks(observations, source, bootstrap=2, log=lambda _: None))
    for expected in (
        "four-button first tap (all)",
        "second tap",
        '**four-button first tap "known", all answers**',
        '**second tap "Known", all answers**',
        '**first tap "know", all answers**',
        "| class | unknown | familiar | guess | known | known after unknown |",
    ):
        assert expected in report
