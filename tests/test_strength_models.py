"""The static strength model's objective, its ordered reading readout, its warm start and its
book offsets."""

import numpy as np
import pytest
from scipy.optimize import approx_fprime

from leveler.learner import strength_models
from leveler.learner.event_replay import (
    EMISSION_INDEX,
    EMISSIONS,
    FOUR_BUTTON_FIRST_GROUP,
    GROUPS,
    READING_GROUP,
    second_tap_group,
)
from leveler.learner.observations import FOUR_BUTTON_ANSWERS, SECOND_TAPS, THREE_BUTTON_ANSWERS
from leveler.learner.ordered_readout import READING_OUTCOMES, ordered_probabilities
from leveler.learner.strength_models import StrengthModel

THRESHOLDS = (-0.5, 0.7)  # planted c_low, c_high on the reading scale


def evidence(seed: int = 0, words: int = 40, book_shift: float = 0.0, scale: float = 1.0):
    """Random lexical features and (words, 3 slots, emissions) counts: quiz-like noise in slot 0
    and three-way reading outcomes in two books, drawn from an ordered readout of the feature
    with `THRESHOLDS`. Book 2 is easier to read by `book_shift` on the reading scale."""
    generator = np.random.default_rng(seed)
    lexical = np.column_stack((np.ones(words), generator.normal(size=words)))
    counts = np.zeros((words, 3, len(EMISSIONS)))
    counts[:, 0] = generator.poisson(0.3, size=(words, len(EMISSIONS)))
    reading = [EMISSION_INDEX[READING_GROUP, outcome] for outcome in READING_OUTCOMES]
    for slot, shift in ((1, 0.0), (2, book_shift)):
        scale_position = lexical[:, 1] + shift
        probabilities = ordered_probabilities(
            scale_position - THRESHOLDS[1], THRESHOLDS[1] - THRESHOLDS[0]
        )
        trials = generator.poisson(4 * scale, size=words)
        for word in range(words):
            counts[word, slot, reading] += generator.multinomial(trials[word], probabilities[word])
    return lexical, counts


def test_objective_gradient_matches_finite_differences(monkeypatch):
    captured = {}

    def capture(objective, initial, **_):
        captured["objective"], captured["initial"] = objective, initial
        raise StopIteration

    monkeypatch.setattr(strength_models, "minimize", capture)
    with pytest.raises(StopIteration):
        StrengthModel.fit(*evidence(), points=9)
    objective = captured["objective"]
    point = captured["initial"] + np.random.default_rng(1).normal(0, 0.3, captured["initial"].size)
    _, gradient = objective(point)
    numeric = approx_fprime(point, lambda parameters: objective(parameters)[0], 1e-6)
    np.testing.assert_allclose(gradient, numeric, rtol=1e-4, atol=1e-4)


def test_a_warm_start_reaches_the_same_fit():
    """A fit started from an earlier fit on part of the evidence (books moved to their new
    slots, a new book at 0) ends where a fit from scratch does."""
    lexical, counts = evidence(words=80)
    earlier = StrengthModel.fit(lexical, counts[:, :2], points=9)  # only book "a" so far
    cold = StrengthModel.fit(lexical, counts, points=9)
    start = earlier.parameters(("a", "b"), ("a",), lexical.shape[1])
    assert start[-2:].tolist() == [earlier.offsets[0], 0.0]
    warm = StrengthModel.fit(lexical, counts, points=9, initial=start)
    rows = len(lexical)
    warm_forecast, cold_forecast = (
        model.predict(lexical, counts, np.zeros(rows, int), np.full(rows, 2))
        for model in (warm, cold)
    )
    np.testing.assert_allclose(warm_forecast, cold_forecast, atol=2e-3)


def test_book_offsets_recover_a_difference_in_tap_rate():
    """Same words, same strengths: the book read with fewer taps gets the larger no-tap offset,
    by about the planted log-odds difference, and its forecasts have fewer taps."""
    lexical, counts = evidence(words=300, book_shift=1.0, scale=1.0)
    model = StrengthModel.fit(lexical, counts, points=9)
    assert model.offsets[1] - model.offsets[0] == pytest.approx(1.0, abs=0.35)
    rows = len(lexical)
    forecast = [
        model.predict(lexical, counts, np.zeros(rows, int), np.full(rows, s)) for s in (1, 2)
    ]
    assert forecast[1].mean() > forecast[0].mean()


def test_a_single_slot_has_no_offsets():
    lexical, counts = evidence()
    model = StrengthModel.fit(lexical, counts.sum(axis=1, keepdims=True), points=9)
    assert model.offsets.size == 0


def test_the_fitted_reading_readout_is_ordered_and_its_outcomes_sum_to_one():
    lexical, counts = evidence(words=400)
    model = StrengthModel.fit(lexical, counts, points=9)
    low, high = model.reading_thresholds
    assert low < high
    assert model.check_width == pytest.approx(high - low)
    # the planted thresholds are 1.2 apart on a scale the fit may stretch: the width is clear
    assert model.check_width > 0.3
    outcomes = model.reading_outcomes(lexical, counts, np.full(len(lexical), 1))
    np.testing.assert_allclose(outcomes.sum(axis=1), 1.0)
    assert (outcomes > 0).all()
    # the yes/no reading forecast is the no-tap column: the gloss stays closed
    no_tap = model.predict(lexical, counts, np.zeros(len(lexical), int), np.full(len(lexical), 1))
    np.testing.assert_allclose(no_tap, outcomes[:, 2])
    # the fit reproduces the share of each outcome in the evidence
    reading = [EMISSION_INDEX[READING_GROUP, outcome] for outcome in READING_OUTCOMES]
    observed = counts[:, 1:, reading].sum(axis=(0, 1))
    np.testing.assert_allclose(outcomes.mean(axis=0), observed / observed.sum(), atol=0.04)


def test_a_check_is_evidence_between_a_tap_and_no_tap():
    """Three words alike but for one more reading outcome: the one tapped is forecast to be
    read with a closed gloss least often, the one not tapped most often, the checked one
    between them; and the same order holds for not being looked up."""
    lexical, counts = evidence(words=400)
    model = StrengthModel.fit(lexical, counts, points=9)
    word = np.tile(lexical[:1], (3, 1))
    seen = np.zeros((3, 3, len(EMISSIONS)))
    for row, outcome in enumerate(READING_OUTCOMES):
        seen[row, 1, EMISSION_INDEX[READING_GROUP, outcome]] = 1
    tap, check, no_tap = model.reading_outcomes(word, seen, np.full(3, 1))
    assert tap[2] < check[2] < no_tap[2]  # P(no tap) next time
    assert tap[0] > check[0] > no_tap[0]  # P(tap) next time
    means = (model.reading_terms(word, seen).posterior * model.nodes).sum(axis=1)
    assert means[0] < means[1] < means[2]  # the posterior mean of the strength itself


FOUR_BUTTON_GROUPS = (FOUR_BUTTON_FIRST_GROUP, *map(second_tap_group, FOUR_BUTTON_ANSWERS))
FOUR_BUTTON_EMISSIONS = [
    EMISSION_INDEX[group, value] for group in FOUR_BUTTON_GROUPS for value in GROUPS[group]
]


def softmax_draw(generator, logits) -> int:
    probabilities = np.exp(logits - np.max(logits))
    return int(generator.choice(len(logits), p=probabilities / probabilities.sum()))


def both_scales_evidence(words: int = 1200, seed: int = 0):
    """Words with a planted strength (the feature plus unit noise). Every word has reading
    outcomes; half the words one answer on three buttons, the other half one on four with a
    second tap: each a softmax readout of the strength."""
    generator = np.random.default_rng(seed)
    lexical, counts = evidence(seed, words)
    counts[:, 0] = 0
    strength = lexical[:, 1] + generator.normal(size=words)
    for word, s in enumerate(strength):
        if word % 2:
            tap = THREE_BUTTON_ANSWERS[softmax_draw(generator, np.array([1.5 * s, 0.0, -1.5 * s]))]
            counts[word, 0, EMISSION_INDEX["first", tap]] += 1
            if tap == "know":
                match = generator.random() < 1 / (1 + np.exp(-(1.5 * s + 1)))
                counts[word, 0, EMISSION_INDEX["after_know", ("miss", "match")[int(match)]]] += 1
        else:
            logits = np.array([-1.5 * s, 0.0, 0.5 * s, 1.5 * s - 0.5])
            tap = FOUR_BUTTON_ANSWERS[softmax_draw(generator, logits)]
            counts[word, 0, EMISSION_INDEX[FOUR_BUTTON_FIRST_GROUP, tap]] += 1
            known = generator.random() < 1 / (1 + np.exp(-1.5 * s))
            counts[word, 0, EMISSION_INDEX[second_tap_group(tap), SECOND_TAPS[int(known)]]] += 1
    return lexical, counts


def test_without_four_button_answers_their_parameters_stay_at_zero():
    """A scale nobody has answered on has no likelihood term: its intercepts and slopes start at
    the ridge penalty's optimum, zero, and stay there, and its groups read out as uniform."""
    lexical, counts = evidence(words=200)
    counts[:, :, FOUR_BUTTON_EMISSIONS] = 0
    model = StrengthModel.fit(lexical, counts, points=9)
    assert (model.intercepts[FOUR_BUTTON_EMISSIONS] == 0).all()
    assert (model.slopes[FOUR_BUTTON_EMISSIONS] == 0).all()
    assert abs(model.slopes[EMISSION_INDEX[READING_GROUP, "no_tap"]]) > 0.1  # the rest is fitted


def test_four_button_answers_are_read_on_the_shared_strength():
    """Four-button taps get their own slopes, and a word answered only on four buttons moves
    the recall readout, which stays the three-button one (Know then Match)."""
    lexical, counts = both_scales_evidence()
    model = StrengthModel.fit(lexical, counts, points=9)
    first = {
        tap: model.slopes[EMISSION_INDEX[FOUR_BUTTON_FIRST_GROUP, tap]]
        for tap in FOUR_BUTTON_ANSWERS
    }
    assert first["unknown"] < -0.3 and first["familiar"] == 0 and first["known"] > 0.3
    assert first["guess"] >= 0
    assert model.slopes[EMISSION_INDEX[second_tap_group("known"), "known"]] > 0.3

    def seen(*emissions):
        """The evidence of one word answered once: these emissions and nothing else."""
        word = np.zeros((1, counts.shape[1], len(EMISSIONS)))
        for emission in emissions:
            word[0, 0, EMISSION_INDEX[emission]] = 1
        return word

    def recall(*emissions):
        return float(model.quiz_readout(lexical[:1], seen(*emissions)).recall[0])

    def no_tap(*emissions):
        return float(
            model.predict(lexical[:1], seen(*emissions), np.zeros(1, int), np.ones(1, int))[0]
        )

    pressed_known = (FOUR_BUTTON_FIRST_GROUP, "known")
    assert recall((FOUR_BUTTON_FIRST_GROUP, "unknown")) < recall() < recall(pressed_known)
    assert recall(pressed_known) < recall(pressed_known, ("second_after_known", "known"))
    assert recall(pressed_known, ("second_after_known", "unknown")) < recall(pressed_known)
    assert no_tap((FOUR_BUTTON_FIRST_GROUP, "unknown")) < no_tap() < no_tap(pressed_known)
