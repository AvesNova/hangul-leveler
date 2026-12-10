"""The shared strength model's objective, its tied repeat readouts and its book offsets."""

import numpy as np
import pytest
from scipy.optimize import approx_fprime

from leveler.learner import strength_models
from leveler.learner.event_replay import EMISSION_INDEX, EMISSIONS, READING_GROUPS
from leveler.learner.strength_models import StrengthModel


def evidence(seed: int = 0, words: int = 40, book_shift: float = 0.0, scale: float = 1.0):
    """Random lexical features and (words, 3 slots, emissions) counts: quiz-like noise in slot 0
    and reading outcomes at several appearances in two books. Book 2 is easier to read by
    `book_shift` on the no-tap log-odds."""
    generator = np.random.default_rng(seed)
    lexical = np.column_stack((np.ones(words), generator.normal(size=words)))
    counts = np.zeros((words, 3, len(EMISSIONS)))
    counts[:, 0] = generator.poisson(0.3, size=(words, len(EMISSIONS)))
    # Reading outcomes that depend on the feature, so the readout slope is positive.
    for slot, shift in ((1, 0.0), (2, book_shift)):
        no_tap = 1 / (1 + np.exp(-(lexical[:, 1] + shift)))
        for group in READING_GROUPS[:4]:
            trials = generator.poisson(scale, size=words)
            kept = generator.binomial(trials, no_tap)
            counts[:, slot, EMISSION_INDEX[group, "no_tap"]] += kept
            counts[:, slot, EMISSION_INDEX[group, "tap"]] += trials - kept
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


def test_repeat_readouts_follow_the_first_through_the_curve():
    model = StrengthModel.fit(*evidence(), points=9)
    first_tap, first_no_tap = (
        EMISSION_INDEX[READING_GROUPS[0], value] for value in ("tap", "no_tap")
    )
    later = READING_GROUPS[1:4]  # appearances 2, 3 and 4
    for group in READING_GROUPS[1:]:
        assert model.intercepts[EMISSION_INDEX[group, "tap"]] == model.intercepts[first_tap]
    # the no-tap intercept moves like log k, and the slope scales like k ** decay
    shifts = [
        model.intercepts[EMISSION_INDEX[g, "no_tap"]] - model.intercepts[first_no_tap]
        for g in later
    ]
    np.testing.assert_allclose(np.array(shifts) / shifts[0], np.log([2, 3, 4]) / np.log(2))
    ratios = np.log(
        [model.slopes[EMISSION_INDEX[g, "no_tap"]] / model.slopes[first_no_tap] for g in later]
    )
    np.testing.assert_allclose(ratios / ratios[0], np.log([2, 3, 4]) / np.log(2))
    assert (model.slopes[[EMISSION_INDEX[g, "no_tap"] for g in READING_GROUPS]] >= 0).all()


def test_book_offsets_recover_a_difference_in_tap_rate():
    """Same words, same strengths: the book read with fewer taps gets the larger no-tap offset,
    by about the planted log-odds difference, and its forecasts have fewer taps."""
    lexical, counts = evidence(words=300, book_shift=1.0, scale=4.0)
    model = StrengthModel.fit(lexical, counts, points=9)
    assert model.offsets[1] - model.offsets[0] == pytest.approx(1.0, abs=0.35)
    rows = len(lexical)
    forecast = [
        model.predict(lexical, counts, np.zeros(rows, int), np.zeros(rows, int), np.full(rows, s))
        for s in (1, 2)
    ]
    assert forecast[1].mean() > forecast[0].mean()


def test_a_single_slot_has_no_offsets():
    lexical, counts = evidence()
    model = StrengthModel.fit(lexical, counts.sum(axis=1, keepdims=True), points=9)
    assert model.offsets.size == 0
