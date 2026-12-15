"""The static strength model's objective, its warm start and its book offsets."""

import numpy as np
import pytest
from scipy.optimize import approx_fprime

from leveler.learner import strength_models
from leveler.learner.event_replay import EMISSION_INDEX, EMISSIONS, READING_GROUP
from leveler.learner.strength_models import StrengthModel


def evidence(seed: int = 0, words: int = 40, book_shift: float = 0.0, scale: float = 1.0):
    """Random lexical features and (words, 3 slots, emissions) counts: quiz-like noise in slot 0
    and reading outcomes in two books. Book 2 is easier to read by `book_shift` on the no-tap
    log-odds."""
    generator = np.random.default_rng(seed)
    lexical = np.column_stack((np.ones(words), generator.normal(size=words)))
    counts = np.zeros((words, 3, len(EMISSIONS)))
    counts[:, 0] = generator.poisson(0.3, size=(words, len(EMISSIONS)))
    # Reading outcomes that depend on the feature, so the readout slope is positive.
    for slot, shift in ((1, 0.0), (2, book_shift)):
        no_tap = 1 / (1 + np.exp(-(lexical[:, 1] + shift)))
        trials = generator.poisson(4 * scale, size=words)
        kept = generator.binomial(trials, no_tap)
        counts[:, slot, EMISSION_INDEX[READING_GROUP, "no_tap"]] += kept
        counts[:, slot, EMISSION_INDEX[READING_GROUP, "tap"]] += trials - kept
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
