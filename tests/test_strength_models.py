"""The shared strength model's objective and its tied repeat readouts."""

import numpy as np
import pytest
from scipy.optimize import approx_fprime

from leveler.learner import strength_models
from leveler.learner.event_replay import EMISSION_INDEX, EMISSIONS, READING_GROUPS
from leveler.learner.strength_models import StrengthModel


def evidence(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Random lexical features and counts, with reading outcomes at several appearances."""
    generator = np.random.default_rng(seed)
    lexical = np.column_stack((np.ones(40), generator.normal(size=40)))
    counts = generator.poisson(0.3, size=(40, len(EMISSIONS))).astype(float)
    # Reading outcomes that depend on the feature, so the readout slope is positive.
    for group in READING_GROUPS[:4]:
        for value, sign in (("tap", -1), ("no_tap", 1)):
            rate = np.exp(sign * lexical[:, 1])
            counts[:, EMISSION_INDEX[group, value]] += generator.poisson(rate)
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
