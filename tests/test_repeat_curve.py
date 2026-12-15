"""The repeat count and the repeat curve fitted on (present, occurrence) pairs."""

import numpy as np
import pytest
from scipy.optimize import approx_fprime

from leveler.learner import repeat_curve
from leveler.learner.repeat_curve import (
    REPEAT_WINDOW_EOJEOL,
    PlacedUnit,
    ReadingTerms,
    RepeatCurve,
    TextUnits,
    fit_repeat_curve,
    no_tap_probability,
    repeat_counts,
    units_before,
)

WINDOW = REPEAT_WINDOW_EOJEOL


def test_the_repeat_count_counts_uses_within_one_sections_length_before_the_occurrence():
    lemmas = ["학교", "집", "학교", "사람", "학교", "집"]
    # the text before (the first two) counts only; then the text's own uses in order
    assert repeat_counts(lemmas, [-5, -2, 0, 1, 3, 4], first=2) == [1, 0, 2, 1]
    assert repeat_counts(["학교"] * 3, [0, 1, 2]) == [0, 1, 2]  # no cap
    # a use exactly one section's length back counts, one eojeol further does not
    assert repeat_counts(["학교"] * 3, [0, 1, WINDOW + 1]) == [0, 1, 1]
    assert repeat_counts(["학교"] * 2, [0, WINDOW + 1]) == [0, 0]


def test_the_units_before_a_text_are_those_within_one_sections_length_of_its_start():
    def text(lemmas, length):
        return TextUnits(
            tuple(PlacedUnit(lemma, index) for index, lemma in enumerate(lemmas)), length
        )

    far = text(["먼"], WINDOW)  # its only unit lies WINDOW + 10 eojeol before the end
    near = text(["가", "나"], 10)
    found = units_before([far, near])
    assert [(placed.unit, placed.eojeol) for placed in found] == [("가", -10), ("나", -9)]
    # a text further back than one section's length is not looked at
    assert units_before([text(["먼"], 1), text([], WINDOW), near]) == found
    reaching = text(["닿"] + [""] * (WINDOW - 1), WINDOW)  # its first unit is exactly WINDOW back
    assert [placed.eojeol for placed in units_before([reaching])][0] == -WINDOW


def terms(rows: int, seed: int = 0) -> ReadingTerms:
    """Made-up static readouts: a 5-node posterior per row around a random strength."""
    generator = np.random.default_rng(seed)
    nodes = np.linspace(-2, 2, 5)
    centres = generator.normal(size=rows)
    posterior = np.exp(-0.5 * (nodes[None, :] - centres[:, None]) ** 2)
    posterior /= posterior.sum(axis=1, keepdims=True)
    return ReadingTerms(
        posterior,
        np.broadcast_to(nodes, (rows, 5)).copy(),
        generator.normal(1.0, 0.5, size=rows),
        np.full(rows, 0.8),
    )


def test_the_curve_gradient_matches_finite_differences(monkeypatch):
    captured = {}

    def capture(objective, initial, **_):
        captured["objective"] = objective
        raise StopIteration

    monkeypatch.setattr(repeat_curve, "minimize", capture)
    rows = 50
    counts = np.random.default_rng(2).integers(0, 6, size=rows)
    tapped = np.random.default_rng(3).random(rows) < 0.3
    with pytest.raises(StopIteration):
        fit_repeat_curve(terms(rows), counts, tapped)
    objective = captured["objective"]
    point = np.array([0.4, -0.3])
    _, gradient = objective(point)
    numeric = approx_fprime(point, lambda parameters: objective(parameters)[0], 1e-6)
    np.testing.assert_allclose(gradient, numeric, rtol=1e-4, atol=1e-4)


def test_the_curve_recovers_a_planted_shift_and_count_zero_is_the_static_readout():
    rows = 20000
    planted = RepeatCurve(shift=1.0, decay=-0.3)
    readouts = terms(rows, seed=1)
    counts = np.random.default_rng(4).integers(0, 8, size=rows)
    no_tap = no_tap_probability(readouts, counts, planted)
    tapped = np.random.default_rng(5).random(rows) > no_tap
    fitted = fit_repeat_curve(readouts, counts, tapped, RepeatCurve(0.5, 0.0))
    assert fitted.shift == pytest.approx(planted.shift, abs=0.2)
    assert fitted.decay == pytest.approx(planted.decay, abs=0.3)
    # at k = 0 every curve gives the static readout
    zero = np.zeros(rows)
    np.testing.assert_allclose(
        no_tap_probability(readouts, zero, fitted), no_tap_probability(readouts, zero, planted)
    )
