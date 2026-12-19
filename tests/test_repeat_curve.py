"""The repeat count and the repeat terms of the reading scale."""

import numpy as np

from leveler.learner.repeat_curve import (
    REPEAT_COUNT_CAP,
    REPEAT_WINDOW_EOJEOL,
    PlacedUnit,
    ReadingTerms,
    RepeatCurve,
    TextUnits,
    no_tap_probability,
    outcome_probabilities,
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
        np.full(rows, 0.9),
    )


def test_counts_above_the_cap_read_as_the_cap():
    readouts = terms(20, seed=1)
    curve = RepeatCurve(shift=0.8, decay=-0.2)
    np.testing.assert_allclose(
        outcome_probabilities(readouts, np.full(20, REPEAT_COUNT_CAP + 7), curve),
        outcome_probabilities(readouts, np.full(20, REPEAT_COUNT_CAP), curve),
    )
    assert not np.allclose(
        outcome_probabilities(readouts, np.full(20, REPEAT_COUNT_CAP - 1), curve),
        outcome_probabilities(readouts, np.full(20, REPEAT_COUNT_CAP), curve),
    )


def test_one_curve_moves_all_three_outcomes_along_the_one_scale():
    """A repeat that helps (shift > 0) lowers P(tap) and raises P(no tap); the three still sum
    to one, and the gloss-opening chance the budget counts is 1 - P(no tap) = P(tap) +
    P(check)."""
    readouts = terms(200, seed=2)
    curve = RepeatCurve(shift=0.8, decay=-0.2)
    first, repeated = (
        outcome_probabilities(readouts, np.full(200, count), curve) for count in (0, 3)
    )
    for outcomes in (first, repeated):
        np.testing.assert_allclose(outcomes.sum(axis=1), 1.0)
    assert (repeated[:, 0] < first[:, 0]).all()
    assert (repeated[:, 2] > first[:, 2]).all()
    np.testing.assert_allclose(
        1 - no_tap_probability(readouts, np.full(200, 3), curve), repeated[:, :2].sum(axis=1)
    )
