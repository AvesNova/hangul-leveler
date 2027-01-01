"""The repeat count and the repeat terms of the reading scale."""

import pickle

import numpy as np
import pytest

from leveler.learner.repeat_curve import (
    REPEAT_COUNT_CAP,
    REPEAT_WINDOW_EOJEOL,
    PlacedUnit,
    ReadingTerms,
    RepeatCurve,
    TextUnits,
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


def text(lemmas, length, read=()):
    units = tuple(
        PlacedUnit(lemma, index, index in read) for index, lemma in enumerate(lemmas) if lemma
    )
    return TextUnits(units, length)


def test_the_units_before_a_text_reach_back_to_the_last_unit_read_and_at_least_the_window():
    far = text(["먼"], WINDOW)  # its only unit lies WINDOW + 10 eojeol before the end
    near = text(["가", "나"], 10)
    # nothing was read: every unit ahead is one the reader meets first
    found = units_before([near, far])
    assert [(placed.unit, placed.eojeol) for placed in found] == [
        ("먼", -WINDOW - 10),
        ("가", -10),
        ("나", -9),
    ]
    # the far text was read: its unit is in the count of the text read, and too far back for k
    read_far = text(["먼"], WINDOW, read=[0])
    assert units_before([near, read_far]) == found[1:]
    # a read unit within the window still counts towards k, and so does one skipped before it
    half_read = text(["다", "라", "마"], 10, read=[1])
    found = units_before([near, half_read, read_far])
    assert [(placed.unit, placed.read) for placed in found] == [
        ("다", False),
        ("라", True),
        ("마", False),
        ("가", False),
        ("나", False),
    ]
    reaching = text(["닿"], WINDOW, read=[0])  # its unit is exactly WINDOW back
    assert [placed.eojeol for placed in units_before([reaching])] == [-WINDOW]


def test_no_text_further_back_than_the_last_one_read_is_asked_for():
    def texts():
        yield text(["가"], 10)
        yield text(["나"], WINDOW, read=[0])
        raise AssertionError("asked for more")

    assert [placed.unit for placed in units_before(texts())] == ["가"]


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
    curve = RepeatCurve(shift=0.8, lasting=0.3, decay=-0.2)
    np.testing.assert_allclose(
        outcome_probabilities(readouts, np.full(20, REPEAT_COUNT_CAP + 7), np.zeros(20), curve),
        outcome_probabilities(readouts, np.full(20, REPEAT_COUNT_CAP), np.zeros(20), curve),
    )
    assert not np.allclose(
        outcome_probabilities(readouts, np.full(20, REPEAT_COUNT_CAP - 1), np.zeros(20), curve),
        outcome_probabilities(readouts, np.full(20, REPEAT_COUNT_CAP), np.zeros(20), curve),
    )


def test_one_curve_moves_all_three_outcomes_along_the_one_scale():
    """A repeat that helps (shift > 0) lowers P(tap) and raises P(no tap); the three still sum
    to one."""
    readouts = terms(200, seed=2)
    curve = RepeatCurve(shift=0.8, lasting=0.3, decay=-0.2)
    first, repeated = (
        outcome_probabilities(readouts, np.full(200, count), np.zeros(200), curve)
        for count in (0, 3)
    )
    for outcomes in (first, repeated):
        np.testing.assert_allclose(outcomes.sum(axis=1), 1.0)
    assert (repeated[:, 0] < first[:, 0]).all()
    assert (repeated[:, 2] > first[:, 2]).all()


def test_the_lasting_credit_is_h_log_1_plus_u_on_the_no_tap_logit_and_has_no_cap():
    readouts = terms(1)
    certain = ReadingTerms(
        np.array([[1.0]]), readouts.strengths[:, :1], readouts.base, readouts.slope, np.ones(1)
    )
    curve = RepeatCurve(shift=0.8, lasting=0.3, decay=-0.2)

    def no_tap_logit(passed):
        no_tap = outcome_probabilities(certain, [2], [passed], curve)[0, 2]
        return np.log(no_tap / (1 - no_tap))

    for passed in (1, 30, 500):
        credit = no_tap_logit(passed) - no_tap_logit(0)
        assert credit == pytest.approx(0.3 * np.log(1 + passed))


def test_outcomes_need_both_counts_of_every_row():
    readouts, curve = terms(3), RepeatCurve(shift=0.8, lasting=0.3, decay=-0.2)
    with pytest.raises(TypeError):
        outcome_probabilities(readouts, [0, 0, 0], curve)
    with pytest.raises(ValueError, match="3 rows need as many repeat counts and lasting counts"):
        outcome_probabilities(readouts, [0, 0, 0], [0], curve)


def test_a_stored_fit_of_another_version_is_refused_when_it_is_read():
    curve = RepeatCurve(shift=0.8, lasting=0.3, decay=-0.2)
    assert pickle.loads(pickle.dumps(curve)) == curve
    del curve.__dict__["lasting"]  # as the curve was before the lasting credit
    with pytest.raises(ValueError, match="another version of the learner model"):
        pickle.loads(pickle.dumps(curve))
