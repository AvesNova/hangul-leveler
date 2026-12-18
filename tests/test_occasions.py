"""Occasions, calibration bins and the transition table (synthetic data)."""

from dataclasses import replace

import numpy as np
import pytest

from leveler.learner.model_checks import (
    TransitionTable,
    calibrate,
    three_button_later_rows,
    wilson_interval,
)
from leveler.learner.observations import FOUR_BUTTON_SCALE
from leveler.learner.occasions import (
    FOUR_BUTTONS,
    KNOWN_TAP,
    MATCH_GRADE,
    NO_GRADE,
    SECOND_TAP_KNOWN,
    SECOND_TAP_UNKNOWN,
    THREE_BUTTONS,
    build_occasion_data,
    fittable_observations,
)
from occasion_simulation import make_source, observation, old_choice


def small_data():
    observations = [
        observation(0, "w0", "familiar", True),
        observation(1, "w0", "know", True, grade="match"),
        observation(2, "w1", "new", True, check=old_choice(3, True)),
        observation(3, "fake0", "new", False),
        observation(4, "fake1", "know", False),
    ]
    return build_occasion_data(observations, make_source(3))


def test_one_occasion_per_answer_line_with_its_readings():
    data = small_data()
    assert data.occasion_count == 5
    assert list(data.word_index) == [0, 0, 1, -1, -1]
    assert list(data.first_tap) == [1, 2, 0, 0, 2]  # the new answer is first tap 0
    assert list(data.self_grade) == [NO_GRADE, MATCH_GRADE, NO_GRADE, NO_GRADE, NO_GRADE]


def four(index, word, tap, real=True, second_tap=None):
    return observation(index, word, tap, real, grade=second_tap, scale=FOUR_BUTTON_SCALE)


def mixed_data():
    observations = [
        four(0, "w0", "guess"),
        four(1, "w0", "known", second_tap="unknown"),
        observation(2, "w1", "familiar", True),
        four(3, "w1", "familiar", second_tap="known"),
        four(4, "fake0", "unknown", real=False),
        observation(5, "w2", "new", True),
        observation(6, "w2", "know", True, grade="match"),
        four(7, "w3", "unknown"),
        observation(8, "w3", "familiar", True),
    ]
    return build_occasion_data(observations, make_source(4))


def test_an_occasion_keeps_its_scale_and_its_taps_are_indices_on_that_scale():
    data = mixed_data()
    three, four_buttons = THREE_BUTTONS, FOUR_BUTTONS
    assert list(data.scale) == [
        four_buttons, four_buttons, three, four_buttons, four_buttons, three, three,
        four_buttons, three,
    ]  # fmt: skip
    assert list(data.four_button) == [s == four_buttons for s in data.scale]
    assert (data.three_button == ~data.four_button).all()
    # unknown / familiar / guess / known are 0..3; new / familiar / know are 0..2
    assert list(data.first_tap) == [2, KNOWN_TAP, 1, 1, 0, 0, 2, 0, 1]
    assert list(data.self_grade) == [
        NO_GRADE, SECOND_TAP_UNKNOWN, NO_GRADE, SECOND_TAP_KNOWN, NO_GRADE, NO_GRADE,
        MATCH_GRADE, NO_GRADE, NO_GRADE,
    ]  # fmt: skip
    part = data.take_rows(np.array([1, 2]))
    assert list(part.scale) == [four_buttons, three] and list(part.first_tap) == [KNOWN_TAP, 1]
    sample = data.resample_words(np.random.default_rng(0))
    assert len(sample.scale) == sample.occasion_count


def test_a_four_button_second_tap_is_a_reveal_and_ends_what_the_fit_keeps():
    observations = [
        four(0, "w0", "guess"),
        four(1, "w0", "known", second_tap="known"),  # the first reveal: kept whole
        four(2, "w0", "known"),  # after the reveal: excluded
        observation(3, "w0", "know", True),  # and on either scale
    ]
    kept, excluded = fittable_observations(observations)
    assert [o.id for o in kept] == ["o0", "o1"] and excluded == 2


def test_the_transition_table_takes_pairs_answered_on_three_buttons_both_times():
    data = mixed_data()
    # w2 was answered twice on three buttons; w0 twice on four, w1 and w3 once on each
    assert list(three_button_later_rows(data)) == [6]


def test_units_keep_a_real_word_together_and_split_made_up_words():
    data = small_data()
    assert data.unit_index[0] == data.unit_index[1]
    assert len(set(data.unit_index[3:])) == 2
    part = data.take_rows(data.rows_of_units(np.array([data.unit_index[2]])))
    assert part.lemmas == ("w1",) and part.occasion_count == 1


def test_resampling_words_keeps_all_occasions_of_each_drawn_word():
    data = small_data()
    sample = data.resample_words(np.random.default_rng(0))
    assert len(sample.lemmas) == 2
    assert len(sample.made_up_rows) == 2
    for word in range(len(sample.lemmas)):
        assert (sample.word_index == word).sum() == (
            data.word_index == data.lemmas.index(sample.lemmas[word])
        ).sum()


def test_wilson_interval_and_calibration_bins():
    low, high = wilson_interval(50, 100)
    assert low == pytest.approx(0.404, abs=0.002) and high == pytest.approx(0.596, abs=0.002)
    predicted = np.array([0.05, 0.05, 0.2, 0.5, 0.8, 0.95, 1.0])
    observed = np.array([0, 0, 0, 1, 1, 1, 1])
    calibration = calibrate(predicted, observed)
    assert [b.count for b in calibration.bins] == [2, 1, 1, 1, 2]
    assert calibration.bins[4].observed_rate == 1.0
    assert 0 <= calibration.p_value <= 1


def test_transition_table_chi_square_is_zero_when_expected_equals_observed():
    observed = np.array([[10.0, 2, 1], [3, 5, 4], [1, 2, 20]])
    statistic, degrees, p_value = TransitionTable(observed, observed.copy()).chi_square()
    assert statistic == 0.0 and degrees == 6 and p_value == 1.0


def at(hour, item):
    return replace(item, time=f"2026-01-01T{hour:02d}:00:00+00:00")


def test_the_fit_keeps_a_word_up_to_and_including_its_first_reveal():
    observations = [
        observation(0, "w0", "familiar", True),
        observation(1, "w0", "know", True, grade="match"),  # the first reveal: kept whole
        observation(2, "w0", "know", True),  # after the reveal: excluded
        observation(
            3, "w0", "know", True, check=old_choice(3, True)
        ),  # old multiple choice record: excluded, though it reveals
        observation(
            4, "w1", "know", True, check=old_choice(3, True)
        ),  # first reveal by an old multiple choice record
        observation(5, "w1", "know", True, grade="match"),
        observation(6, "w2", "new", True),  # never revealed: all kept
        observation(7, "w2", "know", True),
        observation(8, "fake0", "new", False),  # made-up words have no meaning to show
        observation(9, "fake0", "new", False),
    ]
    kept, excluded = fittable_observations(observations)
    assert [o.id for o in kept] == ["o0", "o1", "o4", "o6", "o7", "o8", "o9"] and excluded == 3
    data = build_occasion_data(observations, make_source(3))
    assert data.occasion_count == 7 and data.excluded_count == 3
    assert list(data.is_later_answer[:2]) == [False, True]
    assert data.take_rows(np.arange(2)).excluded_count == 3  # subsets keep the count


def test_the_first_reveal_is_found_in_time_order_not_log_order():
    late_reveal = at(9, observation(0, "w0", "know", True, grade="match"))
    earlier_unrevealed = at(8, observation(1, "w0", "familiar", True))
    earliest_unrevealed = at(7, observation(2, "w0", "new", True))
    kept, excluded = fittable_observations([late_reveal, earlier_unrevealed, earliest_unrevealed])
    assert len(kept) == 3 and excluded == 0
    after = at(10, observation(3, "w0", "know", True))
    kept, excluded = fittable_observations([after, late_reveal, earlier_unrevealed])
    assert [o.id for o in kept] == ["o0", "o1"] and excluded == 1
