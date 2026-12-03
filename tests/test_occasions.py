"""Occasions, calibration bins and the transition table (synthetic data)."""

import numpy as np
import pytest

from leveler.learner.model_checks import TransitionTable, calibrate, wilson_interval
from leveler.learner.occasions import KNEW_GRADE, NO_CHECK, NO_GRADE, build_occasion_data
from occasion_simulation import choice, make_source, observation


def small_data():
    observations = [
        observation(0, "w0", "know", True, grade="knew"),
        observation(1, "w0", "unsure", True),
        observation(2, "w1", "looks_made_up", True, check=choice(3, True)),
        observation(3, "fake0", "dont_know", False),
        observation(4, "fake1", "know", False),
    ]
    return build_occasion_data(observations, make_source(3))


def test_one_occasion_per_answer_line_with_its_readings():
    data = small_data()
    assert data.occasion_count == 5
    assert list(data.word_index) == [0, 0, 1, -1, -1]
    assert list(data.first_tap) == [2, 1, 0, 0, 2]  # looks_made_up counts as don't know
    assert list(data.self_grade) == [KNEW_GRADE, NO_GRADE, NO_GRADE, NO_GRADE, NO_GRADE]
    assert list(data.check_version) == [NO_CHECK, NO_CHECK, 3, NO_CHECK, NO_CHECK]
    assert data.check_option_counts == {3: 5}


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
