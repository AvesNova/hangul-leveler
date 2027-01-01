"""The value of a test, a teaching and a review, on small cases worked out by hand."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad

from leveler.scheduling.fsrs7 import Grade, initial_state, next_state, recall_curve, retrievability
from leveler.study.lookup_curve import LookupCurve, meetings_after_first_tap
from leveler.study.value import (
    ReviewForecast,
    discount,
    expected_lookups,
    expected_meetings,
    gain,
    value_of_teaching,
    value_of_test,
)

# An unknown word is looked up half the time at its first meeting, then a quarter, then a tenth.
LOOKUPS = np.array([0.0, 0.5, 0.75, 0.85, 0.85, 0.85])


def at_once(days):
    """Taught now, understood from now on."""
    return np.ones_like(days, dtype=float)


def after_a_week(days):
    return np.where(days >= 7, 1.0, 0.0)


def gain_of(*days, outside=0.0, rise=at_once):
    """The gain of one word met on these days, and outside at this rate; half-life 10 days."""
    meetings = expected_meetings(np.zeros(len(days), dtype=int), np.array(days), [outside])
    return float(gain(expected_lookups(meetings, LOOKUPS), rise, 10.0)[0])


def test_a_word_met_twice_next_week():
    # A day counts at the middle of its step, a quarter day here: 8.125 and 10.125. Half-life
    # 10 days: 2^-0.8125 = 0.569394 and 2^-1.0125 = 0.495686
    assert gain_of(8, 10) == pytest.approx(0.5 * 0.569394 + 0.25 * 0.495686, abs=1e-6)
    assert gain_of(10, 8) == gain_of(8, 10)  # the order of the rows does not matter
    # 3 in 10 known, a test of 4 s, a failed word costs 100 s
    value = value_of_test(np.array([0.3]), np.array([gain_of(8, 10)]), 4.0, 100.0)
    assert value.gain[0] == pytest.approx(0.7 * 0.408619, abs=1e-5)
    assert value.seconds[0] == pytest.approx(74.0)
    assert value.per_second[0] == pytest.approx(0.7 * 0.408619 / 74.0, abs=1e-7)


def test_a_word_never_met_has_no_gain():
    meetings = expected_meetings([0, 2], [1.0, 1.0], np.zeros(3))
    gains = gain(expected_lookups(meetings, LOOKUPS), at_once, 10.0)
    assert gains[1] == 0 and gains[0] == gains[2] > 0
    assert expected_meetings([], [], np.zeros(2)).sum() == 0


def test_a_later_meeting_counts_less_than_an_earlier_one():
    values = [gain_of(day) for day in (0, 1, 5, 30, 200)]
    assert values == sorted(values, reverse=True) and len(set(values)) == 5
    assert discount(np.array([0.0, 14.6, 29.2])) == pytest.approx([1.0, 0.5, 0.25])


def test_a_known_word_has_no_gain_from_a_test_or_from_teaching():
    known, met = np.array([1.0]), np.array([3.0])
    test, teaching = value_of_test(known, met, 5, 100), value_of_teaching(known, met, 100, 16)
    assert test.gain[0] == 0 and test.seconds[0] == 5  # the test alone
    assert teaching.gain[0] == 0 and teaching.seconds[0] == 16  # the card is passed
    unknown = value_of_teaching(np.array([0.0]), met, 100, 16)
    assert unknown.gain[0] == 3 and unknown.seconds[0] == 100
    # the less likely a word is known, the more its test is worth per second
    chances = np.linspace(0, 1, 11)
    assert (np.diff(value_of_test(chances, np.full(11, 3.0), 5, 100).per_second) < 0).all()
    with pytest.raises(ValueError, match="chance"):
        value_of_test(np.array([1.2]), met, 5, 100)


def test_more_meetings_after_the_others_never_lower_the_gain():
    for rise in (at_once, after_a_week):
        assert gain_of(1, 9, 12, rise=rise) >= gain_of(1, 9, rise=rise)
    # Known exception: a meeting before the word is learned uses up a high chance of a lookup,
    # so the meetings after it weigh less. 0.5 at day 9 alone; 0.25 when day 1 comes first.
    assert gain_of(9, rise=after_a_week) == pytest.approx(0.5 * 2**-0.9125)
    assert gain_of(1, 9, rise=after_a_week) == pytest.approx(0.25 * 2**-0.9125)


def test_meetings_in_the_book_and_outside_share_one_count():
    # two a day outside and one in the book in the second quarter day: the word's count goes
    # 0.5, 2, 2.5, 3 and stays on the flat end of the curve
    meetings = expected_meetings([0], [0.3], [2.0])
    assert meetings[0, :4] == pytest.approx([0.5, 1.5, 0.5, 0.5])
    lookups = expected_lookups(meetings, LOOKUPS)[0]
    assert lookups[:5] == pytest.approx([0.25, 0.5, 0.05, 0.05, 0.0])
    # the outside meetings of a word met in the book are worth less than those of one that is not
    assert gain_of(1, outside=0.2) < gain_of(1) + gain_of(outside=0.2)
    assert gain_of(1, outside=0.2) > gain_of(1)


def test_many_meetings_are_worth_no_more_than_the_whole_curve():
    assert 0.8 < gain_of(outside=50.0) < LOOKUPS[-1]


def test_a_steady_rate_on_a_flat_curve_is_the_integral_of_the_discount():
    # half-life H: the integral of 2^(-a/H) over all days is H / ln 2
    flat = np.arange(1000) * 0.5  # a lookup half the time at every meeting
    lookups = expected_lookups(expected_meetings([], [], [0.1]), flat)
    assert gain(lookups, at_once)[0] == pytest.approx(0.05 * 14.6 / math.log(2), rel=2e-3)


def test_meetings_that_cannot_be_dated_raise():
    for word, days in ((0, -1.0), (0, math.nan), (3, 1.0)):
        with pytest.raises(ValueError):
            expected_meetings([word], [days], [0.0])
    with pytest.raises(ValueError, match="outside"):
        expected_meetings([], [], [-1.0])


def test_a_card_due_today():
    """A card passed ten days ago: the review's rise is the mean recall after it minus the recall
    if it is skipped, and its cost weighs a pass and a failure by the recall now."""
    state = next_state(initial_state(Grade.GOOD), 3.0, Grade.GOOD)
    forecast = ReviewForecast.of(state, 10.0)
    recall = retrievability(state, 10.0)
    assert forecast.recall == recall and 0.5 < recall < 1
    passed = next_state(state, 10.0, Grade.GOOD)
    failed = next_state(next_state(state, 10.0, Grade.AGAIN), 5 / 1440, Grade.GOOD)
    by_hand = (
        recall * retrievability(passed, 6.0)
        + (1 - recall) * retrievability(failed, 6.0)
        - retrievability(state, 16.0)
    )
    assert forecast.rise(np.array([6.0]))[0] == pytest.approx(by_hand)
    assert forecast.seconds(8.0, 36.0) == pytest.approx(recall * 8 + (1 - recall) * 36)
    # met once, in six days, at a chance of a lookup of 0.5
    lookups = expected_lookups(expected_meetings([0], [6.0], [0.0]), LOOKUPS)[0]
    middle = 6.125
    assert gain(lookups, forecast.rise) == pytest.approx(
        0.5 * 2 ** (-middle / 14.6) * forecast.rise(np.array([middle]))[0]
    )
    # met at a steady rate on a flat curve: the integral
    steady = expected_lookups(expected_meetings([], [], [1.0]), np.arange(1000.0))[0]
    exact = quad(lambda a: 2 ** (-a / 14.6) * forecast.rise(np.array([a]))[0], 0, 365, limit=200)
    assert gain(steady, forecast.rise) == pytest.approx(exact[0], rel=0.01)


def test_the_recall_curve_is_retrievability_at_many_times():
    state = next_state(initial_state(Grade.AGAIN), 0.01, Grade.GOOD)
    days = np.array([-1.0, 0.0, 0.01, 1.0, 40.0, 4000.0])
    assert recall_curve(state, days) == pytest.approx([retrievability(state, d) for d in days])
    with pytest.raises(ValueError):
        recall_curve(state, np.array([math.nan]))


def test_the_lookup_curve_recovers_planted_numbers():
    generator = np.random.default_rng(1)
    counts = generator.integers(1, 30, 20_000)
    chance = 1 / (1 + np.exp(-1.0 + 1.5 * np.log(counts)))
    outcomes = generator.random(len(counts)) < chance
    curve = LookupCurve.fit(list(zip(counts.tolist(), outcomes.tolist(), strict=True)))
    assert curve.level == pytest.approx(1.0, abs=0.1)
    assert curve.slope == pytest.approx(-1.5, abs=0.07)
    first_two = curve.cumulative()[:3]
    assert first_two[0] == 0 and first_two[1] == pytest.approx(1 / (1 + math.exp(-curve.level)))
    assert LookupCurve.fit([]).cumulative()[2] == 1.0  # no meetings: one half at each


def test_the_meetings_after_a_words_first_tap():
    def text(*outcomes):
        return [
            SimpleNamespace(unit=SimpleNamespace(word=word), outcome=outcome)
            for word, outcome in outcomes
        ]

    first = text(
        ("a", "no_tap"),  # before the word's first tap: says nothing of an unknown word
        ("a", "tap"),
        ("b", "check"),  # no tap: b was never looked up
        ("a", "no_tap"),  # k = 1
        ("a", "glossed"),  # its meaning was on the page: no meeting
        ("b", "no_tap"),
        ("a", "check"),  # k = 2, no lookup
        ("a", "tap"),  # k = 3, looked up again
        ("own:first:민지", "tap"),  # a name of the book: never taught
        ("own:first:민지", "no_tap"),
    )
    second = text(("a", "no_tap"), ("a", "tap"), ("a", "tap"))  # each book counts for itself
    found = meetings_after_first_tap({"first": first, "second": second})
    assert found == [(1, False), (2, False), (3, True), (1, True)]
