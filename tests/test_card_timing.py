"""FSRS times every showing of a started card, in a block and between days, and the forecast of the
coming days follows the same schedule."""

from dataclasses import replace
from datetime import timedelta

import numpy as np
import pytest

from leveler.scheduling.card_memory import scheduled
from leveler.scheduling.fsrs7 import (
    Grade,
    initial_state,
    interval_for_retention,
    next_state,
    retrievability,
)
from leveler.scheduling.knowledge_start import KnowledgeStart
from leveler.study.answer_times import FIRST_GUESS
from leveler.study.card_timing import (
    _COURSES,
    MOST_SHOWINGS_A_DAY,
    CourseStart,
    moment_in_block,
    showings_ahead,
)
from leveler.study.recall_correction import RecallCorrection
from leveler.study.review_load import (
    NewCardForecast,
    first_week,
    review_seconds_ahead,
    with_overflow,
)
from study_lines import FAIL, NO_CORRECTION, NOW, PASS, PLAIN_START, ZONE, StudyLog, due_card

MINUTE = timedelta(minutes=1)
DAY_END = NOW + timedelta(hours=18)
FAILED = initial_state(Grade.AGAIN)


def moment(memory, left=10, closed=False, now=NOW):
    return moment_in_block(memory, now, now + left * MINUTE, DAY_END, 0.8, closed)


def test_a_failed_card_comes_back_when_fsrs_says_and_not_before():
    memory = scheduled(FAILED, NOW, 0.8, 0.5)
    assert 0.3 < memory.interval_days * 1440 < 1  # FSRS-7: within the minute
    now = moment(memory)
    assert (now.at, now.closing) == (memory.due, False)
    assert retrievability(FAILED, memory.interval_days) == pytest.approx(0.8, abs=1e-3)
    late = NOW + 3 * MINUTE
    assert moment(memory, now=late).at == late  # due: at once


def test_a_moment_after_the_end_goes_to_the_closer_of_the_end_and_tomorrow():
    # failed three times, then passed: FSRS wants it in 7 minutes, tomorrow it is at a half
    state = FAILED
    for grade in (Grade.AGAIN, Grade.AGAIN, Grade.GOOD):
        state = next_state(state, 1 / 1440, grade)
    memory = scheduled(state, NOW, 0.8, 0.5)
    assert 5 < memory.interval_days * 1440 < 10
    assert moment(memory, left=12).at == memory.due
    at_the_end = moment(memory, left=4)
    assert (at_the_end.at, at_the_end.closing) == (NOW + 4 * MINUTE, True)
    assert moment(memory, left=4, closed=True) is None  # once a block
    # failed once, then passed: half a day, and tomorrow is closer to 0.8 than now
    learned = scheduled(next_state(FAILED, 1 / 1440, Grade.GOOD), NOW, 0.8, 0.5)
    assert 0.2 < learned.interval_days < 0.6
    assert moment(learned) is None


def test_a_long_interval_is_shown_on_its_fuzzed_day_whatever_the_recall():
    assert moment(due_card(DAY_END - MINUTE)).at == NOW
    assert moment(due_card(DAY_END + MINUTE)) is None
    # fuzz put it a day early: the recall is above 0.8, and it is shown
    early = scheduled(initial_state(Grade.GOOD), NOW - timedelta(days=30), 0.8, 0.0)
    assert moment(early, now=early.due + MINUTE) is not None


def drawn_by_hand(state, elapsed, generator, days=21):
    """The showings of one course on each day, by the scalar functions and without any cut.
    `elapsed` None: the state was left by an answer just now."""
    showings, day, closed = np.zeros(days + 1), 0, False
    while True:
        if elapsed is not None:
            showings[day] += 1
            passed = generator.random() < retrievability(state, elapsed)
            state = next_state(state, elapsed, Grade.GOOD if passed else Grade.AGAIN)
        interval = interval_for_retention(state, 0.8)
        now_off = abs(retrievability(state, 7.5 / 1440) - 0.8)
        next_off = abs(retrievability(state, 1.0) - 0.8)
        if interval <= 7.5 / 1440:
            elapsed = max(interval, 1 / 1440)
        elif interval < 2.5 and not closed and now_off < next_off:
            elapsed, closed = 7.5 / 1440, True
        else:
            day += max(1, round(interval))
            elapsed, closed = max(interval, 1.0), False
        if day > days:
            return showings


@pytest.mark.parametrize(
    ("grade", "elapsed"), [(Grade.AGAIN, None), (Grade.GOOD, 1.0), (Grade.GOOD, 40.0)]
)
def test_the_coming_showings_are_those_of_courses_drawn_by_hand(grade, elapsed):
    state, generator = initial_state(grade), np.random.default_rng(2)
    courses = np.array([drawn_by_hand(state, elapsed, generator) for _ in range(3000)])
    expected, error = courses.mean(axis=0), courses.std(axis=0) / np.sqrt(3000)
    course = showings_ahead([CourseStart(state, elapsed)], 21, 0.8, NO_CORRECTION, 8000)[0]
    assert course.sum() == pytest.approx(expected.sum(), rel=0.03)
    assert (np.abs(course - expected) < 4.5 * error + 0.01).all()  # each day


def test_a_course_is_the_same_whichever_are_asked_with_it():
    starts = [CourseStart(initial_state(Grade.GOOD), 5.0 + number) for number in range(4)]
    together = showings_ahead(starts, 20, 0.8, NO_CORRECTION)
    for start, course in zip(starts, together, strict=True):
        _COURSES.clear()
        assert showings_ahead([start], 20, 0.8, NO_CORRECTION)[0].tolist() == course.tolist()


def test_a_reader_who_recalls_less_than_forecast_is_shown_more():
    start = CourseStart(FAILED, None, first_day=True, repeat=True)
    plain, worse_at_first, worse_later = (
        showings_ahead([start], 21, 0.8, RecallCorrection(shifts), 2000)[0]
        for shifts in ((0.0, 0.0, 0.0), (-0.5, 0.0, 0.0), (0.0, 0.0, -0.5))
    )
    assert worse_at_first[0] > 1.2 * plain[0]
    assert worse_later[0] == pytest.approx(plain[0], rel=0.05)
    assert worse_later[1:].sum() > 1.1 * plain[1:].sum()


def test_the_correction_is_what_the_answers_say_and_none_without_answers():
    assert RecallCorrection.from_cards([], {}) == NO_CORRECTION
    log, generator = StudyLog(), np.random.default_rng(1)
    log.start(at=NOW - timedelta(days=40))
    state = initial_state(Grade.GOOD)
    for number in range(400):  # each card: its first answer, and one review ten days later
        first = NOW - timedelta(days=30)
        log.answer(log.show(f"word {number}", "teach", first), PASS, first)
        recall = retrievability(state, 10.0)
        odds = recall / (1 - recall) * np.exp(-0.6)
        passed = generator.random() < odds / (1 + odds)
        item = log.show(f"word {number}", "review")
        log.answer(item, PASS if passed else FAIL, recall=recall)
    correction = RecallCorrection.from_cards(log.state.cards.values(), log.steps)
    first_day, later, new_day = correction.shifts
    assert (first_day, later) == (0.0, 0.0) and new_day == pytest.approx(-0.6, abs=0.25)


def test_every_course_ends_even_for_a_card_that_only_fails():
    state = FAILED
    for _ in range(12):
        state = next_state(state, 1 / 1440, Grade.AGAIN)
    answered, overdue = showings_ahead(
        [CourseStart(state, None), CourseStart(state, 400.0)], 21, 0.8, NO_CORRECTION, 4000
    )
    assert np.isfinite(answered).all() and 1 < answered[0] < 20
    assert overdue[0] > answered[0]
    # a reader who fails everything: a day has no more showings than a block has time for
    never = RecallCorrection((-20.0, -20.0, -20.0))
    failing = showings_ahead([CourseStart(FAILED, None)], 21, 0.8, never)[0]
    assert failing.max() == pytest.approx(MOST_SHOWINGS_A_DAY)


def coming_seconds(log):
    cards = log.state.cards.values()
    return review_seconds_ahead(cards, log.schedule, NOW, ZONE, 7.0, 21, 0.8, NO_CORRECTION)


def test_the_seconds_of_the_coming_days_begin_on_the_day_a_card_is_due():
    log = StudyLog()
    log.card("in five days", due_card(NOW + timedelta(days=5)))
    log.card("far off", due_card(NOW + timedelta(days=60), days=90.0))
    seconds = coming_seconds(log)
    start = CourseStart(initial_state(Grade.GOOD), 10.0)
    course = showings_ahead([start], 21, 0.8, NO_CORRECTION)[0]
    assert seconds[:4].tolist() == [0, 0, 0, 0]
    assert seconds[4:] == pytest.approx(7.0 * course[: 21 - 4])
    # one due today is reviewed today, and only what follows is counted
    log.card("today", due_card(NOW))
    more = coming_seconds(log)
    assert more - seconds == pytest.approx(7.0 * course[1:])


def test_a_new_card_counts_its_days_of_learning_as_fsrs_will_show_them():
    costs = replace(FIRST_GUESS, card_showing=6.0, learning_showing=9.0)
    forecast = NewCardForecast.of(PLAIN_START, costs, 21, 0.8, NO_CORRECTION)
    seconds = forecast.seconds(np.full(3, 0.5), np.array([0.0, 1.0, 0.25]))
    for row, grade in ((0, Grade.AGAIN), (1, Grade.GOOD)):
        start = CourseStart(initial_state(grade), None, first_day=True, repeat=True)
        showings = showings_ahead([start], 21, 0.8, NO_CORRECTION, 20_000)[0]
        showings = showings + (np.arange(22) == 0)
        week, later = 9.0 * showings[:7].sum(), 6.0 * showings[7:].sum()
        assert seconds[row][:7].sum() == pytest.approx(week, rel=0.03)
        assert seconds[row][7:].sum() == pytest.approx(later, rel=0.06)
    assert seconds[2] == pytest.approx(0.75 * seconds[0] + 0.25 * seconds[1])
    assert first_week(seconds)[0] > first_week(seconds)[1]
    # between the forecasts that were followed: as if followed itself
    sloped = KnowledgeStart(0.0, 0.5, 0.0, 0.5)
    for chance in (0.1, 0.4, 0.78):
        start = CourseStart(sloped.first_state(Grade.AGAIN, chance), None, first_day=True)
        followed = 1 + showings_ahead([start], 21, 0.8, NO_CORRECTION, 20_000)[0][:7].sum()
        forecast = NewCardForecast.of(sloped, costs, 21, 0.8, NO_CORRECTION)
        week = first_week(forecast.after(False, np.array([chance])))[0]
        assert week == pytest.approx(9.0 * followed, rel=0.03)


def test_what_does_not_fit_on_a_day_moves_to_the_next():
    ahead = np.array([50.0, 90.0, 20.0, 20.0])
    assert with_overflow(ahead, 0, 100).tolist() == [50, 90, 20, 20]
    assert with_overflow(ahead, 70, 100).tolist() == [120, 110, 30, 20]
    assert with_overflow(ahead, -5, 100).tolist() == [50, 90, 20, 20]
