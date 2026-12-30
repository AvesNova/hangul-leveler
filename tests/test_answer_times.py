"""Seconds of tests, teaching and reviews, and the course of a taught word, from a few answers."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from leveler.scheduling.card_memory import CardMemory
from leveler.scheduling.fsrs7 import Grade, initial_state, retrievability
from leveler.study.answer_times import (
    FIRST_GUESS,
    GUESS_WEIGHT,
    GUESSED_FIRST_WEEK_SECONDS,
    TeachingCourse,
    TimedAnswer,
    expected_seconds,
    timed_answers,
)
from leveler.study.chance_known import days_since_review
from leveler.study.state import StudyState
from study_lines import FAIL, NOW, PASS, StudyLog

START = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
STATE = initial_state(Grade.GOOD)


def answer(word, day, seconds, passed):
    at = START + timedelta(days=day)
    state = None if passed is None else STATE
    return TimedAnswer(word, at, at.date(), seconds, passed, state)


ANSWERS = [
    answer("failed", 0, 20, False),
    answer("failed", 0.01, 10, True),
    answer("known", 0, 6, True),
    answer("tested", 0, 3, None),
    answer("left open", 0, 4000, None),  # counts 60 s
    answer("failed", 2, 12, False),
    answer("failed", 2.01, 8, True),
    answer("failed", 6, 5, True),
    answer("failed", 9, 7, True),  # after its first week
    answer("late", 9, 50, False),  # not followed for a week
]


def mixed(values, guess):
    return (sum(values) + GUESS_WEIGHT * guess) / (len(values) + GUESS_WEIGHT)


def test_each_cost_by_hand():
    seconds = expected_seconds(sorted(ANSWERS, key=lambda a: a.at))
    assert seconds.test == pytest.approx(mixed([3, 60], FIRST_GUESS.test))
    # the first week of the one word that failed first and was followed for a week
    learning = mixed([20, 10, 12, 8, 5], FIRST_GUESS.learning_showing)
    assert seconds.learning_showing == pytest.approx(learning)
    # every card showing, the late word's too
    showings = [20, 10, 6, 12, 8, 5, 7, 50]
    assert seconds.card_showing == pytest.approx(mixed(showings, FIRST_GUESS.card_showing))
    # reviews by day after the first: day 2 failed first (12 + 8), days 6 and 9 passed
    assert seconds.review_failed == pytest.approx(mixed([20], FIRST_GUESS.review_failed))
    assert seconds.review_passed == pytest.approx(mixed([5, 7], FIRST_GUESS.review_passed))
    assert expected_seconds([]) == FIRST_GUESS


def test_the_course_of_a_taught_word():
    course = TeachingCourse.from_answers(sorted(ANSWERS, key=lambda a: a.at))
    guess = GUESS_WEIGHT * GUESSED_FIRST_WEEK_SECONDS
    # after day 2 the word had 20 + 10 + 12 + 8 of its 55 seconds
    by_hand = (50 + guess * (1 / 3 + 2 / 3 * 3 / 7)) / (55 + guess)
    assert course.share_done(np.array([3.0]))[0] == pytest.approx(by_hand)
    days = np.linspace(0, 7, 50)
    assert (np.diff(course.share_done(days)) >= 0).all()
    assert course.share_done(np.array([7.0, 100.0])) == pytest.approx([1.0, 1.0])
    # a week after the first week: the word's last answer in it was on day 6
    recall = (GUESS_WEIGHT * retrievability(STATE, 7.0) + retrievability(STATE, 8.0)) / (
        GUESS_WEIGHT + 1
    )
    assert course.rise(np.array([14.0]))[0] == pytest.approx(recall)
    assert (np.diff(course.rise(np.linspace(8, 300, 50))) < 0).all()  # forgotten slowly
    unseen = TeachingCourse.from_answers([])
    assert unseen.share_done(np.array([0.0, 7.0])) == pytest.approx([1 / 3, 1.0])


def test_an_empty_log_gives_no_answers():
    assert timed_answers(StudyState(), {}) == []


def memory(grade, at=NOW):
    return CardMemory(initial_state(grade), at, 1.0, 1.0, at + timedelta(days=1))


def small_log() -> StudyLog:
    """A failed card corrected to Good, then passed; a card failed and then closed by a repair; and
    a test."""
    log = StudyLog()
    log.start()
    minute = timedelta(minutes=1)
    corrected = log.show("corrected", "teach")
    log.answer(corrected, FAIL, NOW, 20, memory(Grade.GOOD))  # the memory as corrected
    log.write(
        "answer_correction", NOW + minute, item=corrected, word="corrected", correction="c0",
        answer=PASS, self_grade=PASS, grade="GOOD", dropped=False,
    )  # fmt: skip
    log.answer(log.show("closed", "teach"), FAIL, NOW + 2 * minute, 30, memory(Grade.AGAIN))
    log.answer(log.show("tested"), PASS, NOW + 3 * minute, 4)
    log.answer(log.show("corrected", "review"), PASS, NOW + 4 * minute, 6, memory(Grade.HARD))
    log.write(
        "card_repair", NOW + 5 * minute, word="closed", word_after="closed", gloss="g",
        closed=True, answers_left_out=[],
    )  # fmt: skip
    return log


def test_a_corrected_card_counts_with_the_grade_of_the_correction():
    log = small_log()
    answers = timed_answers(log.state, log.steps)
    assert [(a.word, a.card_passed, a.seconds) for a in answers] == [
        ("corrected", True, 20),
        ("closed", False, 30),
        ("tested", None, 4),
        ("corrected", True, 6),
    ]
    assert [a.state for a in answers] == [
        initial_state(Grade.GOOD),
        initial_state(Grade.AGAIN),
        None,
        initial_state(Grade.HARD),
    ]
    # the log cut before the correction: failed, as it was then
    (failed,) = timed_answers(StudyState.from_lines(log.lines[:3]), log.steps)
    assert not failed.card_passed


def test_an_answer_that_a_repair_left_out_costs_nothing_and_is_no_answer_of_the_card():
    log = small_log()
    first, second = log.state.cards["corrected"].answers
    log.write(
        "card_repair", NOW + timedelta(hours=1), word="corrected", word_after="corrected",
        gloss="g", closed=False, answers_left_out=[first.id],
    )  # fmt: skip
    assert log.state.cards["corrected"].answers == [second]
    answers = timed_answers(log.state, log.steps)
    assert [a.word for a in answers] == ["closed", "tested", "corrected"]


def test_a_review_later_than_the_moment_asked_raises():
    kept = memory(Grade.GOOD, START)
    assert days_since_review(kept, START + timedelta(days=3)) == 3
    assert days_since_review(kept, START - timedelta(seconds=30)) == 0  # a phone's clock ahead
    with pytest.raises(ValueError, match="later than the moment"):
        days_since_review(kept, START - timedelta(hours=1))
