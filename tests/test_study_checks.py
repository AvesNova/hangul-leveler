"""The running checks of the study blocks, on made-up logs with planted differences."""

from datetime import timedelta

import pytest

from leveler.app.study_report import checks_report
from leveler.study.checks import (
    MEETINGS_LOGGED,
    PageRead,
    meetings_of_chosen_words,
    recall_at_review,
    seconds_per_taught_word,
)
from leveler.study.checks import (
    tests_failed as failed_tests,
)
from study_lines import FAIL, NOW, PASS, StudyLog, due_card

DAY = timedelta(days=1)


def forecast(chance=0.4, seconds=50.0, ahead=()):
    return {"chance_known": chance, "seconds": seconds, "next_meetings": list(ahead)}


def test_the_share_of_tests_failed_against_the_forecast_best_and_random_apart():
    log = StudyLog()
    log.start()
    for number in range(10):
        answer = FAIL if number < 9 else PASS
        log.test(f"best {number}", answer, forecast=forecast(0.4), held=False)
    log.test("random", PASS, forecast=forecast(0.7), by_random_part=True)
    log.test("from the earlier log", FAIL)  # no forecast: not compared
    best, random = failed_tests(log.state, False), failed_tests(log.state, True)
    assert (best.count, best.happened, best.forecast) == (10, 0.9, pytest.approx(0.6))
    assert best.standard_error == pytest.approx(0.1)
    assert (random.count, random.happened, random.forecast) == (1, 0, pytest.approx(0.3))


def test_the_seconds_of_a_taught_word_in_its_first_week():
    log = StudyLog()
    log.start()
    for word, first in (("followed", NOW), ("too new", NOW + 4 * DAY)):
        log.answer(log.show(word, "teach", first, forecast=forecast(seconds=50)), FAIL, first, 20)
    for days, seconds in ((1, 7), (6.9, 5), (7.1, 100)):  # the last is after the week
        at = NOW + days * DAY
        log.answer(log.show("followed", "review", at), PASS, at, seconds)
    found = seconds_per_taught_word(log.state, NOW + 8 * DAY)
    assert (found.count, found.happened, found.forecast) == (1, 32, 50)


def test_the_meetings_of_a_chosen_word_in_the_pages_read_since():
    log = StudyLog()
    log.start()
    log.test("often", FAIL, forecast=forecast(ahead=[10, 90, 150, 900]), held=False)
    log.answer(log.show("often", "teach", forecast=forecast(ahead=[1, 2])), FAIL)  # counted once
    many = list(range(5, 5 + MEETINGS_LOGGED))
    log.test("everywhere", PASS, forecast=forecast(ahead=many))

    def page(days, words, book="book"):
        return PageRead(book, NOW + days * DAY, 100, words)

    pages = [
        page(-1, ("often",)),  # before the choice
        page(1, ("often", "x", "often")),
        page(2, ("often",)),
        page(3, ("often",), "another book"),
    ]
    found = meetings_of_chosen_words(log.state, pages)
    # "often": 3 expected in 200 eojeol, 3 came. "everywhere": its log ends within the first page
    assert (found.count, found.forecast, found.happened) == (1, 3, 3)
    assert meetings_of_chosen_words(log.state, pages[:1]).count == 0


@pytest.mark.parametrize(
    ("reviews", "passed", "flag"),
    [(40, 0.8, False), (40, 0.5, True), (40, 1.0, True), (10, 0, False)],
)
def test_the_recall_at_review_is_flagged_outside_its_range(reviews, passed, flag):
    log = StudyLog()
    log.start()
    for number in range(reviews):
        log.card(f"{number}", due_card(NOW))
        answer = PASS if number < passed * reviews else FAIL
        log.answer(log.show(f"{number}", "review"), answer, recall=0.8)
        later = NOW + timedelta(minutes=5)  # a repeat on the same day is no review
        log.answer(log.show(f"{number}", "review", later), FAIL, later)
    found = recall_at_review(log.state, log.steps, NOW + DAY)
    assert (found.reviews.count, found.outside_usual) == (reviews, flag)
    assert found.reviews.happened == pytest.approx(passed)
    assert found.reviews.forecast == pytest.approx(0.8)
    assert recall_at_review(log.state, log.steps, NOW + 8 * DAY).reviews.count == 0
    assert ("FLAG" in checks_report(log.state, log.steps, [], NOW + DAY)) == flag
