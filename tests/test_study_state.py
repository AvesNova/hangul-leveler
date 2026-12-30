"""What the study log says of each word: pool, rest, held back, card, dropped."""

from datetime import timedelta

import pytest

from leveler.scheduling.fsrs7 import Grade
from leveler.study.settings import StudySettings
from leveler.study.state import StudyState, count_lapses
from study_lines import FAIL, NOW, PASS, StudyLog, due_card

DAY = timedelta(days=1)
SETTINGS = StudySettings()


@pytest.fixture
def log() -> StudyLog:
    log = StudyLog()
    log.start()
    return log


def standing(log, word, after=0.0):
    return log.state.standing(word, NOW + after * DAY, SETTINGS).kind


def test_a_failed_word_waits_in_the_pool_until_it_has_a_card(log):
    assert standing(log, "word") == "new"
    log.test("word", FAIL, held=False)
    assert standing(log, "word") == "pool" and standing(log, "word", 400) == "pool"
    log.answer(log.show("word", "teach"), FAIL)
    assert standing(log, "word") == "card"


def test_a_passed_word_rests_and_can_then_be_tested_again(log):
    log.test("word", PASS, held=True)  # the coin of a passed test means nothing
    assert standing(log, "word", 20.9) == "resting"
    assert standing(log, "word", 21.1) == "new"
    short = StudySettings(rest_after_pass_days=3)
    assert log.state.standing("word", NOW + 4 * DAY, short).kind == "new"


@pytest.mark.parametrize(("answer", "then"), [(FAIL, "pool"), (PASS, "resting")])
def test_a_held_back_word_is_tested_again_after_its_time_and_released(log, answer, then):
    log.test("word", FAIL, held=True)
    assert standing(log, "word", 20.9) == "held_back"
    assert standing(log, "word", 21.1) == "test_again"
    log.test("word", answer, at=NOW + 22 * DAY)
    assert standing(log, "word", 22.1) == then


def test_a_random_test_does_not_release_a_held_back_word_early(log):
    log.test("word", FAIL, held=True)
    log.test("word", FAIL, at=NOW + 5 * DAY, by_random_part=True)
    assert standing(log, "word", 6) == "held_back"


def test_a_word_with_a_memory_waits_to_be_taught_unless_it_rests_or_is_held_back(log):
    def standing(word, after):
        return log.state.standing(word, NOW + after * DAY, SETTINGS, {word}).kind

    assert standing("seen", 0) == "remembered"
    log.test("tested", PASS)
    assert standing("tested", 1) == "remembered"  # the memory says more than the test
    log.test("held", FAIL, held=True)
    assert standing("held", 20.9) == "held_back" and standing("held", 21.1) == "remembered"
    log.answer(log.show("leech", "teach"), FAIL, dropped=True)
    assert standing("leech", 20.9) == "resting" and standing("leech", 21.1) == "remembered"
    log.answer(log.show("card", "teach"), PASS)
    assert standing("card", 1) == "card"


def test_the_sights_of_the_blocks_are_the_card_answers_that_stand(log):
    log.test("tested", FAIL)
    first = log.show("card", "teach")
    log.answer(first, FAIL)
    second = log.show("card", "review", NOW + DAY)
    log.answer(second, PASS, NOW + DAY)
    assert [(e.word, e.at, e.grade) for e in log.state.answers_seen()] == [
        ("card", NOW, Grade.AGAIN),
        ("card", NOW + DAY, Grade.GOOD),
    ]
    log.end()
    log.write(
        "card_repair", NOW + DAY, word="card", word_after="card", gloss="g",
        answers_left_out=[first], closed=False,
    )  # fmt: skip
    assert [e.at for e in log.state.answers_seen()] == [NOW + DAY]
    # and its copy in the quiz log stays out as well
    assert log.state.items[first].event_id in log.state.answer_ids()


def test_a_corrected_test_changes_what_the_word_is(log):
    item = log.show("word", held=False)
    log.answer(item, FAIL)
    log.write(
        "answer_correction", NOW, item=item, word="word", correction="c", answer=PASS,
        self_grade=None,
    )  # fmt: skip
    assert standing(log, "word") == "resting"


def test_a_lapse_is_a_study_day_that_began_with_a_failure():
    days = [NOW.date() + n * DAY for n in range(4)]
    good, again = Grade.GOOD, Grade.AGAIN
    results = [
        (days[0], again), (days[0], again),  # learning it is no lapse
        (days[1], again), (days[1], again), (days[1], good),  # one
        (days[2], good), (days[2], again),  # passed at the review
        (days[3], again),  # two
    ]  # fmt: skip
    assert count_lapses(results) == 2
    assert count_lapses([]) == 0


def test_a_dropped_card_rests_and_the_word_may_come_back_through_a_test(log):
    log.card("word", due_card(NOW))
    log.answer(log.show("word", "review"), FAIL, dropped=True)
    assert "word" not in log.state.cards and standing(log, "word", 1) == "resting"
    assert standing(log, "word", 22) == "new"
    log.test("word", FAIL, at=NOW + 23 * DAY, held=False)
    assert standing(log, "word", 23) == "pool"
    log.answer(log.show("word", "teach", NOW + 24 * DAY), PASS, NOW + 24 * DAY)
    assert len(log.state.cards["word"].answers) == 1  # its lapses start again


def test_a_closed_card_is_never_shown_again(log):
    log.card("word", due_card(NOW))
    log.write(
        "card_repair", NOW, word="word", word_after="word", gloss="g", answers_left_out=[],
        closed=True,
    )  # fmt: skip
    assert standing(log, "word", 1000) == "closed" and not log.state.cards


def test_the_state_is_what_the_lines_say_and_an_unknown_kind_raises(log):
    log.test("a", FAIL, held=False)
    log.card("b", due_card(NOW + DAY))
    again = StudyState.from_lines(log.lines)
    assert again.cards["b"].results == log.state.cards["b"].results
    assert again.standing("a", NOW, SETTINGS).kind == "pool"
    with pytest.raises(ValueError, match="unknown kind"):
        again.apply({"id": "x", "kind": "assignment"})
    with pytest.raises(ValueError, match="answered twice"):
        again.apply(next(line for line in log.lines if line["kind"] == "answer"))


def test_items_the_page_never_showed_are_forgotten_at_the_end(log):
    log.answer(log.show("on screen"))
    never = log.show("held by the page")
    log.write("block_end", NOW, block="b", reason="left_by_reader", items=1)
    assert never not in log.state.items and len(log.state.blocks["b"].items) == 1


def test_a_held_back_word_is_tested_when_its_time_is_over_whatever_came_in_between(log):
    log.test("word", FAIL, held=True)
    log.test("word", PASS, at=NOW + 5 * DAY)  # a random test
    assert standing(log, "word", 6) == "held_back"
    assert standing(log, "word", 22) == "test_again"
    log.test("word", PASS, at=NOW + 22 * DAY)
    assert standing(log, "word", 23) == "resting" and standing(log, "word", 44) == "new"
    log.test("other", FAIL, held=True)
    log.test("other", FAIL, at=NOW + 22 * DAY)
    assert standing(log, "other", 23) == "pool"
