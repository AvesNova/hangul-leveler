"""The rows of the results page's charts of progress, on small made-up logs."""

from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from leveler.app import progress
from leveler.app.results import activity_charts, known_by_band
from leveler.learner.current_strength import fit_strength_learner
from leveler.learner.event_replay import FOUR_BUTTON_FIRST_GROUP, QUIZ, READING, Occasion
from leveler.learner.features import WordFeatureSource
from leveler.learner.proportions import wilson_interval
from leveler.scheduling.fsrs7 import Grade, retrievability
from leveler.study.chance_known import with_memories
from leveler.study.state import StudyState
from leveler.study.study_day import end_of_study_day
from leveler.study.word_memory import WordEvent, WordMemory, word_memory
from study_lines import FAIL, NOW, PASS, PLAIN_START, ZONE, StudyLog

DAY = timedelta(days=1)
LATE = datetime(2026, 12, 1, 18, 30, tzinfo=UTC)  # 03:30 on 2 December in Seoul: still 1 December
TODAY = date(2026, 12, 4)


def view(at: datetime, eojeol: int, seconds: float) -> SimpleNamespace:
    """What the charts need of a page view that ended at `at`."""
    return SimpleNamespace(
        first_reading=eojeol > 0,
        completed_at=at if eojeol else None,
        counted_groups=eojeol,
        seconds_on_screen=seconds,
        end=SimpleNamespace(time=at),
    )


VIEWS = [
    view(LATE, 100, 120.0),
    view(LATE + timedelta(hours=1), 300, 5000.0),  # left open, and after 4 in the morning
    view(LATE + timedelta(hours=2), 0, 30.0),  # nothing new read, but time on a page
]


def by_day(rows: list[dict], field: str) -> dict[str, float]:
    assert all(row["day"].endswith("T00:00:00") for row in rows)
    return {row["day"][5:10]: row[field] for row in rows}


def test_reading_by_study_day_has_a_row_for_every_day_up_to_today():
    eojeol = progress.eojeol_by_day(VIEWS, ZONE, TODAY)
    assert by_day(eojeol, "eojeol") == {"12-01": 100, "12-02": 300, "12-03": 0, "12-04": 0}
    minutes = progress.reading_minutes_by_day(VIEWS, ZONE, TODAY)
    # the view left open counts 600 seconds; the one without new text counts too
    assert by_day(minutes, "minutes") == {"12-01": 2, "12-02": 10.5, "12-03": 0, "12-04": 0}
    # in another time zone the same views are of other days
    assert list(by_day(progress.eojeol_by_day(VIEWS, "UTC", TODAY), "eojeol"))[0] == "12-01"
    assert by_day(progress.eojeol_by_day(VIEWS, "UTC", TODAY), "eojeol")["12-01"] == 400


def test_the_pace_is_of_the_typical_view_of_new_text_and_needs_five_minutes():
    # 2 minutes on the first day are too few; with the second day's view that counts 10 minutes,
    # the median of 1.2 and 2 seconds an eojeol
    assert by_day(progress.pace_by_day(VIEWS, ZONE), "pace") == {"12-02": 37.5}
    # one long pause among quick pages does not move it
    views = [view(NOW, 100, 100.0)] * 3 + [view(NOW, 10, 600.0)]
    assert [row["pace"] for row in progress.pace_by_day(views, ZONE)] == [60.0]


def test_the_pace_is_over_the_seven_study_days_ending_on_each_day_of_reading():
    views = [
        view(NOW, 100, 400.0),  # 4 seconds an eojeol
        view(NOW + 6 * DAY, 200, 400.0),  # 2: with the first, a median of 3
        view(NOW + 7 * DAY, 400, 400.0),  # 1: the first is out, a median of 1.5
        view(NOW + 20 * DAY, 100, 299.0),  # alone in its window, and too little
    ]
    rows = progress.pace_by_day(views, ZONE)
    assert [row["pace"] for row in rows] == [15.0, 20.0, 40.0]
    assert len({row["day"] for row in rows}) == 3


def test_page_views_by_their_length():
    seconds = [0.0, 9.9, 10.0, 179.0, 180.0, 4000.0]
    rows = progress.views_by_length([view(NOW, 1, s) for s in seconds])
    found = {(row["start"], row["end"]): row["views"] for row in rows if row["views"]}
    assert found == {(0, 10): 2, (10, 20): 1, (170, 180): 1, (180, 190): 2}
    assert len(rows) == 19


def test_card_minutes_by_the_day_of_the_answer():
    log = StudyLog()
    log.start()
    log.answer(log.show("가"), seconds=30.0)
    log.answer(log.show("나", "teach"), seconds=4000.0)  # counts a minute
    later = NOW + 2 * DAY
    log.answer(log.show("나", "review", later), at=later, seconds=6.0)
    log.show("다")  # never answered
    rows = progress.card_minutes_by_day(log.state, TODAY)
    assert by_day(rows, "minutes") == {"12-01": 1.5, "12-02": 0, "12-03": 0.1, "12-04": 0}


def test_the_calibration_counts_the_tests_chosen_with_a_forecast():
    log = StudyLog()
    log.start()
    for number, (chance, answer) in enumerate(
        [(0.22, PASS), (0.28, FAIL), (0.24, FAIL), (0.26, FAIL), (1.0, PASS)]
    ):
        log.test(f"word {number}", answer, forecast={"chance_known": chance})
    log.test("carried over", PASS)  # without a forecast
    log.answer(log.show("taught", "teach", forecast={"chance_known": 0.25}))
    low, high = wilson_interval(1, 4)
    fifth, last = progress.test_calibration(log.state)
    assert fifth == {
        "forecast": 0.25, "known": 0.25, "low": round(low, 4), "high": round(high, 4), "tests": 4,
    }  # fmt: skip
    assert (last["forecast"], last["known"], last["tests"]) == (1.0, 1.0, 1)
    assert last["low"] < 0.25 and last["high"] == 1.0


def test_the_words_known_of_a_rank_band_are_the_sum_of_their_chances():
    dictionary = {"a": 1, "b": 1000, "c": 1001, "d": 100_000}
    rows = known_by_band(dictionary, {"a": 0.9, "b": 0.5, "c": 0.3, "d": 0.1, "elsewhere": 1.0})
    assert [row["words"] for row in rows] == [1.4, 0.3, 0, 0, 0.1]
    assert rows[0]["band"] == "1\u20131k"


def test_without_data_there_is_no_chart():
    empty = StudyState()
    assert activity_charts([], empty, ZONE, NOW) == {}
    # a page looked at for no time, with nothing read: a page view, and nothing else
    assert activity_charts([view(NOW, 0, 0.0)], empty, ZONE, NOW).keys() == {"view_lengths"}
    found = activity_charts([view(NOW, 50, 400.0)], empty, ZONE, NOW)
    assert found.keys() == {"eojeol_read", "minutes_read", "pace", "view_lengths"}


@pytest.fixture(scope="module")
def evidence(lexicon) -> list[Occasion]:
    """Quiz answers and reading of a few words over ten days, by time. Half of the words are
    known better, so that both kinds of evidence tell the model something."""
    draw, found = np.random.default_rng(3), []
    ranked = [word for word, entries in lexicon.by_lemma.items() if any(e.rank for e in entries)]
    words = [lexicon.words.default(spelling, "") for spelling in ranked[:60]]
    for number in range(600):
        at, word = NOW + number * DAY / 60, words[row := draw.integers(len(words))]
        known = draw.random() < (0.9 if row < len(words) / 2 else 0.2)
        if number % 3:
            outcome = "no_tap" if known else ("tap", "check")[draw.integers(2)]
            book = ("one", "two")[number > 300]
            counts = {"repeat_count": int(draw.integers(4)), "passed_meetings": number // 60}
            counts["place"] = (0, number)
            emissions = (("reading", outcome),)
            found.append(
                Occasion(word, READING, at, at, outcome == "no_tap", emissions, book, **counts)
            )
        else:
            answer = "known" if known else "unknown"
            emissions = ((FOUR_BUTTON_FIRST_GROUP, answer),)
            found.append(Occasion(word, QUIZ, at, at, answer == "known", emissions))
    return found


def remembered(event: WordEvent, *later: WordEvent) -> WordMemory:
    return word_memory([event, *later], {(event.word, event.id): 0.5}, PLAIN_START)


def words_known(chances, learner, evidence, memories, now) -> list[float]:
    rows = progress.words_known_by_day(chances, learner, evidence, memories, now, ZONE)
    return [row["words"] for row in rows]


@pytest.fixture(scope="module")
def learner(lexicon, evidence):
    return fit_strength_learner(WordFeatureSource(lexicon, {}), evidence)


def chance_on(learner, evidence: list[Occasion], word: str) -> float:
    believing = learner.with_evidence(evidence, learner.count_readings(evidence))
    return believing.recall([word], [learner.source.features_of_word(word)])[0]


def test_when_evidence_came_in_does_not_move_the_words_known(learner, evidence):
    now = NOW + 10 * DAY
    taught, *others = dict.fromkeys(event.word for event in evidence)
    memories = {taught: remembered(WordEvent(taught, "card", NOW + 4 * DAY, Grade.GOOD, "card"))}
    chances = {word: chance_on(learner, evidence, word) for word in others}
    chances[taught] = retrievability(memories[taught].state, 6.0)
    line = words_known(chances, learner, evidence, memories, now)
    assert len(line) == 11 and line[-1] == pytest.approx(sum(chances.values()), abs=0.051)

    # the same evidence of the other words, all of it on the first day or all but one on the last
    first, last = evidence[0].at, now - timedelta(minutes=1)
    for at in (first, last):
        moved = [
            event if event.word == taught or number == 0 else replace(event, at=at)
            for number, event in enumerate(evidence)
        ]
        assert words_known(chances, learner, moved, memories, now) == line
    # without a memory the line is flat
    assert len(set(words_known(chances, learner, evidence, {}, now))) == 1


def memories_of_all(evidence, *events) -> dict[str, WordMemory]:
    """The same memory of every word, from (time, grade): the sum over them shows what the rounding
    of a row would hide of one."""
    return {
        word: remembered(
            *(WordEvent(word, str(n), at, grade, "card") for n, (at, grade) in enumerate(events))
        )
        for word in dict.fromkeys(event.word for event in evidence)
    }


def recalls_by_day(memories, days, now) -> list[float]:
    """The sum of the recalls at the end of each of these days after NOW."""
    found, steps = [], next(iter(memories.values())).steps
    for number in days:
        end = min(end_of_study_day(NOW + number * DAY, ZONE), now)
        step = [step for step in steps if step.event.at <= end][-1]
        recall = retrievability(step.state, (end - step.last_review) / DAY)
        found.append(pytest.approx(len(memories) * recall, abs=0.051))
    return found


def chances_now(model: dict[str, float], memories, now) -> dict[str, float]:
    chances = with_memories(list(model.values()), list(model), memories, now, ZONE)
    return dict(zip(model, chances.tolist(), strict=True))


@pytest.fixture(scope="module")
def model(learner, evidence) -> dict[str, float]:
    """The learner model's chance of each word, and of one without a memory."""
    return {event.word: chance_on(learner, evidence, event.word) for event in evidence} | {
        "never seen": 0.5
    }


def test_a_word_passed_at_first_sight_was_known_as_well_on_the_days_before(
    learner, evidence, model
):
    now = NOW + 10 * DAY
    memories = memories_of_all(
        evidence, (NOW + 4 * DAY, Grade.GOOD), (NOW + 4.2 * DAY, Grade.GOOD),
        (NOW + 7 * DAY, Grade.AGAIN),
    )  # fmt: skip
    chances = chances_now(model, memories, now)
    line = [words - 0.5 for words in words_known(chances, learner, evidence, memories, now)]
    # at the end of the day of the first sight, with the second answer of that day
    assert line[:4] == [line[4]] * 4
    assert line[4:] == recalls_by_day(memories, range(4, 11), now)
    assert line[4] > line[5] > line[6]
    assert line[-1] + 0.5 == pytest.approx(sum(chances.values()), abs=0.051)


def test_a_word_failed_first_counts_the_model_until_the_day_it_is_passed(learner, evidence, model):
    now, began = NOW + 10 * DAY, NOW + 4.5 * DAY
    memories = memories_of_all(
        evidence, (began, Grade.AGAIN), (began + DAY / 24, Grade.GOOD), (NOW + 7 * DAY, Grade.GOOD)
    )
    until = [event for event in evidence if event.at <= began]
    assert 0 < len(until) < len(evidence)
    before = progress.chances_before_memories(learner, evidence, memories)
    assert before == pytest.approx([chance_on(learner, until, word) for word in memories])

    chances = chances_now(model, memories, now)
    line = [words - 0.5 for words in words_known(chances, learner, evidence, memories, now)]
    assert line[:7] == [pytest.approx(before.sum(), abs=0.051)] * 7
    assert line[7:] == recalls_by_day(memories, range(7, 11), now)
    assert line[-1] + 0.5 == pytest.approx(sum(chances.values()), abs=0.051)


def test_a_word_that_was_never_passed_later_counts_as_one_without_a_memory(
    learner, evidence, model
):
    now = NOW + 10 * DAY
    failed, same_day = (NOW + 4 * DAY, Grade.AGAIN), (NOW + 4.2 * DAY, Grade.GOOD)
    for events in ([failed], [failed, same_day], [failed, (NOW + 8 * DAY, Grade.AGAIN)]):
        memories = memories_of_all(evidence, *events)
        chances = chances_now(model, memories, now)
        assert chances == model
        line = words_known(chances, learner, evidence, memories, now)
        assert line == [round(sum(model.values()), 1)] * 11
        assert line == words_known(model, learner, evidence, {}, now)


def test_each_word_of_the_line_goes_by_its_own_memory(learner, evidence, model):
    now, first_day = NOW + 10 * DAY, NOW + 4 * DAY
    # the words the model gives least start from a chance far from the recall of the third
    by_chance = sorted((word for word in model if word != "never seen"), key=model.get)
    learned, failed, *_, passed = by_chance
    events = {
        passed: [(first_day, Grade.GOOD)],
        learned: [(first_day, Grade.AGAIN), (NOW + 7 * DAY, Grade.GOOD)],
        failed: [(first_day, Grade.AGAIN)],
    }
    memories = {
        word: remembered(
            *(WordEvent(word, str(n), at, grade, "card") for n, (at, grade) in enumerate(of_word))
        )
        for word, of_word in events.items()
    }
    chances = chances_now({word: model[word] for word in events}, memories, now)

    def recall(word: str, day: int) -> float:
        end = min(end_of_study_day(NOW + day * DAY, ZONE), now)
        step = [step for step in memories[word].steps if step.event.at <= end][-1]
        return retrievability(step.state, (end - step.last_review) / DAY)

    until = [event for event in evidence if event.at <= first_day]
    before = chance_on(learner, until, learned)
    assert abs(before - recall(passed, 4)) > 0.2
    expected = [
        recall(passed, max(day, 4)) + (before if day < 7 else recall(learned, day)) + model[failed]
        for day in range(11)
    ]
    line = words_known(chances, learner, evidence, memories, now)
    assert line == pytest.approx(expected, abs=0.051)
    assert line[-1] == pytest.approx(sum(chances.values()), abs=0.051)


def test_a_pass_at_four_in_the_morning_counts_from_the_day_that_begins_then(
    learner, evidence, model
):
    now, four = NOW + 10 * DAY, end_of_study_day(NOW + 4 * DAY, ZONE)
    memories = memories_of_all(evidence, (NOW + 4 * DAY, Grade.AGAIN), (four, Grade.GOOD))
    chances = chances_now(model, memories, now)
    line = words_known(chances, learner, evidence, memories, now)
    assert line[:5] == [line[0]] * 5 and line[5] != line[4]
    assert line[5] - 0.5 == recalls_by_day(memories, [5], now)[0]


def test_every_word_with_a_memory_must_be_among_the_words_counted(learner, evidence, model):
    memories = memories_of_all(evidence, (NOW, Grade.GOOD))
    with pytest.raises(ValueError, match="not among the words counted"):
        words_known({"never seen": 0.5}, learner, evidence, memories, NOW + DAY)


def test_the_event_that_began_a_memory_is_evidence_from_before_it(learner, evidence):
    word = evidence[0].word
    at = NOW + 20 * DAY
    quiz = next(event for event in evidence if event.channel == QUIZ)
    lookup = next(event for event in evidence if event.emissions == (("reading", "tap"),))
    # a phone whose clock is ahead of the server's shows the word after the server has the answer
    answer = replace(quiz, word=word, at=at + timedelta(seconds=30), observation="answer")
    other_answer = replace(answer, observation="other")
    tap = replace(lookup, word=word, at=at)
    later_tap = replace(tap, at=at + timedelta(seconds=1))
    began = WordEvent(word, "answer", at, Grade.AGAIN, "quiz")
    for counted, left_out in ((answer, other_answer), (tap, later_tap)):
        events = [*evidence, counted, left_out]
        (before,) = progress.chances_before_memories(learner, events, {word: remembered(began)})
        assert before == pytest.approx(chance_on(learner, [*evidence, counted], word), abs=1e-12)
        assert before != pytest.approx(chance_on(learner, evidence, word), abs=1e-6)
