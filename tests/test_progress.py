"""The rows of the results page's charts of progress, on small made-up logs, and the learner model's
chance known as the evidence came in."""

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
from leveler.study.state import StudyState
from study_lines import FAIL, NOW, PASS, ZONE, StudyLog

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


def test_the_pace_of_a_day_is_over_its_new_text_and_needs_five_minutes():
    # 2 minutes on the first day are too few; on the second, 300 eojeol in the 10 that count
    assert by_day(progress.pace_by_day(VIEWS, ZONE), "pace") == {"12-02": 30.0}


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
    """Quiz answers and reading of a few words over ten days, by time."""
    draw, found = np.random.default_rng(3), []
    ranked = [word for word, entries in lexicon.by_lemma.items() if any(e.rank for e in entries)]
    words = [lexicon.words.default(spelling, "") for spelling in ranked[:60]]
    for number in range(600):
        at, word = NOW + number * DAY / 60, words[draw.integers(len(words))]
        if number % 3:
            outcome = ("tap", "check", "no_tap")[draw.choice(3, p=(0.2, 0.1, 0.7))]
            book = ("one", "two")[number > 300]
            counts = {"repeat_count": int(draw.integers(4)), "passed_meetings": number // 60}
            counts["place"] = (0, number)
            emissions = (("reading", outcome),)
            found.append(
                Occasion(word, READING, at, at, outcome == "no_tap", emissions, book, **counts)
            )
        else:
            answer = ("known", "unknown")[draw.integers(2)]
            emissions = ((FOUR_BUTTON_FIRST_GROUP, answer),)
            found.append(Occasion(word, QUIZ, at, at, answer == "known", emissions))
    return found


def test_the_chance_by_part_is_that_of_a_learner_with_the_evidence_up_to_it(lexicon, evidence):
    source = WordFeatureSource(lexicon, {})
    learner = fit_strength_learner(source, evidence)
    parts = [(event.at - NOW).days for event in evidence]
    rows = learner.recall_by_part(evidence, parts)
    assert rows == sorted(rows) and {part for _, part, _ in rows} == set(range(10))
    assert {(word, part) for word, part, _ in rows} == {
        (event.word, part) for event, part in zip(evidence, parts, strict=True)
    }
    for end in (0, 4, 9):
        before = [event for event, part in zip(evidence, parts, strict=True) if part <= end]
        then = learner.with_evidence(before, learner.count_readings(before))
        chances = [(word, chance) for word, part, chance in rows if part == end]
        words = [word for word, _ in chances]
        expected = then.recall(words, [source.features_of_word(word) for word in words])
        assert [chance for _, chance in chances] == pytest.approx(expected, abs=1e-9)
    unseen = lexicon.words.default("하다", "")
    assert unseen not in learner.rows
    nothing = learner.with_evidence([], learner.count_readings([]))
    assert learner.recall_without_evidence([unseen]) == pytest.approx(
        nothing.recall([unseen], [source.features_of_word(unseen)])
    )
    assert learner.recall_by_part([], []) == []
