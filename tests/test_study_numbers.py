"""The study numbers of a reader in the middle of a small made-up retold book: the words ahead, the
pace, the rate outside the app and the values built from them."""

import json
import shutil
from collections import Counter
from dataclasses import fields, replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from dictionary_tables import write_glosses_and_phrases, write_headwords
from four_button_answers import add_four_button_answers
from leveler.app.future_text import eojeol_read, reading_place
from leveler.app.reader import Reader, revision
from leveler.app.settings import AppSettings
from leveler.app.study_numbers import StudyNumbers
from leveler.books.rewritten import run_directory
from leveler.learner.current_strength import StrengthLearner
from leveler.learner.observations import FOUR_BUTTON_SCALE, append_records
from leveler.learner.ordered_readout import TAP_INDEX
from leveler.learner.reading_events import read_reading_events
from leveler.learner.reading_evidence import page_views
from leveler.rewrite.run import SECTIONS_FILE, write_book
from leveler.scheduling.card_memory import scheduled
from leveler.scheduling.fsrs7 import Grade, retrievability
from leveler.scheduling.knowledge_start import START_FILE, KnowledgeStart
from leveler.stored import append_jsonl
from leveler.study.answer_times import TeachingCourse
from leveler.study.chance_known import recall_now
from leveler.study.general_frequency import RankCurve, word_rates
from leveler.study.reading_pace import (
    FIRST_EOJEOL_PER_DAY,
    LEAST_DAYS,
    ReadingPace,
    reading_pace,
)
from leveler.study.review_load import NewCardForecast, first_week
from leveler.study.settings import StudySettings
from leveler.study.study_day import end_of_study_day, study_day
from leveler.study.value import ActionValue
from leveler.study.word_numbers import WordNumbers
from leveler.text.lexicon.krdict import KRDICT_FILE
from leveler.text.lexicon.words import spelled
from occasion_simulation import observation
from private_repo import current_format_repo
from study_lines import FAIL, PASS, ZONE, StudyLog
from test_word_record import EYE, KRDICT_ROWS, REWRITE, SNOW, whole_section_read

START = {"passed_shift": 0.1, "passed_slope": 0.5, "failed_shift": -0.2, "failed_slope": 0.4}
CHILD, SEE, LAUGH, COME = (f"krdict:{number}" for number in range(103, 107))
SOURCE = """# 책

## 하나

아이가 왔다.

아이가 크게 웃었다.

## 둘

밖에 눈이 왔다.
"""
OTHER = "# 다른 책\n\n아이가 아이를 보았다. 눈이 왔다."
PHRASES = [
    ("101", 1, "눈을 보다."),
    ("102", 1, "오는 눈."),
    ("105", 1, "아이가 웃다."),
    ("105", 1, "웃는 아이."),
    ("106", 1, "아이가 오다."),
]
RETOLD = [["아이가 왔다."], ["아이가 웃었다."]]  # both of chapter one; chapter two is not written


@pytest.fixture
def reader(tmp_path, lexicon_path, learner_args) -> Reader:
    private = current_format_repo(tmp_path / "private")
    dictionary = tmp_path / KRDICT_FILE
    dictionary.parent.mkdir(parents=True)
    dictionary.write_text(KRDICT_ROWS, encoding="utf-8")
    write_headwords(tmp_path)
    write_glosses_and_phrases(private, KRDICT_ROWS, PHRASES)
    observations = tmp_path / "observations.jsonl"
    shutil.copy(learner_args[1], observations)
    add_four_button_answers(observations)
    for book, text in (("story", SOURCE), ("other", OTHER)):
        path = private / "books" / book / "book.md"
        path.parent.mkdir(parents=True)
        path.write_text(text, encoding="utf-8")
    sources = [["아이가 왔다."], ["아이가 크게 웃었다."]]
    records = [
        {
            "id": f"ch00-s{number + 1:02d}-x", "chapter": 0, "title": f"하나 ({number + 1}/2)",
            "level": "at level", "lost_facts": 0, "quiz": [], "paragraphs": retold,
            "source": source,
        }
        for number, (retold, source) in enumerate(zip(RETOLD, sources, strict=True))
    ]  # fmt: skip
    run = private / "rewrites" / "story" / "reading"
    run.mkdir(parents=True)
    write_book(private / "books", "story", run, records)
    lines = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    (run / SECTIONS_FILE).write_text(lines, encoding="utf-8")
    (observations.parent / START_FILE).write_text(json.dumps(START), encoding="utf-8")
    return Reader(
        AppSettings(
            lexicon=lexicon_path,
            private_repo=private,
            data_dir=tmp_path,
            observations=observations,
            facts=Path(learner_args[3]),
            cache_dir=tmp_path / "cache",
            prepare_plans_on_startup=False,
        )
    )


def read_first_section(reader: Reader):
    """The first section read to its end; returns when."""
    events = whole_section_read(reader, reader.books()[REWRITE], 0)
    reader.reading_log.append(events)
    return max(event.time for event in events)


def words_ahead(study: StudyNumbers, book: str = REWRITE) -> list[tuple[str, int]]:
    reader = study.reader
    path = reader.books()[book]
    views = page_views(read_reading_events(reader.reading_log.path))
    ahead = study.future.words_ahead(path, reading_place(views, book), study.future.stamp(path))
    return [
        (word, int(distance))
        for word, distance in zip(ahead.words, ahead.distances, strict=True)
        if word.startswith("krdict:")
    ]


def test_the_words_ahead_are_the_written_sections_and_then_the_source(reader):
    study = StudyNumbers(reader)
    # 아이가 왔다 | 아이가 웃었다 | then the source of chapter two: 밖에 눈이 왔다
    chapter_one = [(CHILD, 0), (COME, 1), (CHILD, 2), (LAUGH, 3)]
    assert words_ahead(study) == [*chapter_one, (EYE, 5), (COME, 6)]
    read_first_section(reader)
    assert words_ahead(study) == [(CHILD, 0), (LAUGH, 1), (EYE, 3), (COME, 4)]
    # the source read as it is, from its beginning: one word more before 웃었다
    in_the_source = [(CHILD, 0), (COME, 1), (CHILD, 2), (LAUGH, 4), (EYE, 6), (COME, 7)]
    assert words_ahead(study, "story") == in_the_source


def test_a_section_without_the_writers_record_cannot_be_placed_in_the_source(reader):
    (reader.settings.private_repo / "rewrites" / "story" / "reading" / SECTIONS_FILE).unlink()
    with pytest.raises(ValueError, match="no writer's record"):
        words_ahead(StudyNumbers(reader))


def test_the_numbers_of_every_word_by_the_equations(reader, monkeypatch):
    now = read_first_section(reader) + timedelta(hours=1)
    study = StudyNumbers(reader)
    numbers = study.at(REWRITE, now, ZONE)
    at = {word: numbers.number(word) for word in (EYE, SEE, CHILD, LAUGH, COME)}
    assert numbers.meetings_in_book[[at[w] for w in (CHILD, LAUGH, COME, EYE, SEE)]].tolist() == [
        1, 1, 1, 1, 0,
    ]  # fmt: skip
    # value = (1 - p) G / (t_test + (1 - p) t_failed), with the seconds of a new card's first week
    known, unknown = numbers.chance_known, 1 - numbers.chance_known
    start = KnowledgeStart(**START)
    new_card = NewCardForecast.of(start, numbers.seconds, 21, 0.8, numbers.correction)
    failed, passed = (
        first_week(new_card.after(result, numbers.read_without_lookup)) for result in (False, True)
    )
    assert numbers.test.per_second == pytest.approx(
        unknown * numbers.teaching_gain / (numbers.seconds.test + unknown * failed)
    )
    # the ranking counts the seconds that the rule for the coming days counts, and no others
    assert numbers.teaching.seconds == pytest.approx(unknown * failed + known * passed)
    assert numbers.teaching.seconds == pytest.approx(first_week(numbers.new_card_seconds))
    outcomes = numbers.learner.reading_outcomes(
        numbers.words, numbers.learner.passed_meetings(numbers.words)
    )
    assert numbers.read_without_lookup == pytest.approx(1 - outcomes[:, TAP_INDEX])
    # a word that is not in the book any more has only its meetings outside
    assert numbers.teaching_gain[at[SEE]] > 0
    assert not numbers.chosen.any() and np.isnan(numbers.review.gain).all()
    known = study.chance_known(numbers.words, now, ZONE)
    assert numbers.chance_known == pytest.approx(known)

    # the minutes outside: a word that is not in the book is worth nothing without them
    def gains(minutes):
        settings = StudySettings(outside_minutes_per_day=minutes)
        return StudyNumbers(reader).at(REWRITE, now, ZONE, settings).teaching_gain

    none, ten, twenty = gains(0.0), gains(10.0), gains(20.0)
    assert none[at[SEE]] == 0 and none[at[CHILD]] > 0
    # this reader has no meetings after a lookup, so every meeting counts the same (c = 1/2)
    assert twenty[at[SEE]] == pytest.approx(2 * ten[at[SEE]]) and ten[at[SEE]] > 0

    # another book: its own words ahead, at once
    other = study.at("other", now, ZONE)
    counts = {word: other.meetings_in_book[other.number(word)] for word in (CHILD, LAUGH)}
    assert counts == {CHILD: 2, LAUGH: 0}
    with pytest.raises(KeyError):
        study.at("no-such-book", now, ZONE)


def test_a_word_met_and_passed_is_forecast_by_its_meetings(reader):
    """With a clear lasting credit: for the evidence of the fit and for what came after it."""
    now = read_first_section(reader) + timedelta(hours=1)
    fitted = reader.learner()
    curve = replace(fitted.fit.repeat_curve, lasting=2.0)
    fitted.fit = replace(fitted.fit, repeat_curve=curve)

    def check(numbers, word, met):
        learner = numbers.learner
        assert numbers.fitted is fitted and learner.passed_meetings([word]) == [met]
        opened = learner.reading_outcomes([word], [met])[0, TAP_INDEX]
        assert numbers.read_without_lookup[numbers.number(word)] == pytest.approx(1 - opened)
        assert opened < 0.9 * learner.reading_outcomes([word], [0])[0, TAP_INDEX]

    study = StudyNumbers(reader)
    check(study.at(REWRITE, now, ZONE), CHILD, 1)
    add_reading(reader, 1, now)
    later = study.at(REWRITE, now + timedelta(hours=1), ZONE)
    assert later.learner is not fitted
    check(later, CHILD, 2)
    check(later, LAUGH, 1)


def test_a_word_with_a_card_has_its_recall_and_a_review(reader):
    now = read_first_section(reader) + timedelta(hours=1)
    log, last = StudyLog(), now - timedelta(days=5)
    log.start(at=last)
    log.answer(log.show(COME, "teach", last), PASS, last)
    (sight,) = log.state.answers_seen()
    log.write("first_sight", now, word=COME, event=sight.id, read_without_lookup=0.4)
    reader.study_log.parent.mkdir(parents=True, exist_ok=True)
    for line in log.lines:
        append_jsonl(reader.study_log, line)
    study = StudyNumbers(reader)
    numbers = study.at(REWRITE, now, ZONE)
    row = numbers.number(COME)
    memory = numbers.memories[COME]
    assert memory.steps[0].state == KnowledgeStart(**START).first_state(Grade.GOOD, 0.4)
    elapsed = (now - memory.last_review).total_seconds() / 86400
    assert numbers.chance_known[row] == retrievability(memory.state, elapsed)
    assert numbers.chosen[row] and numbers.chosen.sum() == 1 and set(numbers.schedule) == {COME}
    planned = scheduled(memory.state, memory.last_review, 0.8, memory.fuzz_draw)
    assert numbers.schedule[COME] == planned
    assert numbers.review.gain[row] > 0
    recall, seconds = numbers.chance_known[row], numbers.seconds
    assert numbers.review.seconds[row] == pytest.approx(
        recall * seconds.review_passed + (1 - recall) * seconds.review_failed
    )
    known = study.chance_known((COME, CHILD), now, ZONE)
    assert known == pytest.approx(numbers.chance_known[[row, numbers.number(CHILD)]])


def test_a_word_that_was_only_failed_has_the_models_chance_and_its_memorys_review(reader):
    now = read_first_section(reader) + timedelta(hours=1)
    add_card(reader, COME, now - timedelta(days=5), FAIL)
    study = StudyNumbers(reader)
    numbers = study.at(REWRITE, now, ZONE)
    row, memory = numbers.number(COME), numbers.memories[COME]
    recall, seconds = recall_now(memory, now), numbers.seconds
    features = [numbers.learner.source.features_of_word(COME)]
    models = numbers.learner.recall([COME], features)[0]
    assert numbers.chance_known[row] == pytest.approx(models) and models != pytest.approx(recall)
    assert numbers.teaching.gain[row] == pytest.approx((1 - models) * numbers.teaching_gain[row])
    # when it is due and what its review is worth stay with the memory
    assert numbers.schedule[COME] == scheduled(
        memory.state, memory.last_review, 0.8, memory.fuzz_draw
    )
    assert numbers.review.seconds[row] == pytest.approx(
        recall * seconds.review_passed + (1 - recall) * seconds.review_failed
    )


def add_failed_test(reader: Reader, now, word: str = "웃다") -> None:
    """One more answer in the quiz log."""
    failed = observation(1, word, "unknown", True, scale=FOUR_BUTTON_SCALE)
    append_records(reader.settings.observations, [replace(failed, time=now.isoformat())])


def fail_then_pass(reader: Reader, words: list[str], failed_at, passed_at) -> None:
    """Two answers to each word in the vocabulary quiz, both with the meaning shown."""
    index = reader.lexicon(revision(reader.settings.lexicon)).words
    answers = [
        replace(
            observation(0, index.headword(word), tap, True, tap, scale=FOUR_BUTTON_SCALE),
            id=f"{tap} {word}", time=at.isoformat(), distinct_word=word,
        )
        for tap, at in ((FAIL, failed_at), (PASS, passed_at))
        for word in words
    ]  # fmt: skip
    append_records(reader.settings.observations, answers)


def answer_in_the_evening_and_the_morning(reader: Reader, words: list[str], after) -> datetime:
    """Each word failed at 23:00 in Seoul on the study day after `after`, and passed at 05:00: on
    the next study day there, on the same one in UTC. Returns when it was passed."""
    four = end_of_study_day(after + timedelta(days=1), ZONE)
    evening, morning = four - timedelta(hours=5), four + timedelta(hours=1)
    assert study_day(evening, ZONE) != study_day(morning, ZONE)
    assert study_day(evening, "UTC") == study_day(morning, "UTC")
    fail_then_pass(reader, words, evening, morning)
    return morning


def test_an_answer_counts_at_once_and_only_once(reader):
    now = read_first_section(reader)
    study = StudyNumbers(reader)
    before = study.at(REWRITE, now, ZONE)
    fitted = reader.learner()
    assert before.learner_fingerprint == fitted.fingerprint  # the fit's own evidence, no more
    later = now + timedelta(minutes=5)
    add_failed_test(reader, later)
    after = study.at(REWRITE, later, ZONE)
    row = before.number(LAUGH)
    assert after.chance_known[row] < before.chance_known[row]
    others = np.arange(len(before.words)) != row
    assert after.chance_known[others] == pytest.approx(before.chance_known[others])
    assert reader.learner_at_hand() is fitted  # no fit was made for it
    assert study.at(REWRITE, later, ZONE).chance_known.tolist() == after.chance_known.tolist()
    # a fit that holds the answer: it is not added a second time
    refitted = reader.learner()
    assert refitted is not fitted
    assert study.at(REWRITE, later, ZONE).learner_fingerprint == refitted.fingerprint


def test_a_moment_in_the_past_has_the_numbers_it_had_then(reader):
    now = read_first_section(reader)
    study = StudyNumbers(reader)
    then = study.at(REWRITE, now, ZONE)
    add_failed_test(reader, now + timedelta(days=1))
    events = whole_section_read(reader, reader.books()[REWRITE], 1)
    late = timedelta(days=2) + now - min(event.time for event in events)
    reader.reading_log.append(
        [event.model_copy(update={"time": event.time + late}) for event in events]
    )
    today = study.at(REWRITE, now + timedelta(days=3), ZONE)
    assert today.meetings_in_book[today.number(LAUGH)] == 0  # read past by now
    for numbers in (study, StudyNumbers(reader)):  # also when nothing was kept from then
        again = numbers.at(REWRITE, now, ZONE)
        for name in ("chance_known", "teaching_gain", "meetings_in_book"):
            assert getattr(again, name) == pytest.approx(getattr(then, name))
        assert (again.words, again.pace, again.seconds) == (then.words, then.pace, then.seconds)


def add_reading(reader: Reader, chapter: int, begin, looked_up: str | None = None) -> None:
    """A section on screen from `begin` for a minute: turned at its end, or with one word looked up
    then and not turned."""
    shown, end = whole_section_read(reader, reader.books()[REWRITE], chapter)
    if looked_up is not None:
        (word_id,) = [id_ for id_, lemma in shown.lemmas.items() if lemma == looked_up]
        end = end.model_copy(update={"kind": "tap", "word": word_id})
    times = (begin, begin + timedelta(minutes=1))
    reader.reading_log.append(
        [e.model_copy(update={"time": at}) for e, at in zip((shown, end), times, strict=True)]
    )


def add_card(reader: Reader, word: str, at, answer: str = PASS) -> None:
    """The first card of a word, in a block of its own."""
    log = StudyLog()
    log.start(at=at)
    log.answer(log.show(word, "teach", at), answer, at)
    (sight,) = log.state.answers_seen()
    log.write("first_sight", at, word=word, event=sight.id, read_without_lookup=0.4)
    reader.study_log.parent.mkdir(parents=True, exist_ok=True)
    for line in log.lines:
        append_jsonl(reader.study_log, line)


def assert_same(ours, theirs, where: str) -> None:
    """Two `WordNumbers`, or a value of theirs, in every field and to the last bit."""
    if isinstance(theirs, np.ndarray):
        np.testing.assert_array_equal(ours, theirs, where)
    elif isinstance(theirs, StrengthLearner):  # the fingerprint covers the fit and the evidence
        assert ours.fingerprint == theirs.fingerprint, where
    elif isinstance(theirs, (WordNumbers, ActionValue, TeachingCourse)):  # which hold arrays
        for field in fields(theirs):
            name = field.name
            assert_same(getattr(ours, name), getattr(theirs, name), f"{where}: {name}")
    else:
        assert ours == theirs, where


def test_kept_values_follow_everything_they_are_made_from(reader, coarse_new_card_forecasts):
    """One `StudyNumbers` that lives through all that changes the numbers, against a new one after
    each step. Every step changes what it is there for and, where that could hide a stale value,
    nothing else."""
    first_reading = read_first_section(reader)
    study, settings = StudyNumbers(reader), StudySettings()

    def numbers_after(step: str, now):
        kept = study.at(REWRITE, now, ZONE, settings)
        assert_same(kept, StudyNumbers(reader).at(REWRITE, now, ZONE, settings), step)
        return kept

    now = first_reading + timedelta(hours=1)
    before = numbers_after("the first section", now)

    add_reading(reader, 1, now)
    now += timedelta(hours=1)
    after = numbers_after("a new page", now)
    assert after.place != before.place and after.learner_fingerprint != before.learner_fingerprint

    # a word of the first section is looked up there now, and was met again since: the lookup
    # curve changes, and neither the place nor the pace
    before = after
    add_reading(reader, 0, now, looked_up="아이")
    now += timedelta(hours=1)
    after = numbers_after("a lookup on a page read before", now)
    assert after.lookup_curve != before.lookup_curve
    assert (after.texts, after.pace) == (before.texts, before.pace)

    add_failed_test(reader, now)
    now += timedelta(hours=1)
    before = numbers_after("an answer", now)

    reader.learner()
    after = numbers_after("a refit", now)
    assert after.fitted is not before.fitted

    before = after
    settings = StudySettings(outside_minutes_per_day=30.0)
    after = numbers_after("other minutes outside the app", now)
    assert (after.meetings_outside_per_day != before.meetings_outside_per_day).any()

    before, elsewhere = after, spelled("없는말")
    add_card(reader, elsewhere, now)
    now += timedelta(hours=1)
    after = numbers_after("a card of a word that is nowhere else", now)
    assert elsewhere not in before.words and after.chosen[after.number(elsewhere)]

    # the pace counts at least 7 days, then the days since the first reading, and 28 at most
    for days in (8, 29):
        before = after
        after = numbers_after(f"{days} days", first_reading + timedelta(days=days))
        assert after.pace != before.pace and after.texts == before.texts


def test_a_book_is_not_analysed_again_in_a_copy_of_the_data(reader, tmp_path, monkeypatch):
    now = read_first_section(reader)
    first = StudyNumbers(reader).at(REWRITE, now, ZONE)
    copy = tmp_path / "elsewhere"
    shutil.copytree(reader.settings.private_repo, copy, copy_function=shutil.copy)  # new times
    moved = Reader(replace(reader.settings, private_repo=copy))
    monkeypatch.setattr(moved, "placed_content_once", None)  # calling it raises
    assert StudyNumbers(moved).at(REWRITE, now, ZONE).teaching_gain == pytest.approx(
        first.teaching_gain
    )


def test_a_run_named_from_another_folder_is_found_beside_the_books(reader):
    file = reader.books()[REWRITE].parent / "rewrite.json"
    info = json.loads(file.read_text(encoding="utf-8"))
    private = reader.settings.private_repo
    here = private / "rewrites" / "story" / "reading"
    for elsewhere in ("data/external/rewrites/story/first", "/gone/rewrites/story/first"):
        file.write_text(json.dumps({**info, "run": elsewhere}), encoding="utf-8")
        assert run_directory(private, "story", "/no/such/run") == Path("/no/such/run")
        here.rename(here.with_name("first"))
        assert run_directory(private, "story", elsewhere) == here.with_name("first")
        assert words_ahead(StudyNumbers(reader))[-1] == (COME, 6)
        here.with_name("first").rename(here)


def test_the_place_in_the_source_counts_headings_and_scene_breaks():
    body = "하나\n\n아이가 왔다.\n\n☆ ☆ ☆\n\n아이가 크게 웃었다.\n\n* * *\n\n눈이 왔다."
    # the chapter's title 1, then 2 of prose, the marker 3, 3 of prose
    assert eojeol_read(body, "하나", 0) == 0
    assert eojeol_read(body, "하나", 2) == 3
    assert eojeol_read(body, "하나", 5) == 9


class View:
    """What the pace needs of a page view."""

    def __init__(self, at, eojeol, seconds):
        self.first_reading, self.completed_at, self.counted_groups = eojeol > 0, at, eojeol
        self.seconds_on_screen = seconds


def test_the_pace_by_hand():
    from study_lines import NOW

    views = [
        View(NOW, 500, 300.0),
        View(NOW + timedelta(days=9), 1500, 5000.0),  # left open: 600 s count
        View(NOW + timedelta(days=9), 0, 50.0),  # nothing new read
    ]
    pace = reading_pace(views, NOW + timedelta(days=10))
    assert pace == ReadingPace(200.0, 60 * 2000 / 900)
    assert reading_pace(views[:1], NOW + timedelta(days=1)).eojeol_per_day == 500 / LEAST_DAYS
    # the first view is out of the four weeks by now
    assert reading_pace(views, NOW + timedelta(days=36)).eojeol_per_day == pytest.approx(1500 / 28)
    assert reading_pace([], NOW).eojeol_per_day == FIRST_EOJEOL_PER_DAY
    assert pace.outside_eojeol_per_day(None) == 200.0
    assert pace.outside_eojeol_per_day(30) == pytest.approx(30 * 2000 / 15)
    with pytest.raises(ValueError):
        pace.outside_eojeol_per_day(-1)


def test_general_rates_recover_a_planted_curve_and_share_a_spelling_among_its_words(reader):
    ranks = np.arange(1, 20_001)
    planted = RankCurve(0.05, 5.0, 0.7)
    fitted = RankCurve.fit(ranks, planted.uses_per_eojeol(ranks) * 1e5, 100_000)
    for rank in (1, 30, 1000, 15_000):
        assert fitted.uses_per_eojeol(rank) == pytest.approx(
            planted.uses_per_eojeol(rank), rel=0.05
        )
    words = reader.lexicon(revision(reader.settings.lexicon)).words
    uses = Counter({SNOW: 5, EYE: 2, CHILD: 9})
    curve, rates = word_rates(uses, 100, {"눈": 50, "아이": 30, "웃다": 700, "없는말": 3}, words)
    together = float(curve.uses_per_eojeol(50))
    # the eye is the word code takes 눈 for: it counts one use more, 3 against 5
    assert rates[EYE] == pytest.approx(together * 3 / 8)
    assert rates[SNOW] == pytest.approx(together * 5 / 8)
    assert set(rates) == {EYE, SNOW, CHILD, LAUGH}
    with pytest.raises(ValueError, match="no word with a frequency rank"):
        RankCurve.fit(ranks, np.zeros(len(ranks)), 100)
