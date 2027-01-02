"""The study blocks of a reader of a small made-up book, from the button to the log and back."""

import json
import pickle
import zlib
from dataclasses import replace
from datetime import datetime, timedelta
from uuid import uuid4

import numpy as np
import pytest

from held_executor import HeldExecutor
from leveler.app.learner_fits import LearnerFits
from leveler.app.study_blocks import (
    PREPARING,
    READY,
    NotReady,
    StudyBlocks,
    StudyLogUnreadable,
)
from leveler.app.study_logs import MemoriesSoFar
from leveler.app.study_numbers import StudyNumbers
from leveler.app.study_replay import replay_block
from leveler.learner.quiz_types import SCREENS_WITH_REVEAL, SCREENS_WITHOUT_REVEAL
from leveler.learner.screen_times import ScreenTimes
from leveler.scheduling.fsrs7 import Grade, MemoryState, next_state, retrievability
from leveler.scheduling.knowledge_start import KnowledgeStart, after_untapped_reading
from leveler.stored import append_jsonl, read_jsonl
from leveler.study import review_load
from leveler.study.chance_known import counted_from, recall_now
from leveler.study.state import ACTION_REVIEW, Item, StudyState, count_lapses
from leveler.study.word_memory import FROM_CARD, FROM_READING, Step
from leveler.study.word_numbers import WordNumbers
from study_lines import FAIL, PASS, ZONE
from test_study_numbers import (  # noqa: F401
    LAUGH,
    START,
    answer_in_the_evening_and_the_morning,
    read_first_section,
    reader,
)
from test_word_record import REWRITE, whole_section_read


class Session:
    """A reader at the page, with a clock of its own."""

    def __init__(self, reader, now):  # noqa: F811
        self.reader, self.now = reader, now
        self.work = []  # what was started in the background and not done yet
        self.fits = reader.background.executor = HeldExecutor()  # and the reader's own
        self.blocks = self.server()

    def server(self) -> StudyBlocks:
        """A server started on the logs as they are."""
        return StudyBlocks(
            self.reader,
            now=lambda: self.now,
            new_seed=lambda: 7,
            in_background=self.work.append,
        )

    def prepare(self) -> None:
        assert self.blocks.readiness() == PREPARING
        self.work.pop()()
        assert self.blocks.readiness() == READY

    def times(self, item, seconds) -> ScreenTimes:
        at = self.now.isoformat()
        names = SCREENS_WITH_REVEAL if item.with_reveal else SCREENS_WITHOUT_REVEAL
        share = round(1000 * seconds / len(names))
        screens = [
            {
                "screen": name, "shown_at": at, "answered_at": at, "duration_ms": share,
                "choice": None, "hidden_ms": 0,
            }
            for name in names
        ]  # fmt: skip
        return ScreenTimes.from_dict(
            {"session_started_at": at, "time_zone": ZONE, "screens": screens}
        )

    def answer(self, step, answer=PASS, seconds=5.0):
        item = self.blocks.state.items[step.item.id]
        times = self.times(item, seconds)
        self.now += timedelta(seconds=seconds)
        second = answer if item.with_reveal else None
        return self.blocks.answer(item.id, answer, second, times)

    def memories(self) -> MemoriesSoFar:
        return self.blocks.numbers.logs.memories(self.now)

    def step_of(self, item: Item) -> Step:
        """What the answer to a card did to the memory of its word."""
        return self.memories().steps[item.event_id]

    def due(self, word: str) -> datetime:
        return self.blocks.numbers.at(REWRITE, self.now, ZONE).schedule[word].due

    def play(self, minutes, answers=lambda item: FAIL):
        """A whole block; its id."""
        step = self.blocks.start(minutes, ZONE)
        block = self.blocks.state.open_block()
        while step.item is not None:
            step = self.answer(step, answers(self.blocks.state.items[step.item.id]))
        return block


@pytest.fixture
def session(reader, coarse_new_card_forecasts) -> Session:  # noqa: F811
    session = Session(reader, read_first_section(reader) + timedelta(hours=1))
    session.prepare()
    return session


def lines(session, kind=None):
    return [
        line
        for line in read_jsonl(session.reader.study_log)
        if kind is None or line["kind"] == kind
    ]


def test_a_block_cannot_be_opened_before_the_numbers_are_made(reader):  # noqa: F811
    session = Session(reader, read_first_section(reader) + timedelta(hours=1))
    with pytest.raises(NotReady, match=PREPARING):
        session.blocks.start(5, ZONE)
    assert session.blocks.overview(ZONE)["due_today"] is None
    assert len(session.work) == 1  # asked twice, started once
    session.work.pop()()
    assert session.blocks.overview(ZONE)["due_today"] == 0
    assert session.blocks.start(5, ZONE).item is not None


def test_the_numbers_are_made_again_when_another_book_is_read(session):
    from test_word_record import SNOW  # noqa: F401  (the other book's words are in the lexicon)

    events = whole_section_read(session.reader, session.reader.books()["other"], 0)
    late = session.now - min(event.time for event in events)
    session.reader.reading_log.append(
        [event.model_copy(update={"time": event.time + late}) for event in events]
    )
    session.now += timedelta(hours=1)
    session.prepare()
    session.blocks.start(5, ZONE)
    assert lines(session, "block_start")[-1]["book"] == "other"


def test_everything_a_choice_was_made_from_is_in_the_log(session):
    block = session.play(2)
    shown = lines(session, "item_shown")
    assert {line["action"] for line in shown} >= {"test", "teach"}
    for line in shown:
        assert 0 < line["chance"] <= 1 and line["front"]["text"] and line["reason"]
        assert {"chance_known", "gain", "seconds", "next_meetings"} <= set(line["forecast"])
        assert {"fit", "learner", "texts", "tables"} == set(line["model"])
        assert (line["back"] is None) == (line["action"] == "test")
    tests = [line for line in shown if line["reason"] == "best_first" and line["action"] == "test"]
    assert all(line["hold_back"]["chance"] == 0.1 for line in tests)
    start, end = lines(session, "block_start")[0], lines(session, "block_end")[0]
    assert start["seed"] == "7" and start["settings"]["desired_retention"] == 0.8
    assert end["seconds"] == block.seconds_spent() and sum(end["answered"].values()) == end["items"]


def test_the_state_after_a_restart_is_the_same_and_the_choices_replay(session):
    block = session.play(3)
    again = session.server()
    memories = session.memories().memories
    assert set(session.blocks.state.cards) <= set(memories)
    assert again.numbers.logs.memories(session.now).memories == memories
    choices = replay_block(session.reader, block.id)
    assert len(choices) == len(block.items) + 1  # and its end
    assert all(choice.same and choice.fit_kept and choice.same_texts for choice in choices)
    assert all(choice.same_evidence for choice in choices)
    with pytest.raises(KeyError):
        replay_block(session.reader, "no such block")
    # a block carried over from the earlier log names no model
    kept = [{k: v for k, v in line.items() if k != "model"} for line in lines(session)]
    session.reader.study_log.unlink()
    for line in kept:
        append_jsonl(session.reader.study_log, line)
    with pytest.raises(ValueError, match="was carried over"):
        replay_block(session.reader, block.id)


@pytest.fixture
def lines_taken(monkeypatch) -> list[dict]:
    """Every line that is taken into a state of the blocks, by whichever part of the app."""
    taken, apply = [], StudyState.apply

    def counted(state, line):
        taken.append(line)
        apply(state, line)

    monkeypatch.setattr(StudyState, "apply", counted)
    return taken


def test_an_answer_takes_in_its_own_lines_alone(session, lines_taken, monkeypatch):
    session.play(3)
    session.now += timedelta(days=1)
    step = session.blocks.start(5, ZONE)
    monkeypatch.setattr("leveler.stored.complete_lines", None)  # nor is anything read back
    while step.item is not None:
        lines_taken.clear()
        path = session.reader.study_log
        before = path.stat().st_size
        step = session.answer(step, FAIL)
        with path.open("rb") as file:
            file.seek(before)
            added = [json.loads(line) for line in file]
        assert added and lines_taken == added and step.trouble is None


def test_the_blocks_and_the_numbers_go_by_one_state(session, lines_taken):
    session.play(3)
    study = session.blocks.numbers.logs.study
    assert session.blocks.state is study.current().state
    cards = session.blocks.numbers.logs.cards
    whole = StudyState.from_log(session.reader.study_log)
    assert vars(session.blocks.state) == vars(cards(session.now).state) == vars(whole)
    # a line that another program adds reaches both, and is all that is read
    lines_taken.clear()
    word = next(iter(session.blocks.state.cards))
    repair = {
        "id": "repair", "kind": "card_repair", "time": session.now.isoformat(), "word": word,
        "word_after": word, "gloss": "g", "answers_left_out": [], "closed": True,
    }  # fmt: skip
    append_jsonl(session.reader.study_log, repair)
    assert word in session.blocks.state.closed and word in cards(session.now).state.closed
    assert lines_taken == [repair]


def test_the_numbers_are_computed_once_for_each_decision(session, monkeypatch):
    asked, at = [], session.blocks.numbers.at

    def counted(*arguments, **named):
        asked.append(arguments)
        return at(*arguments, **named)

    monkeypatch.setattr(session.blocks.numbers, "at", counted)

    def in_one_go(work, *arguments):
        asked.clear()
        step = work(*arguments)
        assert len(asked) == 1
        return step

    step = in_one_go(session.blocks.start, 5, ZONE)  # two items, and what is due
    assert step.next_item is not None
    for _ in range(3):
        step = in_one_go(session.answer, step, FAIL)
    # two items answered while nothing could be decided: the next two at once
    monkeypatch.setattr(session.blocks, "readiness_for", lambda book: PREPARING)
    session.answer(step, FAIL)
    held = session.blocks.state.items[step.next_item.id]
    second = FAIL if held.with_reveal else None
    assert session.blocks.answer(held.id, FAIL, second, session.times(held, 5)).preparing
    monkeypatch.setattr(session.blocks, "readiness_for", lambda book: READY)
    step = in_one_go(session.blocks.current)
    assert step.item is not None and step.next_item is not None


def reading_forecast(numbers: WordNumbers, word: str) -> float:
    """The chance that the word is read without a lookup, by the numbers."""
    return numbers.read_without_lookup[numbers.rows[word]]


def first_card_without_a_memory(session) -> Item:
    """The first card of a word whose answer the reader had seen nowhere before."""
    cards = session.blocks.state.cards.values()
    return next(card.answers[0] for card in cards if card.answers[0].shown["memory"] is None)


def forecast_of_start(session, first: Item) -> float:
    """The logged forecast that the memory of a word started from whose first sight was the failed
    card `first`; the memory is that of one failed first review from there."""
    forecast = session.blocks.state.first_sights[first.word, first.event_id]
    step = session.step_of(first)
    assert step.recall is None
    assert step.state == KnowledgeStart(**START).first_state(Grade.AGAIN, forecast)
    return forecast


def test_a_failed_test_lowers_the_start_of_the_card_through_the_forecast_alone(session):
    session.play(3)
    state = session.blocks.state
    first = first_card_without_a_memory(session)
    test = state.tests[first.word][-1]
    # the word is not asked before the numbers hold its test
    assert test.answered_at <= first.shown_at
    without_the_test = test.shown["forecast"]["read_without_lookup"]
    forecast = forecast_of_start(session, first)
    assert forecast < without_the_test
    # nothing was seen of the word between the choice and the answer
    assert first.shown["forecast"]["read_without_lookup"] == pytest.approx(forecast)
    before = KnowledgeStart(**START).first_state(Grade.AGAIN, without_the_test)
    assert session.step_of(first).state.stability < before.stability


def test_teaching_is_planned_with_the_forecast_the_card_starts_from(session):
    session.play(3)
    state = session.blocks.state
    first = first_card_without_a_memory(session)
    word, test = first.word, state.tests[first.word][-1]
    # as when the word waited to be taught
    planned = session.blocks.numbers.at(REWRITE, first.shown_at, ZONE)
    row = planned.rows[word]
    new_card = review_load.NewCardForecast.of(
        KnowledgeStart(**START), planned.seconds, 21, 0.8, planned.correction
    )
    chance = planned.chance_known[[row]]

    def costs(forecast: float) -> list[float]:
        """The seconds of each coming day, those of the first week, and those of a test: what the
        rule for the coming days and the values of teaching and testing are made from."""
        forecasts = np.array([forecast])
        days = new_card.seconds(forecasts, chance)
        failed = review_load.first_week(new_card.after(False, forecasts))
        a_test = planned.seconds.test + (1 - chance) * failed
        return [*days[0], *review_load.first_week(days), *a_test]

    used = [
        *planned.new_card_seconds[row],
        planned.teaching.seconds[row],
        planned.test.seconds[row],
    ]
    assert used == pytest.approx(costs(forecast_of_start(session, first)), rel=1e-9)
    # which the forecast of before the test would not give
    assert used != pytest.approx(costs(test.shown["forecast"]["read_without_lookup"]), rel=1e-6)


@pytest.mark.parametrize("looked_up", [True, False])
def test_a_reading_between_a_test_and_the_card(session, looked_up):
    """A lookup shows the answer: the memory starts there and the first card is its next review. A
    reading without a tap shows nothing: the memory starts at the card, from a higher forecast."""
    session.blocks.settings.change({"held_back_share": 0.0, "random_test_share": 0.0})
    step, word = session.blocks.start(4, ZONE), None
    while word != LAUGH:  # it fails its test and the reader stops there
        word = session.blocks.state.items[step.item.id].word
        step = session.answer(step, FAIL)
    session.blocks.leave(step.item.id, answered=False)
    readings_before = session.reader.reading_log.path.read_bytes()
    read_second_section(session, looked_up="웃" if looked_up else None)
    session.play(4)
    shown = [item for item in session.blocks.state.items.values() if item.word == LAUGH]
    assert [item.action for item in shown[:2]] == ["test", "teach"]
    first = shown[1]
    if looked_up:
        steps = session.memories().memories[LAUGH].steps
        assert [step.event.source for step in steps[:2]] == [FROM_READING, FROM_CARD]
        assert steps[1].event.id == first.event_id and 0 < steps[1].recall < 1
        assert first.shown["memory"]["stability"] == steps[0].state.stability
        return
    forecast = forecast_of_start(session, first)
    # the same moment, had the section not been read
    fitted = session.blocks.numbers.at(REWRITE, first.shown_at, ZONE).fitted
    session.reader.reading_log.path.write_bytes(readings_before)
    unread = StudyNumbers(session.reader).at(REWRITE, first.shown_at, ZONE, fitted=fitted)
    assert forecast > reading_forecast(unread, LAUGH)


@pytest.mark.parametrize("place", ["on show", "ahead"])
@pytest.mark.parametrize("way_back", ["go on", "answer", "restart and answer"])
def test_a_lookup_while_a_block_is_left_open_is_one_more_event(session, place, way_back):
    """The reader goes away from an open block without Stop, looks the word up in the book, and
    comes back to the first card of it that was chosen before."""
    session.blocks.settings.change({"held_back_share": 0.0})
    step = session.blocks.start(15, ZONE)
    block = session.blocks.state.open_block()

    def is_the_first_card(shown) -> bool:
        item = session.blocks.state.items[shown.id] if shown else None
        return item is not None and (item.word, item.action) == (LAUGH, "teach")

    while not is_the_first_card(step.item if place == "on show" else step.next_item):
        step = session.answer(step, FAIL)
    chosen = step.item if place == "on show" else step.next_item
    read_second_section(session, looked_up="웃")
    if way_back == "go on":
        step = session.blocks.current()
    elif way_back == "restart and answer":
        session.blocks = session.server()
        session.reader.last_learner, session.reader.fitted = None, False
    if place == "ahead":
        assert step.next_item.id == chosen.id
        session.answer(step, FAIL)
    first = session.blocks.state.items[chosen.id]
    session.blocks.answer(chosen.id, FAIL, FAIL, session.times(first, 5))
    if way_back == "restart and answer":
        assert session.reader.last_learner is None  # no answer waited for a fit
        session.prepare()
    session.blocks.current()

    def steps(blocks) -> list[Step]:
        return list(blocks.numbers.logs.memories(session.now).memories[LAUGH].steps)

    lookup, card = steps(session.blocks)
    assert (lookup.event.source, card.event.source) == (FROM_READING, FROM_CARD)
    # what a word looked up and then reviewed has, whatever was planned in between
    q = session.blocks.state.first_sights[LAUGH, lookup.event.id]
    assert lookup.state == KnowledgeStart(**START).first_state(Grade.AGAIN, q)
    elapsed = (first.answered_at - lookup.event.at).total_seconds() / 86400
    assert card.state == next_state(lookup.state, elapsed, Grade.AGAIN)
    assert steps(session.server()) == [lookup, card]
    choices = replay_block(session.reader, block.id)
    assert choices and all(choice.same for choice in choices)
    # a changed answer is another review of the same memory
    at = session.now.isoformat()
    session.blocks.correct(first.id, "answer", PASS, 1, at)
    session.blocks.correct(first.id, "self_grade", PASS, 2, at)
    assert session.step_of(first).state == next_state(lookup.state, elapsed, Grade.GOOD)


def test_a_tap_gives_a_memory_and_no_review(session):
    """A word looked up while reading has a memory; the blocks plan nothing for it until they
    choose it, which they can do without a test."""
    session.blocks.settings.change({"held_back_share": 0.0, "random_test_share": 0.0})
    before = session.blocks.numbers.at(REWRITE, session.now, ZONE)
    assert not before.has_memory[before.rows[LAUGH]]
    read_second_section(session, looked_up="웃")
    overview = session.blocks.overview(ZONE)
    numbers = session.blocks.numbers.at(REWRITE, session.now, ZONE)
    row = numbers.rows[LAUGH]
    assert numbers.has_memory[row] and not numbers.chosen[row] and LAUGH not in numbers.schedule
    assert (overview["cards"], overview["due_today"]) == (0, 0)
    assert not any(overview["coming_days_seconds"])
    # a tap is no pass: its chance is still the learner model's, with the tap as evidence
    learner = numbers.learner
    models = learner.recall([LAUGH], [learner.source.features_of_word(LAUGH)])[0]
    assert numbers.chance_known[row] == pytest.approx(models)
    assert models < before.chance_known[before.rows[LAUGH]]
    session.play(4)
    shown = [item for item in session.blocks.state.items.values() if item.word == LAUGH]
    assert shown[0].action == "teach" and not session.blocks.state.tests.get(LAUGH)
    assert session.step_of(shown[0]).recall is not None
    assert LAUGH in session.blocks.numbers.at(REWRITE, session.now, ZONE).schedule


def test_a_reading_that_reaches_the_server_late_changes_the_memory_as_if_it_had_been_there(
    no_recall_correction, session
):
    session.blocks.settings.change({"held_back_share": 0.0})
    session.play(4)
    assert LAUGH in session.blocks.state.cards
    session.now += timedelta(days=1)
    before_reading = session.now
    read_second_section(session, looked_up="웃")
    pages = session.reader.reading_log.path.read_bytes()
    in_order = session.memories().memories[LAUGH]
    # the phone was offline: the same pages arrive after another block
    session.reader.reading_log.path.write_bytes(b"")
    session.now = before_reading + timedelta(days=3)
    session.play(3)
    without = session.memories().memories[LAUGH]
    session.reader.reading_log.path.write_bytes(pages)
    late = session.memories().memories[LAUGH]
    later_cards = [s.event for s in without.steps if s.event.at > in_order.steps[-1].event.at]
    assert [s.event for s in late.steps] == [*(s.event for s in in_order.steps), *later_cards]
    assert late.steps[: len(in_order.steps)] == in_order.steps
    assert late == session.server().numbers.logs.memories(session.now).memories[LAUGH]


def test_a_test_moves_the_chance_known_of_its_word(session):
    session.blocks.settings.change({"held_back_share": 0.0})
    step = session.blocks.start(5, ZONE)
    item = session.blocks.state.items[step.item.id]
    session.answer(step, FAIL)
    after = session.blocks.numbers.at(REWRITE, session.now, ZONE)
    assert after.chance_known[after.rows[item.word]] < item.shown["forecast"]["chance_known"]
    settings = session.blocks.settings.load()
    assert session.blocks.state.standing(item.word, session.now, settings).kind == "pool"


def test_the_blocks_and_their_replay_go_by_the_study_days_of_the_readers_time_zone(
    session, monkeypatch
):
    morning = answer_in_the_evening_and_the_morning(session.reader, [LAUGH], session.now)
    session.now = morning + timedelta(hours=1)

    def record(numbers: StudyNumbers) -> list[WordNumbers]:
        """All that these numbers are asked for from now on."""
        moments, at = [], numbers.at

        def recorded(*arguments, **named):
            moments.append(at(*arguments, **named))
            return moments[-1]

        monkeypatch.setattr(numbers, "at", recorded)
        return moments

    def check(moments: list[WordNumbers]) -> None:
        """In each the word has its recall, which the model's chance is not."""
        assert moments
        for moment in moments:
            recall = recall_now(moment.memories[LAUGH], moment.at)
            assert moment.chance_known[moment.rows[LAUGH]] == pytest.approx(recall)
            features = [moment.learner.source.features_of_word(LAUGH)]
            assert moment.learner.recall([LAUGH], features)[0] != pytest.approx(recall, abs=0.01)
        moments.clear()

    moments = record(session.blocks.numbers)
    session.blocks.overview(ZONE)
    check(moments)
    step = session.blocks.start(5, ZONE)
    check(moments)
    session.answer(step, FAIL)  # in the open block
    check(moments)
    replayed = StudyNumbers(session.reader)
    moments = record(replayed)
    assert replay_block(session.reader, session.blocks.state.open_block().id, replayed)
    check(moments)


def test_a_review_logs_the_recall_of_its_memory_also_for_a_word_never_passed(
    no_recall_correction, session
):
    session.play(4)  # every answer fails
    session.now += timedelta(days=1)
    block = session.play(4)
    review = next(item for item in block.items if item.action == ACTION_REVIEW)
    assert counted_from(session.memories().memories[review.word], ZONE) is None
    logged, memory = review.shown["forecast"], review.shown["memory"]
    state = MemoryState(memory["stability"], memory["difficulty"], memory["stability_fast"])
    elapsed = review.shown_at - datetime.fromisoformat(memory["last_review"])
    recall = retrievability(state, elapsed / timedelta(days=1))
    assert logged["chance_known"] == pytest.approx(recall)
    numbers = session.blocks.numbers.at(REWRITE, review.shown_at, ZONE)
    assert numbers.chance_known[numbers.rows[review.word]] != pytest.approx(recall)


def test_a_card_that_fails_too_often_is_dropped(no_recall_correction, session):
    session.blocks.settings.change({"leech_lapses": 2})
    session.play(3)
    word = next(iter(session.blocks.state.cards))
    for _ in range(12):
        if word not in session.blocks.state.cards:
            break
        session.now = max(session.now, session.due(word)) + timedelta(days=1)
        session.play(3)
    dropped = [line for line in lines(session, "answer") if line.get("dropped")]
    assert word in {line["word"] for line in dropped} and dropped[0]["lapses"] == 2
    assert word in session.blocks.state.dropped


def test_a_reading_without_a_lookup_is_a_part_of_a_review(session):
    session.blocks.settings.change({"held_back_share": 0.0})
    session.play(4)
    assert LAUGH in session.blocks.state.cards  # it stands in the second section
    before = session.memories().memories[LAUGH]
    read_second_section(session)
    after = session.memories().memories[LAUGH]
    assert after.steps[:-1] == before.steps and after.steps[-1].event.grade is None
    read_at = after.steps[-1].event.at
    expected = after_untapped_reading(before.state, before.last_review, read_at)
    assert (after.state, after.last_review) == expected


def read_second_section(session, looked_up: str | None = None) -> None:
    """The second section, which holds LAUGH, read a day later; five minutes after it. `looked_up`:
    how the word that is tapped on the page begins."""
    events = whole_section_read(session.reader, session.reader.books()[REWRITE], 1)
    if looked_up is not None:
        shown, advance = events
        (position,) = [id_ for id_, text in shown.surfaces.items() if text.startswith(looked_up)]
        when = {"time": advance.time - timedelta(seconds=30), "elapsed_ms": 30_000}
        tap = {"id": uuid4(), "kind": "tap", "word": position, **when}
        events = [shown, advance.model_copy(update=tap), advance]
    late = session.now + timedelta(days=1) - min(event.time for event in events)
    moved = [event.model_copy(update={"time": event.time + late}) for event in events]
    session.reader.reading_log.append(moved)
    session.now = max(event.time for event in moved) + timedelta(minutes=5)


@pytest.mark.parametrize("way_back", ["go on", "answer", "restart and answer"])
def test_a_reading_in_the_middle_of_a_block_reaches_the_memories_before_the_next_choice(
    session, way_back
):
    """The reader leaves an open block, reads, and comes back to it: by "Go on", on a page that was
    never closed, or after a restart of the server."""
    session.blocks.settings.change({"held_back_share": 0.0})
    session.play(4)
    session.now += timedelta(days=1)
    step = session.answer(session.blocks.start(15, ZONE))
    block = session.blocks.state.open_block()
    before = session.memories().memories[LAUGH]
    read_second_section(session)
    if way_back == "restart and answer":
        session.blocks = session.server()
        session.prepare()
    if way_back == "go on":
        step = session.blocks.current()
    else:
        step = session.answer(step)
    while step.item is not None:
        step = session.answer(step)
    session.play(3)
    steps = session.memories().memories[LAUGH].steps
    readings = [step.event for step in steps if step.event.source == FROM_READING]
    assert len(readings) == 1  # once, however often the logs were read
    assert [step.event.at for step in steps] == sorted(step.event.at for step in steps)
    assert before.steps[-1].event.at < readings[0].at
    # and the choices after it were made from it
    later = [x for x in lines(session, "item_shown") if x["word"] == LAUGH and x["memory"]]
    for line in later:
        so_far = [s for s in steps if s.event.at <= datetime.fromisoformat(line["time"])]
        assert line["memory"]["stability"] == so_far[-1].state.stability
    choices = replay_block(session.reader, block.id)
    assert choices and all(choice.same for choice in choices)


def test_readings_that_cannot_be_read_cost_no_answer(session, monkeypatch):
    step = session.blocks.start(5, ZONE)
    with monkeypatch.context() as broken:
        broken.setattr(session.blocks.numbers.logs, "reading", lambda now: 1 / 0)
        for held in (step.item, step.next_item):
            item = session.blocks.state.items[held.id]
            second = FAIL if item.with_reveal else None
            told = session.blocks.answer(item.id, FAIL, second, session.times(item, 5))
    assert len(lines(session, "answer")) == 2 and "ZeroDivisionError" in told.trouble
    assert session.blocks.current().item is not None


def test_a_first_sight_taken_in_while_the_numbers_are_made_is_logged_once(session, monkeypatch):
    """A request takes the sight in between the slow part of a preparation and its own turn."""
    session.blocks.settings.change({"held_back_share": 0.0})
    step = session.blocks.start(15, ZONE)
    read_second_section(session, looked_up="웃")
    blocks, logs = session.blocks, session.blocks.numbers.logs
    memories, requests = logs.memories, [lambda: session.answer(step, FAIL)]

    def slow(now):
        found = memories(now)
        if requests:
            session.now += timedelta(seconds=5)
            requests.pop()()
        return found

    monkeypatch.setattr(logs, "memories", slow)
    blocks._prepare(blocks.book_being_read(), ("another book",))
    assert not requests and blocks.failure is None
    assert [x["word"] for x in lines(session, "first_sight")].count(LAUGH) == 1
    # nor is it logged again when the server's clock is set back to before the line
    blocks.take_in_first_sights(
        session.now - timedelta(seconds=30), session.reader.learner_at_hand()
    )
    assert [x["word"] for x in lines(session, "first_sight")].count(LAUGH) == 1
    assert LAUGH in {word for word, _ in session.server().state.first_sights}


def test_a_line_the_state_refuses_never_reaches_the_log(session):
    session.play(2)
    before = lines(session)
    sight = lines(session, "first_sight")[-1]
    with pytest.raises(ValueError, match="taken in twice"):
        session.blocks.write(
            "first_sight", session.now, word=sight["word"], event=sight["event"],
            read_without_lookup=0.5,
        )  # fmt: skip
    assert lines(session) == before
    assert session.blocks.state.first_sights == session.server().state.first_sights


def test_an_answer_that_could_not_be_written_can_be_sent_again(session, monkeypatch):
    step = session.blocks.start(15, ZONE)
    with monkeypatch.context() as full_disk:
        full_disk.setattr("leveler.stored.append_jsonl", lambda *_: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            session.answer(step, FAIL)
    assert not session.blocks.state.items[step.item.id].done
    session.answer(step, FAIL)
    assert len(lines(session, "answer")) == 1


def test_tests_and_first_cards_reach_the_knowledge_model_and_later_answers_do_not(session):
    """The model of the reader, the retelling and the numbers is fitted on them (decision of
    2026-12-28: a card's first showing and the tests; reviews stay with FSRS)."""
    before = session.reader.learner()
    session.blocks.settings.change({"held_back_share": 0.0})
    session.play(4)
    given = lines(session, "answer")
    evidence = [line for line in given if line["action"] in ("test", "teach")]
    assert {line["action"] for line in given} == {"test", "teach", "review"}
    assert all(line["evidence_in"] is None for line in given if line["action"] == "review")
    after = session.reader.learner()
    assert after.quiz_count == before.quiz_count + len(evidence)
    assert after.fingerprint != before.fingerprint


def test_an_answer_sent_twice_counts_once_and_a_correction_computes_the_card_again(session):
    step = session.blocks.start(5, ZONE)
    first = step.item.id
    item = session.blocks.state.items[first]
    times = session.times(item, 5)
    session.blocks.answer(first, FAIL, None, times)
    count = len(lines(session, "answer"))
    session.blocks.answer(first, FAIL, None, times)
    with pytest.raises(ValueError, match="answered already"):
        session.blocks.answer(first, PASS, None, times)
    assert len(lines(session, "answer")) == count and item.answer == FAIL
    with pytest.raises(ValueError, match="unknown answer"):
        step = session.blocks.current()
        session.blocks.answer(step.item.id, "maybe", None, times)
    # play on until a card is answered
    step = session.blocks.current()
    while session.blocks.state.items[step.item.id].action == "test":
        step = session.answer(step, FAIL)
    card_item = session.blocks.state.items[step.item.id]
    session.answer(step, PASS)
    good = session.due(card_item.word)
    now = session.now.isoformat()
    session.blocks.correct(card_item.id, "self_grade", "unknown", 1, now)
    assert card_item.grade == Grade.AGAIN and session.due(card_item.word) < good
    session.blocks.correct(card_item.id, "self_grade", "unknown", 1, now)  # sent twice
    assert len(lines(session, "answer_correction")) == 1


def test_leaving_ends_the_block_and_forgets_the_item_ahead(session):
    step = session.answer(session.blocks.start(15, ZONE))
    assert step.next_item is not None and step.progress["block_seconds"] == 5
    left = session.blocks.leave(step.item.id, answered=False)
    assert left.item is None and session.blocks.current().item is None
    end = lines(session, "block_end")[-1]
    assert (end["reason"], end["items"]) == ("left_by_reader", 2)
    assert step.next_item.id not in session.blocks.state.items


def test_opening_a_block_ends_one_that_was_left_open(session):
    session.blocks.start(15, ZONE)
    session.blocks.start(5, ZONE)
    assert [line["reason"] for line in lines(session, "block_end")] == ["another_block_started"]
    with pytest.raises(ValueError, match="takes up to"):
        session.blocks.start(0, ZONE)


def test_after_a_restart_no_request_waits_for_the_numbers(session):
    step = session.blocks.start(15, ZONE)
    session.blocks = session.server()
    # the page holds the item on show and the one after it: both can be answered
    for held in (step.item, step.next_item):
        item = session.blocks.state.items[held.id]
        answered = session.blocks.answer(item.id, PASS, None, session.times(item, 5))
        assert item.done
    assert answered.item is None and answered.preparing
    assert not answered.to_dict()["done"] and answered.to_dict()["preparing"]
    assert session.blocks.current().preparing and len(session.work) == 1
    session.work.pop()()
    going_on = session.blocks.current()
    assert going_on.item is not None and not going_on.preparing


def test_an_answer_is_kept_when_the_numbers_cannot_be_made(session, monkeypatch):
    step = session.blocks.start(15, ZONE)
    session.blocks = session.server()
    monkeypatch.setattr(session.blocks.numbers, "at", lambda *_: 1 / 0)
    item = session.blocks.state.items[step.item.id]
    session.blocks.answer(item.id, PASS, None, session.times(item, 5))
    session.work.pop()()
    second = session.blocks.state.items[step.next_item.id]
    # the page is told, and asks again: a failed request would be sent again without end
    step = session.blocks.answer(second.id, PASS, None, session.times(second, 5))
    trouble = step.to_dict()["trouble"]
    assert step.preparing and "could not be made (ZeroDivisionError: " in trouble
    assert second.done and len(lines(session, "answer")) == 2
    assert session.blocks.current().trouble is None and len(session.work) == 1  # tried again


def test_both_logs_with_the_same_answers_raise(session):
    session.play(2)
    now = session.now.isoformat()
    line = {"id": "x", "kind": "carried_over", "time": now}
    line["earlier_log"] = "earlier.jsonl"
    append_jsonl(session.reader.study_log, line)
    session.reader.block_answers()  # the earlier log is not there
    session.reader.study_log.with_name("earlier.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(StudyLogUnreadable, match="already holds the answers"):
        session.server().current()
    session.reader.load_block_answers.cache_clear()
    with pytest.raises(ValueError, match="already holds the answers"):
        session.reader.block_answers()


def test_a_passed_review_never_drops_a_card(no_recall_correction, session):
    session.blocks.settings.change({"leech_lapses": 100, "held_back_share": 0.0})
    session.play(3)
    word, card = next(iter(session.blocks.state.cards.items()))
    while count_lapses(card.results) < 2:
        session.now = max(session.now, session.due(word)) + timedelta(days=1)
        session.play(3)
    session.blocks.settings.change({"leech_lapses": 2})
    session.now = max(session.now, session.due(word)) + timedelta(days=1)
    answers = len(card.answers)
    session.play(3, answers=lambda item: PASS)
    assert len(card.answers) > answers and word in session.blocks.state.cards


# ---- the fit of the learner model ---------------------------------------------------------------


def fits_named(session, block_id: str) -> list[str]:
    """The fit each item of the block was chosen with."""
    shown = lines(session, "item_shown")
    return [line["model"]["fit"] for line in shown if line["block"] == block_id]


@pytest.mark.parametrize("way", ["by a rule", "left", "replaced"])
def test_the_end_of_a_block_starts_a_fit_that_the_next_block_chooses_with(session, way):
    before = session.reader.learner_at_hand()
    if way == "by a rule":
        session.play(2)
    else:
        step = session.answer(session.blocks.start(15, ZONE), FAIL)
        assert not session.fits.held  # none during a block
        if way == "left":
            session.blocks.leave(step.item.id, answered=False)
        else:
            session.blocks.start(5, ZONE)
            # the block that replaces it opens without waiting, and keeps the fit it has
            replacing = session.blocks.state.open_block()
            assert set(fits_named(session, replacing.id)) == {before.fingerprint}
    assert len(session.fits.held) == 1
    assert session.reader.learner_at_hand() is before  # the reply did not wait for it
    session.fits.run()
    after = session.reader.learner_at_hand()
    evidence = [line for line in lines(session, "answer") if line["action"] != "review"]
    assert after.quiz_count == before.quiz_count + len(evidence)
    session.blocks.start(5, ZONE)
    following = session.blocks.state.open_block()
    assert fits_named(session, following.id)[0] == after.fingerprint != before.fingerprint


def test_blocks_that_end_before_a_fit_has_started_share_one(session):
    for _ in range(2):
        step = session.answer(session.blocks.start(15, ZONE), FAIL)
        session.blocks.leave(step.item.id, answered=False)
    assert len(session.fits.held) == 1
    session.fits.run()
    assert session.reader.learner_at_hand() is session.reader.learner()  # nothing is left to fit


@pytest.mark.parametrize("restarted", [False, True])
def test_a_block_keeps_its_fit_when_the_model_is_fitted_during_it(session, restarted):
    step = session.blocks.start(4, ZONE)
    block = session.blocks.state.open_block()
    first = session.reader.learner_at_hand()
    for _ in range(2):
        step = session.answer(step, FAIL)
    if restarted:
        session.blocks = session.server()
    session.reader.learner()  # as a page that is opened has it fitted
    assert session.reader.learner_at_hand().fingerprint != first.fingerprint
    if restarted:
        session.prepare()
    shown_before = len(fits_named(session, block.id))
    while step.item is not None:
        step = session.answer(step, FAIL)
    fits = fits_named(session, block.id)
    assert len(fits) > shown_before and set(fits) == {first.fingerprint}
    choices = replay_block(session.reader, block.id)
    assert choices and all(choice.same and choice.fit_kept for choice in choices)


def as_by_another_model_version(fits: LearnerFits, fingerprint: str) -> None:
    """Keep the fit as one of a model version with two lexical coefficients fewer."""
    path = fits.path(fingerprint)
    fit, *rest = pickle.loads(zlib.decompress(path.read_bytes()))
    fit = replace(fit, coefficients=fit.coefficients[:-2])
    path.write_bytes(zlib.compress(pickle.dumps((fit, *rest))))


def test_a_block_opened_by_another_model_version_goes_on_with_the_fit_at_hand(session, caplog):
    step = session.answer(session.blocks.start(4, ZONE), FAIL)
    block = session.blocks.state.open_block()
    first = session.reader.learner_at_hand().fingerprint
    session.blocks = session.server()
    as_by_another_model_version(session.blocks.fits, first)
    at_hand = session.reader.learner().fingerprint
    session.prepare()
    shown_before = len(fits_named(session, block.id))
    while step.item is not None:
        step = session.answer(step, FAIL)
        assert step.trouble is None
    fits = fits_named(session, block.id)
    assert set(fits[:shown_before]) == {first} and set(fits[shown_before:]) == {at_hand}
    assert "cannot be used: the kept fit" in caplog.text
    with pytest.raises(ValueError, match=f"the kept fit {first} is of another version"):
        replay_block(session.reader, block.id)


def test_a_block_whose_fit_is_lost_goes_on_with_the_one_at_hand(session, caplog):
    step = session.answer(session.blocks.start(4, ZONE), FAIL)
    block = session.blocks.state.open_block()
    first = session.reader.learner_at_hand().fingerprint
    session.blocks = session.server()
    session.blocks.fits.path(first).unlink()
    at_hand = session.reader.learner().fingerprint
    session.prepare()
    shown_before = len(fits_named(session, block.id))
    while step.item is not None:
        step = session.answer(step, FAIL)
        assert step.trouble is None
    fits = fits_named(session, block.id)
    assert set(fits[:shown_before]) == {first} and set(fits[shown_before:]) == {at_hand}
    assert "is not kept" in caplog.text


def test_a_block_that_adds_no_evidence_fits_nothing(session, monkeypatch):
    session.play(3)
    session.fits.run()
    fitted = session.reader.learner_at_hand()
    monkeypatch.setattr("leveler.app.reader.current_strength", lambda *_: 1 / 0)
    session.now += timedelta(days=3)
    step = session.blocks.start(5, ZONE)
    assert session.blocks.state.items[step.item.id].action == "review"  # no evidence for the model
    step = session.answer(step, PASS)
    session.blocks.leave(step.item.id, answered=False)
    monkeypatch.setattr("traceback.print_exc", lambda: pytest.fail("a fit was started"))
    session.fits.run()
    assert session.reader.learner_at_hand() is fitted


def test_the_numbers_with_the_new_fit_are_made_before_the_next_block_opens(session):
    session.play(3)
    session.fits.run()
    numbers = session.blocks.numbers
    made_once = (  # everything that depends on the fit, and the words it is for
        numbers._vocabulary, numbers._learner_with, numbers._fitted_recall, numbers._recall,
        numbers._fitted_read, numbers._read_without_lookup,
    )  # fmt: skip
    made = [part.cache_info().misses for part in made_once]
    session.now += timedelta(minutes=10)
    step = session.blocks.start(5, ZONE)
    assert [part.cache_info().misses for part in made_once] == made
    fit = session.blocks.state.items[step.item.id].shown["model"]["fit"]
    assert fit == session.reader.learner().fingerprint


def test_a_refit_during_the_next_block_leaves_it_its_numbers(session):
    session.answer(session.blocks.start(15, ZONE), FAIL)
    step = session.blocks.start(15, ZONE)  # ends the first, whose fit is made during this one
    block = session.blocks.state.open_block()
    session.fits.run()
    numbers = session.blocks.numbers
    of_the_fit = (numbers._fitted_recall, numbers._fitted_read)
    made = [part.cache_info().misses for part in of_the_fit]
    for _ in range(3):
        step = session.answer(step, FAIL)
    assert [part.cache_info().misses for part in of_the_fit] == made
    assert len(set(fits_named(session, block.id))) == 1
