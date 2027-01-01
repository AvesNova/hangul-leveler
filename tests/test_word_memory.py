"""One memory per word from the events of all logs, and what counts as an event."""

import itertools
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from leveler.app.study_logs import StudyLogs
from leveler.learner.observations import FOUR_BUTTON_SCALE
from leveler.learner.own_words import own_word
from leveler.learner.reading_events import BOOK
from leveler.learner.reading_evidence import page_alignment, page_views, reading_evidence
from leveler.scheduling.fsrs7 import Grade, next_state, retrievability
from leveler.scheduling.knowledge_start import KnowledgeStart, after_untapped_reading
from leveler.study.quiz_sights import quiz_grade, quiz_sights
from leveler.study.reading_times import page_events
from leveler.study.word_memory import (
    FROM_CARD,
    FROM_QUIZ,
    FROM_READING,
    WordEvent,
    by_word,
    first_sight,
    forecasts_before,
    word_memory,
)
from leveler.text.lexicon.words import WordIndex, spelled
from leveler.text.tags import KIND_NAME
from names_in_text import resolved_name
from occasion_simulation import observation, old_choice
from reading_snapshots import word_per_token_resolver
from study_lines import NOW
from test_page_forecast import START as PAGE_SHOWN
from test_page_forecast import page_events as page_log

START = KnowledgeStart(0.1, 0.5, -0.2, 0.4)
DAY = timedelta(days=1)


def event(id_: str, days: float, grade: Grade | None, source=FROM_CARD) -> WordEvent:
    return WordEvent("word", id_, NOW + days * DAY, grade, source)


EVENTS = [
    event("read before", -1, None, FROM_READING),
    event("lookup", 0, Grade.AGAIN, FROM_READING),
    event("read", 2, None, FROM_READING),
    event("card", 3, Grade.GOOD),
    event("quiz", 5, Grade.AGAIN, FROM_QUIZ),
]
FORECASTS = {("word", "lookup"): 0.4}


def memory_of(events, forecasts=FORECASTS):
    return word_memory(by_word(events).get("word", ()), forecasts, START)


def test_the_memory_by_hand():
    memory = memory_of(EVENTS)
    state = START.first_state(Grade.AGAIN, 0.4)
    assert [step.event.id for step in memory.steps] == ["lookup", "read", "card", "quiz"]
    assert memory.steps[0].state == state and memory.steps[0].recall is None
    state, clock = after_untapped_reading(state, NOW, NOW + 2 * DAY)
    assert (memory.steps[1].state, memory.steps[1].last_review) == (state, clock)
    elapsed = (NOW + 3 * DAY - clock) / DAY
    assert memory.steps[2].recall == retrievability(state, elapsed)
    state = next_state(state, elapsed, Grade.GOOD)
    assert memory.steps[2].state == state
    assert memory.state == next_state(state, 2.0, Grade.AGAIN)
    assert memory.last_review == NOW + 5 * DAY


def test_the_memory_does_not_depend_on_the_order_in_which_the_events_arrive():
    whole = memory_of(EVENTS)
    assert all(memory_of(order) == whole for order in itertools.permutations(EVENTS))


def test_the_same_observation_at_the_same_time_gives_the_same_memory_whatever_its_source():
    def states(sources):
        events = [
            WordEvent(e.word, e.id, e.at, e.grade, source)
            for e, source in zip(EVENTS, sources, strict=True)
        ]
        return [(step.recall, step.state, step.last_review) for step in memory_of(events).steps]

    expected = states([e.source for e in EVENTS])
    for source in (FROM_CARD, FROM_QUIZ, FROM_READING):
        assert states([source] * len(EVENTS)) == expected


def test_a_word_only_read_or_whose_first_sight_has_no_forecast_yet_has_no_memory():
    assert memory_of(EVENTS[:1]) is None
    assert memory_of(EVENTS, {}) is None
    assert first_sight(by_word(EVENTS)["word"]).id == "lookup"
    # an earlier sight that turns up starts the memory once its forecast is logged
    earlier = [event("earlier", -3, Grade.HARD, FROM_READING), *EVENTS]
    assert memory_of(earlier) == memory_of(EVENTS)
    start = memory_of(earlier, {**FORECASTS, ("word", "earlier"): 0.7}).steps
    assert [step.event.id for step in start[:2]] == ["earlier", "read before"]


def test_the_place_in_the_fuzz_range_is_random_over_events_and_fixed_for_each():
    draws = [
        memory_of([*EVENTS[:2], event(f"card {n}", 1, Grade.GOOD)]).fuzz_draw for n in range(400)
    ]
    assert all(0 <= draw < 1 for draw in draws) and len(set(draws)) == 400
    assert sum(draws) / 400 == pytest.approx(0.5, abs=0.05)
    assert memory_of(EVENTS).fuzz_draw == memory_of(list(EVENTS)).fuzz_draw


def test_a_forecast_is_made_from_the_evidence_of_before_the_sight_alone():
    def occasion(word, minutes, id_=None):
        at = NOW + timedelta(minutes=minutes)
        return SimpleNamespace(word=word, at=at, observation=id_)

    class Learner:
        def count_readings(self, events):
            return tuple(events)

        def with_evidence(self, evidence, readings):
            assert readings == tuple(evidence)
            self.evidence = evidence
            return self

        def passed_meetings(self, words):
            return [3 for word in words]

        def reading_outcomes(self, words, passed):
            assert list(passed) == [3 for word in words]
            return np.zeros((len(words), 3))

    learner = Learner()
    before, itself = occasion("word", -5), occasion("word", -1, "sight")
    evidence = [before, itself, occasion("word", 0), occasion("word", 9), occasion("other", -5)]
    sight = WordEvent("word", "sight", NOW, Grade.AGAIN, FROM_QUIZ)
    assert forecasts_before(learner, [sight], evidence) == [1.0]
    assert learner.evidence == [before]  # its own quiz answer began before the meaning was shown
    assert forecasts_before(learner, [], evidence) == []
    with pytest.raises(ValueError, match="two first sights"):
        forecasts_before(learner, [sight, sight], evidence)


# ---- what is an event --------------------------------------------------------------------------


def test_the_vocabulary_quiz_is_graded_like_a_card_where_the_meaning_was_shown():
    def answer(tap, second, scale=FOUR_BUTTON_SCALE, check=None):
        return observation(1, "낱말", tap, True, second, check, scale)

    assert quiz_grade(answer("known", "known")) == Grade.GOOD
    assert quiz_grade(answer("known", "unknown")) == Grade.AGAIN
    assert quiz_grade(answer("unknown", "known")) == Grade.AGAIN
    three = "know_familiar_new"
    assert quiz_grade(answer("know", "match", three)) == Grade.GOOD
    assert quiz_grade(answer("know", "miss", three)) == Grade.AGAIN
    assert quiz_grade(answer("familiar", "match", three)) == Grade.AGAIN
    # a rating after a choice was helped by the options
    helped = observation(1, "낱말", "know", True, check=old_choice(2, True))
    rated = replace(helped, follow_up=replace(helped.follow_up, self_grade="miss"))
    assert quiz_grade(rated) == Grade.GOOD

    shown, front_only = answer("known", "known"), answer("known", None)
    made_up = observation(2, "낱맑", "unknown", False, "unknown", None, FOUR_BUTTON_SCALE)
    (sight,) = quiz_sights([shown, front_only, made_up], WordIndex())
    assert (sight.id, sight.word, sight.source) == (shown.id, spelled("낱말"), FROM_QUIZ)


def events_of_page(marks) -> dict[str, WordEvent]:
    """The events of a page of three words, read to its end, after `marks` on them."""
    views = page_views(page_log({"0:0": "이", "0:2": "병", "0:4": "물"}, PAGE_SHOWN, marks))
    return {
        e.word: e
        for view in views
        for e in page_events(view, page_alignment(view.shown, word_per_token_resolver))
    }


def test_a_lookup_is_again_a_check_is_hard_and_an_undone_tap_is_a_reading():
    middle = spelled("병")
    assert {e.grade for e in events_of_page([]).values()} == {None}
    tapped = events_of_page([("tap", "0:2")])
    assert tapped[middle].grade == Grade.AGAIN and tapped[spelled("이")].grade is None
    assert events_of_page([("tap", "0:2"), ("check", "0:2")])[middle].grade == Grade.HARD
    undone = events_of_page([("tap", "0:2"), ("undo", "0:2")])
    assert undone[middle].grade is None
    # words read before the tap are dated before it, the others after it
    times = [tapped[spelled(word)].at for word in ("이", "병", "물")]
    assert times == sorted(times) and len(set(times)) == 3


def test_a_name_has_no_memory():
    def with_a_name(shown):
        name, *rest = word_per_token_resolver(shown)
        return [name._replace(kind=KIND_NAME, resolved=resolved_name(name.lemma), word=""), *rest]

    marks = [("tap", "0:0"), ("tap", "0:2")]
    log = page_log({"0:0": "이", "0:2": "병", "0:4": "물"}, PAGE_SHOWN, marks)
    (view,) = page_views(log)
    found = page_events(view, page_alignment(view.shown, with_a_name))
    assert {e.word: e.grade for e in found} == {spelled("병"): Grade.AGAIN, spelled("물"): None}
    # though its opening is evidence of the learner model
    rows = {row.word: row.outcome for row in reading_evidence(log, with_a_name)}
    assert rows[own_word(BOOK, "이")] == "tap" and len(rows) == 3


def test_an_answer_that_two_logs_hold_is_one_event():
    """The quiz log has a copy of some old answers of the blocks, under the same id."""
    in_block, copy = event("answer", 0, Grade.AGAIN), event("answer", 0, Grade.AGAIN, FROM_QUIZ)
    other = event("other", 1, Grade.GOOD, FROM_QUIZ)
    state = SimpleNamespace(answer_ids=lambda: {"answer"}, first_sights={("word", "answer"): 0.4})
    found = StudyLogs._work_out_memories(
        SimpleNamespace(events=()),
        SimpleNamespace(events=(in_block,), state=state),
        SimpleNamespace(events=(copy, other)),
        START,
    )
    assert [step.event for step in found.memories["word"].steps] == [in_block, other]
    assert found.not_taken_in == ()


def test_a_looked_up_word_has_one_event_at_the_time_of_its_last_mark():
    """The learner model's evidence has the same time. The id is that of the first mark."""

    def event_and_taps(marks):
        log = page_log({"0:0": "이", "0:2": "병", "0:4": "물"}, PAGE_SHOWN, marks)
        (view,) = page_views(log)
        found = page_events(view, page_alignment(view.shown, word_per_token_resolver))
        (tapped,) = [e for e in found if e.word == spelled("병")]
        rows = reading_evidence(log, word_per_token_resolver)
        assert [row.time for row in rows if row.word == spelled("병")] == [tapped.at]
        return tapped, [e for e in log if e.kind in ("tap", "check") and e.word == "0:2"]

    tapped, (tap,) = event_and_taps([("tap", "0:0"), ("tap", "0:2")])
    assert (tapped.id, tapped.at) == (str(tap.id), tap.time)
    tapped, (_, second) = event_and_taps([("tap", "0:2"), ("undo", "0:2"), ("tap", "0:2")])
    assert (tapped.id, tapped.at, tapped.grade) == (str(second.id), second.time, Grade.AGAIN)
    tapped, (first, _, check) = event_and_taps([("tap", "0:2"), ("tap", "0:2"), ("check", "0:2")])
    assert (tapped.id, tapped.at, tapped.grade) == (str(first.id), check.time, Grade.HARD)
