"""The word block of the five-lane experiment in the app, on synthetic books and logs: the
flow of a block, the scheduler's reviews from cards and from reading, probes, the log and the
state rebuilt from it, what the page is sent, and what reaches the learner model."""

import itertools
import json
import re
import shutil
from collections import Counter
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from glossary_runs import write_active_run
from leveler.app.main import create_app
from leveler.app.settings import AppSettings
from leveler.app.word_block import Step, WordBlocks
from leveler.lanes.assignment import Candidate
from leveler.lanes.memory import fuzz_delta, review
from leveler.lanes.state import LaneState, read_events
from leveler.learner.item_bank import Item
from leveler.learner.observations import read_log
from leveler.learner.quiz_session import QuizBank
from leveler.learner.reading_events import ReadingEvent, read_reading_events
from leveler.learner.screen_times import ScreenTime, ScreenTimes
from leveler.rewrite.run import write_book
from leveler.scheduling.fsrs7 import STABILITY_MAX, Grade
from reading_snapshots import page_snapshot_fields

START = datetime(2026, 12, 17, 9, 0, tzinfo=UTC)
BOOK = "story-rewrite"
SHOWN_AT = "2026-12-17T18:00:00.000+09:00"
ANSWERED_AT = "2026-12-17T18:00:01.500+09:00"
CORRECTED_AT = "2026-12-17T18:00:09.000+09:00"
WITH_MEANING = ("answer", "reveal", "self_grade")
GOOD = ("know", "match")
AGAIN = ("new", "unrecognized")


class Clock:
    def __init__(self) -> None:
        self.time = START

    def __call__(self) -> datetime:
        return self.time

    def tick(self, **delta) -> None:
        self.time += timedelta(**delta)


class FakeCandidates:
    """Candidates from the test lexicon's ranked lemmas: forty a section, and four hundred
    that are in no section."""

    def __init__(self, lexicon) -> None:
        ranked = sorted(
            (min(entry.rank for entry in entries if entry.rank), lemma)
            for lemma, entries in lexicon.by_lemma.items()
            if any(entry.rank for entry in entries)
        )
        self.ranked = ranked[:2000]

    def candidate(self, number: int) -> Candidate:
        rank, lemma = self.ranked[number]
        return Candidate(lemma, "NOUN", rank, 0.10 + 0.6 * ((number * 7) % 40) / 39, f"({lemma})")

    def in_text(self, book_path, chapter, tracked):
        numbers = range(40 * chapter, 40 * chapter + 40)
        found = [self.candidate(number) for number in numbers]
        return [c for c in found if c.word not in tracked], {"already_tracked": 0}

    def out_of_text(self, book_path, tracked):
        found = [self.candidate(number) for number in range(1000, 1400)]
        return [c for c in found if c.word not in tracked]

    def book_lemmas(self, book_path):
        return set()


def rewritten_book(private: Path, sections: int = 3) -> None:
    source = private / "books" / "story" / "book.md"
    source.parent.mkdir(parents=True)
    source.write_text("# 장\n\n민지가 학교에 갔다.", encoding="utf-8")
    write_active_run(source, ["민지"])
    question = {"question": "Where?", "options": list("vwxyz"), "answer": "C", "paragraphs": [1]}
    records = [
        {
            "id": f"ch00-s{number:02d}-x",
            "title": f"장 ({number + 1}/{sections})",
            "accepted": True,
            "quiz": [question],
            "paragraphs": ["민지가 학교에 갔다."],
        }
        for number in range(sections)
    ]
    write_book(private / "books", "story", private / "run", records)


@pytest.fixture
def app(tmp_path, lexicon_path):
    private = tmp_path / "external"
    settings = AppSettings(
        lexicon=lexicon_path,
        private_repo=private,
        data_dir=tmp_path,
        observations=tmp_path / "observations.jsonl",
        facts=tmp_path / "no-facts.json",
        cache_dir=tmp_path / "cache",
        prepare_plans_on_startup=False,
        backup_on_shutdown=False,
        backup_interval_seconds=None,
    )
    rewritten_book(private)
    return create_app(settings, load_quiz_bank=lambda: QuizBank([], []))


@pytest.fixture
def blocks(app, lexicon) -> WordBlocks:
    """The real reading's word blocks with fake candidates, a clock the test moves, and no
    fuzz (the draw that leaves an interval as it is)."""
    blocks = app.state.word_blocks
    blocks.candidates = FakeCandidates(lexicon)
    blocks.now = Clock()
    blocks.fuzz_draw = lambda: 0.5
    seeds = itertools.count(2026)  # the same draws in every run of a test
    blocks.new_seed = lambda: next(seeds)
    return blocks


def logged(blocks: WordBlocks, kind: str) -> list[dict]:
    return [event for event in read_events(blocks.log) if event["kind"] == kind]


def screen_times(
    screens, answer: str, self_grade: str | None, milliseconds: int = 1500
) -> ScreenTimes:
    """What the page's timeline sends for an item with these screens: `milliseconds` (1.5
    seconds unless given) on each."""
    choices = {"answer": answer, "reveal": None, "self_grade": self_grade}
    timed = (
        ScreenTime(name, SHOWN_AT, ANSWERED_AT, milliseconds, choices[name]) for name in screens
    )
    return ScreenTimes(SHOWN_AT, "Asia/Seoul", tuple(timed))


def give(
    blocks: WordBlocks,
    step: Step,
    answer: str,
    self_grade: str | None,
    milliseconds_per_screen: int = 1500,
) -> Step:
    """Answer the item on show as the page does: all its screens in one call, the self-grade
    only when the item shows its meaning."""
    item = step.item
    graded = self_grade if "self_grade" in item.screens else None
    times = screen_times(item.screens, answer, graded, milliseconds_per_screen)
    return blocks.answer(item.showing, answer, graded, times)


def run_block(blocks: WordBlocks, step: Step, policy, seconds_per_item: float = 0.0) -> list[str]:
    """Answer every item until the block is done; `policy(word)` gives (answer, self-grade).
    Returns the words in the order shown."""
    shown = []
    while not step.done:
        shown.append(step.item.word)
        blocks.now.tick(seconds=seconds_per_item)
        step = give(blocks, step, *policy(step.item.word))
    return shown


def read_page(
    blocks: WordBlocks, chapter: int, lemmas: list[str], marks=(), seconds=60.0, first_group=0
):
    """Log a completed page of `lemmas` (space-separated) shown now and turned `seconds`
    later, with (seconds, kind, index of the word) marks; the clock ends at the page turn.
    Pages of one section must start at different groups to count as different pages."""
    words = {f"0:{index}": lemma for index, lemma in enumerate(lemmas)}
    common = dict(visit=uuid4(), page_view=uuid4(), book=BOOK, chapter=chapter, version="a" * 16)
    common |= dict(start=first_group, end=first_group + len(lemmas))
    start = blocks.now()

    def event(kind, at, **fields):
        time = start + timedelta(seconds=at)
        return ReadingEvent(
            id=uuid4(), kind=kind, time=time, elapsed_ms=1000 * at, **common, **fields
        )

    shown = event("shown", 0, baseline=dict.fromkeys(words), **page_snapshot_fields(words))
    marked = [event(kind, at, word=f"0:{index}") for at, kind, index in marks]
    blocks.reading_log.append([shown, *marked, event("advance", seconds)])
    blocks.now.tick(seconds=seconds)
    return shown


def block_with_cards_of(blocks: WordBlocks, count: int) -> tuple[Step, list[str]]:
    """Start the first block and leave `count` lane A words as the only words with cards.
    Returns the step that shows one of them, and the words."""
    step = blocks.start(BOOK, 0)
    keep = words_of(blocks, "A")[:count]
    for word in blocks.state.words.values():
        if word.word not in keep:
            word.lane = "E"
    if step.item.word not in keep:  # the item on screen when the others were taken away
        step = give(blocks, step, *GOOD)
    return step, keep


def words_of(blocks: WordBlocks, lane: str, chapter: int | None = None) -> list[str]:
    return [
        word.word
        for word in blocks.state.words.values()
        if word.lane == lane and chapter in (None, word.chapter)
    ]


# ---- assignment and the flow of a block --------------------------------------------------


def test_the_first_block_assigns_the_section_just_read_late_and_the_next_one(blocks):
    step = blocks.start(BOOK, 0)
    assert not step.done
    first, second = logged(blocks, "assignment")
    assert (first["chapter"], first["late"]) == (0, True)
    assert (second["chapter"], second["late"]) == (1, False)
    assert first["section"] == "ch00-s00-x" and first["settings"]["desired_retention"] == 0.80
    for assignment in (first, second):
        assert Counter(word["lane"] for word in assignment["words"]) == dict.fromkeys("ABCDE", 4)
        assert assignment["seed"] and assignment["band"] == [0.10, 0.70]
        assert len(assignment["in_text_pool"]) == 40 and assignment["out_of_text_pool_size"] > 0
        for word in assignment["words"]:
            assert word["selection_probability"] == word["bucket_quota"] / word["bucket_size"]
            share = 1 / 3 if word["pool"] == "in_text" else 1 / 2
            assert set(word["lane_probabilities"].values()) == {share}
            delay = timedelta(days=word["probe_delay_days"])
            assert datetime.fromisoformat(word["probe_due"]) == START + delay
    assert {w["timing"] for w in first["words"] if w["lane"] in "BC"} == {"after"}
    assert {w["timing_probability"] for w in first["words"] if w["lane"] in "BC"} == {1.0}
    assert {w["timing_probability"] for w in second["words"] if w["lane"] in "BC"} == {0.5}
    assert len(blocks.state.words) == 40  # a word is tracked once
    start = logged(blocks, "block_start")[0]
    assert start["budget_seconds"] == 300.0 and start["budget_from"] == "fallback"
    # the block after the last written section says that the next one is not written yet
    run_block(blocks, step, lambda word: GOOD)
    blocks.start(BOOK, 1)
    blocks.start(BOOK, 2)
    skipped = logged(blocks, "assignment_skipped")
    assert [(e["chapter"], e["reason"]) for e in skipped] == [(3, "section_not_written_yet")]
    assert len(blocks.state.words) == 60


def test_a_block_shows_new_cards_once_when_known_and_lanes_d_and_e_never(blocks):
    shown = run_block(blocks, blocks.start(BOOK, 0), lambda word: GOOD)
    state = blocks.state
    # lane A of both sections, the read section's B and C, and the next section's pre-taught
    expected = {
        word.word
        for word in state.words.values()
        if word.lane == "A"
        or (word.lane in "BC" and (word.chapter == 0 or word.timing == "pre_teach"))
    }
    assert set(shown) == expected and len(shown) == len(expected)
    assert not {state.words[word].lane for word in shown} & {"D", "E"}
    answers = logged(blocks, "card_answer")
    assert {answer["grade"] for answer in answers} == {"GOOD"}
    for answer in answers:
        assert answer["memory_before"] is None and answer["elapsed_days"] is None
        assert answer["desired_retention"] == 0.80
        after = answer["memory_after"]
        assert after["interval_days"] == pytest.approx(37.6, abs=0.1)  # FSRS-7's first Good
        assert after["fuzzed_interval_days"] == after["interval_days"]  # the test's draw
        assert answer["fuzz_draw"] == 0.5
        assert answer["fuzz_delta_days"] == pytest.approx(fuzz_delta(after["interval_days"]))
    end = logged(blocks, "block_end")[0]
    assert end["reason"] == "nothing_left" and end["cut_short_by_budget"] is False
    assert end["left"] == {"probes": 0, "due_cards": 0, "new_cards": 0}
    assert blocks.start(BOOK, 0).done  # a section has one block


def test_the_fuzz_draw_is_logged_and_moves_the_due_time_inside_the_bounds(blocks):
    draws = iter([0.0, 0.999] * 40)
    blocks.fuzz_draw = lambda: next(draws)
    run_block(blocks, blocks.start(BOOK, 0), lambda word: GOOD)
    for answer in logged(blocks, "card_answer"):
        after = answer["memory_after"]
        delta = answer["fuzz_delta_days"]
        assert delta == pytest.approx(fuzz_delta(after["interval_days"])) and delta > 1
        moved = after["fuzzed_interval_days"] - after["interval_days"]
        assert moved == pytest.approx((2 * answer["fuzz_draw"] - 1) * delta)
        assert abs(moved) <= delta + 1e-9
        due = datetime.fromisoformat(after["due"])
        reviewed = datetime.fromisoformat(after["last_review"])
        assert due == reviewed + timedelta(days=after["fuzzed_interval_days"])


def test_a_failed_card_comes_back_in_the_block_three_times_at_most_never_twice_running(blocks):
    shown = run_block(blocks, blocks.start(BOOK, 0), lambda word: AGAIN, seconds_per_item=2.0)
    counts = Counter(shown)
    assert set(counts.values()) == {3}
    # never twice running, until the last failed card is all that is left of the block
    tail = len(shown)
    while tail > 1 and shown[tail - 2] == shown[-1]:
        tail -= 1
    body = shown[:tail]
    assert all(first != second for first, second in zip(body, body[1:], strict=False))
    answers = logged(blocks, "card_answer")
    assert {answer["grade"] for answer in answers} == {"AGAIN"}
    repeats = [answer for answer in answers if answer["memory_before"] is not None]
    assert len(repeats) == 2 * len(counts)
    for answer in repeats:
        # the real time since the word's last showing went into the model, however short
        before = datetime.fromisoformat(answer["memory_before"]["last_review"])
        after = datetime.fromisoformat(answer["memory_after"]["last_review"])
        assert answer["elapsed_days"] == pytest.approx((after - before).total_seconds() / 86400)
        assert answer["memory_after"]["interval_days"] * 86400 < 60  # no minimum interval
    end = logged(blocks, "block_end")[0]
    # every failed card is due again within the minute (the last one answered, not quite yet)
    assert end["reason"] == "nothing_left" and end["left"]["due_cards"] >= len(counts) - 1
    # what is still due carries to the next block
    blocks.now.tick(minutes=30)
    again = run_block(blocks, blocks.start(BOOK, 1), lambda word: GOOD)
    assert set(counts) <= set(again)


def test_a_single_failed_card_is_shown_again_at_once_when_nothing_else_is_left(blocks):
    step, (keep,) = block_with_cards_of(blocks, 1)
    shown = run_block(blocks, step, lambda word: AGAIN)
    assert shown == [keep] * 3


def test_the_time_budget_ends_a_block_between_items_and_never_inside_a_card(blocks):
    for number in range(3):  # three pages of 200 seconds: the block gets a fifth, 120 seconds
        read_page(blocks, 0, ["가", "나"], seconds=200.0, first_group=2 * number)
    step = blocks.start(BOOK, 0)
    start = logged(blocks, "block_start")[0]
    assert start["reading_seconds"] == 600.0 and start["budget_seconds"] == pytest.approx(120.0)
    assert start["budget_from"] == "page_times"
    step = give(blocks, step, *GOOD)
    assert not step.done
    # a slow card: 41 seconds on each of its three screens takes the block past 120 seconds
    assert give(blocks, step, *GOOD, milliseconds_per_screen=41_000).done  # finished, no more
    end = logged(blocks, "block_end")[0]
    assert end["reason"] == "time_budget_spent" and end["cut_short_by_budget"] is True
    assert end["seconds_on_screen"] == pytest.approx(127.5)
    assert end["left"]["new_cards"] > 0 and end["showings"] == 2
    assert len(logged(blocks, "card_answer")) == 2


def test_time_away_from_a_block_does_not_use_its_time_budget(blocks):
    for number in range(3):  # a budget of 120 seconds, as above
        read_page(blocks, 0, ["가", "나"], seconds=200.0, first_group=2 * number)
    step = give(blocks, blocks.start(BOOK, 0), *GOOD)
    blocks.now.tick(seconds=3600)  # the page stays closed for an hour with an item on show
    step = blocks.start(BOOK, 0)
    assert not step.done
    assert not give(blocks, step, *GOOD).done  # 9 seconds on screen so far: the block goes on
    assert not logged(blocks, "block_end")


def test_the_reader_can_leave_a_block_and_what_is_left_stays_due(blocks):
    step = blocks.start(BOOK, 0)
    assert blocks.leave(step.item.showing).done
    assert logged(blocks, "block_end")[0]["reason"] == "left_by_reader"
    assert blocks.start(BOOK, 0).done
    assert not blocks.start(BOOK, 1).done


# ---- reading as reviews ------------------------------------------------------------------


def test_lane_c_readings_are_reviews_and_lane_b_never_hears_of_reading(blocks):
    run_block(blocks, blocks.start(BOOK, 0), lambda word: GOOD)
    state = blocks.state
    reviewed = words_of(blocks, "C", chapter=0)[0]
    untold = words_of(blocks, "B", chapter=0)[0]
    waiting = next(w for w in words_of(blocks, "C", chapter=1) if state.words[w].timing == "after")
    before = {word: state.words[word].memory for word in (reviewed, untold)}
    blocks.now.tick(hours=2)
    page_start = blocks.now()
    # the lane C word twice (the second time tapped, 45 seconds in), lane B's once
    lemmas = [reviewed, untold, waiting, reviewed, "끝"]
    shown = read_page(blocks, 1, lemmas, marks=[(45.0, "tap", 3)], seconds=60.0)
    blocks.now.tick(days=1)  # the block is taken the next day: the lapsed word is due by then
    run_block(blocks, blocks.start(BOOK, 1), lambda word: GOOD)

    assert state.words[untold].memory == before[untold]
    reviews = logged(blocks, "reading_review")
    assert {review["word"] for review in reviews} == {reviewed, waiting}
    assert {review["lane"] for review in reviews} == {"C"}
    read, tapped = [review for review in reviews if review["word"] == reviewed]
    assert (read["outcome"], read["grade"]) == ("no_tap", "GOOD")
    assert read["reading_time_is_estimated"] is True
    assert (tapped["outcome"], tapped["grade"]) == ("tap", "AGAIN")
    assert tapped["reading_time_is_estimated"] is False
    assert datetime.fromisoformat(tapped["reading_time"]) == page_start + timedelta(seconds=45)
    assert datetime.fromisoformat(read["reading_time"]) == page_start  # at the page's start
    for reading in (read, tapped):
        assert reading["applied"] and reading["page_view"] == str(shown.page_view)
        assert reading["page_shown"] == page_start.isoformat()
        assert datetime.fromisoformat(reading["page_turned"]) == page_start + timedelta(seconds=60)
        assert reading["desired_retention"] == 0.80 and reading["fuzz_draw"] == 0.5
    assert read["memory_before"] == before[reviewed].to_dict()
    assert read["elapsed_days"] == pytest.approx(2 / 24, rel=1e-3)
    assert tapped["memory_before"] == read["memory_after"]
    assert tapped["elapsed_days"] == pytest.approx(45 / 86400)
    # a reading before the word's first card creates no state
    early = next(review for review in reviews if review["word"] == waiting)
    assert early["applied"] is False and early["not_applied_because"] == "no_card_answered_yet"
    assert early["memory_after"] is None
    # the failed reading made the card due: it came back in this block
    cards = [a for a in logged(blocks, "card_answer") if a["word"] == reviewed]
    assert len(cards) == 2 and cards[1]["memory_before"] == tapped["memory_after"]


def test_two_reading_reviews_never_share_a_time(blocks):
    run_block(blocks, blocks.start(BOOK, 0), lambda word: GOOD)
    reviewed = words_of(blocks, "C", chapter=0)[0]
    blocks.now.tick(hours=1)
    read_page(blocks, 1, [reviewed, reviewed, reviewed], seconds=0.0)  # turned at once
    blocks.start(BOOK, 1)
    reviews = logged(blocks, "reading_review")
    times = [datetime.fromisoformat(review["review_time"]) for review in reviews]
    assert len(reviews) == 3 and all(review["applied"] for review in reviews)
    assert times[1] - times[0] == times[2] - times[1] == timedelta(seconds=1)
    assert len({review["reading_time"] for review in reviews}) == 1  # as estimated, the same
    # the pages are read once: a later block does not take them again
    open_block = next(reversed(blocks.state.blocks.values()))
    run_block(blocks, blocks.current_step(open_block, blocks.now()), lambda word: GOOD)
    blocks.start(BOOK, 2)
    assert len(logged(blocks, "reading_review")) == 3


def test_an_out_of_text_word_that_turns_up_in_a_read_page_is_logged_and_keeps_its_lane(blocks):
    run_block(blocks, blocks.start(BOOK, 0), lambda word: GOOD)
    stray = words_of(blocks, "E")[0]
    blocks.now.tick(hours=1)
    read_page(blocks, 1, [stray, "끝", stray])
    blocks.start(BOOK, 1)
    (seen,) = logged(blocks, "out_of_text_word_seen")
    assert (seen["word"], seen["lane"], seen["chapter"]) == (stray, "E", 1)
    assert blocks.state.words[stray].seen_in_text and blocks.state.words[stray].lane == "E"


# ---- probes ------------------------------------------------------------------------------


def test_every_word_is_probed_once_and_probes_reach_neither_scheduler_nor_learner(blocks, app):
    run_block(blocks, blocks.start(BOOK, 0), lambda word: GOOD)
    state = blocks.state
    memories = {word.word: word.memory for word in state.words.values()}
    cards_before = len(logged(blocks, "card_answer"))
    evidence_before = len(read_log(app.state.settings.observations).observations)
    blocks.now.tick(days=7, minutes=1)  # every probe of the first forty words is due
    step = blocks.start(BOOK, 1)
    probed = []
    while not step.done:
        word = state.words[step.item.word]
        if not word.probe_done and word.probe_due <= blocks.now():
            probed.append(word.word)
            if word.probe_verified:  # the meaning is shown and a self-grade asked, as on a card
                assert step.item.screens == WITH_MEANING and step.item.meaning == word.gloss
            else:  # nothing is revealed: the answer, then straight to the next item
                assert step.item.screens == ("answer",) and step.item.meaning is None
                with pytest.raises(ValueError):
                    times = screen_times(("answer",), "familiar", None)
                    blocks.answer(step.item.showing, "familiar", "recognized", times)
        else:
            assert step.item.screens == WITH_MEANING
        step = give(blocks, step, "familiar", "recognized")
    assert sorted(probed) == sorted(memories)  # all five lanes, once each
    probes = logged(blocks, "probe_answer")
    assert len(probes) == 40 and {probe["answer"] for probe in probes} == {"familiar"}
    assert Counter(probe["lane"] for probe in probes) == dict.fromkeys("ABCDE", 8)
    for probe in probes:
        word = state.words[probe["word"]]
        assert probe["verified"] == word.probe_verified
        assert (probe["self_grade"] == "recognized") == word.probe_verified
        assert len(probe["screens"]) == (3 if word.probe_verified else 1)
        assert datetime.fromisoformat(probe["probe_due"]) <= blocks.now()
    # the scheduler: a probe changed no memory (cards answered in this block did)
    new_cards = logged(blocks, "card_answer")[cards_before:]
    answered = {card["word"] for card in new_cards}
    for word, memory in memories.items():
        if word not in answered:
            assert state.words[word].memory == memory
    # the learner's evidence: card answers only
    evidence = read_log(app.state.settings.observations).observations
    assert len(evidence) - evidence_before == len(new_cards)
    assert not {o.id for o in evidence} & {f"word-block-{probe['showing']}" for probe in probes}
    # a word's probe came before its card in the block, and no word is probed again
    order = [event["showing"] for event in read_events(blocks.log) if event["kind"] == "item_shown"]
    for card in new_cards:
        if card["word"] not in probed:
            continue  # a word assigned in this block: its probe is days away
        probe = next(probe for probe in probes if probe["word"] == card["word"])
        assert order.index(probe["showing"]) < order.index(card["showing"])
    blocks.now.tick(days=30)
    blocks.start(BOOK, 2)
    later = [p["word"] for p in logged(blocks, "probe_answer")[40:]]
    assert not set(later) & set(probed)


# ---- the log, and the state rebuilt from it ----------------------------------------------


def comparable(state: LaneState) -> tuple:
    return (
        state.words,
        state.assigned_sections,
        state.blocks,
        state.block_of_section,
        state.reading_reviews,
    )


def test_the_state_is_rebuilt_from_the_log_and_a_block_goes_on_after_a_restart(blocks, app):
    run_block(blocks, blocks.start(BOOK, 0), lambda word: AGAIN if hash(word) % 2 else GOOD)
    reviewed = words_of(blocks, "C", chapter=0)[0]
    blocks.now.tick(hours=3)
    read_page(blocks, 1, [reviewed, "끝"], marks=[(10.0, "tap", 0), (12.0, "check", 0)])
    step = blocks.start(BOOK, 1)  # the server stops with an item on show
    assert comparable(LaneState.from_log(blocks.log)) == comparable(blocks.state)

    restarted = WordBlocks(app.state.reader, blocks.reading_log, lambda: QuizBank([], []), None)
    restarted.candidates, restarted.now = blocks.candidates, blocks.now
    restarted.fuzz_draw = blocks.fuzz_draw
    assert comparable(restarted.state) == comparable(blocks.state)
    again = restarted.start(BOOK, 1)
    assert again == step and again.previous is None
    run_block(restarted, again, lambda word: GOOD)
    assert restarted.start(BOOK, 1).done
    kinds = Counter(event["kind"] for event in read_events(blocks.log))
    assert kinds["block_start"] == kinds["block_end"] == 2
    assert kinds["card_answer"] + kinds["probe_answer"] <= kinds["item_shown"]
    for event in read_events(blocks.log):  # every line stands on its own: id, kind, UTC time
        assert event["id"] and datetime.fromisoformat(event["time"]).utcoffset() == timedelta(0)
    check = next(e for e in read_events(blocks.log) if e["kind"] == "reading_review")
    assert (check["outcome"], check["grade"]) == ("check", "HARD")


def test_an_answer_posted_twice_is_recorded_once(blocks):
    step = blocks.start(BOOK, 0)
    following = give(blocks, step, *GOOD)
    assert give(blocks, step, *AGAIN) == following  # the first answer stands; the same reply
    assert len(logged(blocks, "card_answer")) == 1 and len(logged(blocks, "item_shown")) == 2
    assert logged(blocks, "card_answer")[0]["grade"] == "GOOD"
    assert following.item.showing != step.item.showing
    assert following.previous.item == step.item
    assert (following.previous.answer, following.previous.self_grade) == GOOD
    showing = following.item.showing
    with pytest.raises(ValueError):  # a self-grade that was not offered after that answer
        blocks.answer(showing, "know", "recognized", screen_times(WITH_MEANING, "know", "match"))
    with pytest.raises(ValueError):  # the meaning was shown: a self-grade is due
        blocks.answer(showing, "know", None, screen_times(WITH_MEANING, "know", None))
    with pytest.raises(ValueError):  # screen times that are not the item's screens
        blocks.answer(showing, "know", "match", screen_times(("answer",), "know", None))
    assert len(logged(blocks, "card_answer")) == 1


def test_a_card_logs_when_each_screen_was_shown_and_tapped(blocks):
    give(blocks, blocks.start(BOOK, 0), *GOOD)
    (card,) = logged(blocks, "card_answer")
    assert [screen["screen"] for screen in card["screens"]] == list(WITH_MEANING)
    assert [screen["choice"] for screen in card["screens"]] == ["know", None, "match"]
    for screen in card["screens"]:
        assert (screen["shown_at"], screen["answered_at"]) == (SHOWN_AT, ANSWERED_AT)
        assert screen["duration_ms"] == 1500
    assert card["time_zone"] == "Asia/Seoul" and card["session_started_at"] == SHOWN_AT


# ---- back: corrections -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("first", "field", "new", "grade"),
    [
        (("know", "miss"), "self_grade", "match", Grade.GOOD),  # Again becomes Good
        (GOOD, "self_grade", "miss", Grade.AGAIN),  # Good becomes Again
        (GOOD, "answer", "familiar", Grade.AGAIN),  # not "know" any more: Again
    ],
)
def test_a_corrected_card_is_reviewed_again_as_if_the_new_grade_was_given_then(
    blocks, app, first, field, new, grade
):
    step, keep = block_with_cards_of(blocks, 2)
    word = step.item.word
    (other,) = set(keep) - {word}
    blocks.now.tick(seconds=5)
    answered_at = blocks.now()
    following = give(blocks, step, *first)
    assert following.item.word == other
    uncorrected = blocks.state.words[word].memory
    blocks.now.tick(seconds=20)  # the correction comes later; the review keeps its own time
    for _ in range(2):  # sent twice: taken once
        blocks.correct(step.item.showing, field, new, 7, CORRECTED_AT)

    # the memory and the due time of a first review with the corrected grade, at the card's time
    expected, _ = review(None, grade, answered_at, 0.80, 0.5)
    memory = blocks.state.words[word].memory
    assert memory == expected and memory != uncorrected
    assert memory.last_review == answered_at and memory.due == expected.due
    longer, shorter = (memory, uncorrected) if grade == Grade.GOOD else (uncorrected, memory)
    assert longer.due > shorter.due and longer.state.stability > shorter.state.stability

    # the log: the card's line stays as it was; one new line holds the change and its result
    card = next(e for e in logged(blocks, "card_answer") if e["showing"] == step.item.showing)
    assert (card["answer"], card["self_grade"]) == first
    assert card["memory_after"] == uncorrected.to_dict()
    (line,) = logged(blocks, "answer_correction")
    original = dict(zip(("answer", "self_grade"), first, strict=True))
    corrected = {**original, field: new}
    assert (line["field"], line["old"], line["new"]) == (field, original[field], new)
    assert (line["answer"], line["self_grade"]) == (corrected["answer"], corrected["self_grade"])
    assert (line["showing"], line["word"], line["item"]) == (step.item.showing, word, "card")
    assert (line["number"], line["corrected_at"]) == (7, CORRECTED_AT)
    assert line["grade"] == grade.name and line["grade_before"] != grade.name
    assert line["review_time"] == card["time"] == answered_at.isoformat()
    assert line["memory_before"] is None and line["elapsed_days"] is None
    assert line["memory_replaced"] == uncorrected.to_dict()
    assert line["memory_after"] == expected.to_dict()
    assert (line["fuzz_draw"], line["desired_retention"]) == (0.5, 0.80)
    assert datetime.fromisoformat(line["time"]) == answered_at + timedelta(seconds=20)
    # a restart reads the same state from the log (the lanes changed by hand aside)
    replayed = LaneState.from_log(blocks.log)
    assert replayed.words[word].memory == expected
    assert replayed.showings[step.item.showing] == blocks.state.showings[step.item.showing]

    # the learner's evidence: a correction line on the card's answer, as the quiz writes one
    evidence = read_log(app.state.settings.observations)
    (correction,) = evidence.corrections
    assert correction.id == line["observation_correction"] == f"{card['observation']}-correction-7"
    assert (correction.target, correction.field) == (card["observation"], field)
    assert (correction.old, correction.new, correction.time) == (line["old"], new, CORRECTED_AT)
    assert correction.source == f"word-block/{line['block']}"
    observation = next(o for o in evidence.observations if o.id == card["observation"])
    effective = (observation.answer, observation.follow_up.self_grade)
    assert effective == (corrected["answer"], corrected["self_grade"])

    # the item on show stays on show, with the corrected answers behind it
    block = blocks.state.blocks[line["block"]]
    current = blocks.current_step(block, blocks.now())
    assert current.item == following.item
    assert (current.previous.answer, current.previous.self_grade) == effective
    # and the rest of the block follows the corrected grade: a failed card comes back
    rest = run_block(blocks, current, lambda word: GOOD)
    assert rest == ([other, word] if grade == Grade.AGAIN else [other])


def test_a_correction_of_a_later_review_starts_from_the_memory_before_it(blocks):
    step, (keep,) = block_with_cards_of(blocks, 1)
    blocks.now.tick(seconds=5)
    second = give(blocks, step, *AGAIN)  # the only card: it comes back at once
    before = blocks.state.words[keep].memory
    blocks.now.tick(seconds=30)
    answered_at = blocks.now()
    third = give(blocks, second, "know", "miss")
    blocks.correct(second.item.showing, "self_grade", "match", 1, CORRECTED_AT)
    expected, elapsed_days = review(before, Grade.GOOD, answered_at, 0.80, 0.5)
    assert blocks.state.words[keep].memory == expected
    (line,) = logged(blocks, "answer_correction")
    assert line["memory_before"] == before.to_dict() and line["elapsed_days"] == elapsed_days
    assert elapsed_days == pytest.approx(30 / 86400)
    # the card that was already on show is answered; the first one can no longer be changed
    assert third.item.word == keep
    with pytest.raises(ValueError, match="reviewed again"):
        blocks.correct(step.item.showing, "answer", "know", 2, CORRECTED_AT)
    assert give(blocks, third, *GOOD).done
    assert len(logged(blocks, "answer_correction")) == 1


def test_a_correction_must_be_one_the_page_offers(blocks):
    step = blocks.start(BOOK, 0)
    showing = step.item.showing
    with pytest.raises(ValueError, match="not been answered"):
        blocks.correct(showing, "answer", "know", 1, CORRECTED_AT)
    give(blocks, step, "familiar", "recognized")
    with pytest.raises(ValueError):  # the other question's answers, while the answer stands
        blocks.correct(showing, "self_grade", "match", 1, CORRECTED_AT)
    with pytest.raises(ValueError):
        blocks.correct(showing, "answer", "maybe", 1, CORRECTED_AT)
    with pytest.raises(ValueError):
        blocks.correct(showing, "grade", "GOOD", 1, CORRECTED_AT)
    with pytest.raises(ValueError):  # a time without a UTC offset
        blocks.correct(showing, "answer", "know", 1, "2026-12-17T18:00:09")
    blocks.correct(showing, "answer", "familiar", 1, CORRECTED_AT)  # no change: nothing to log
    assert not logged(blocks, "answer_correction")


def test_a_misclicked_first_answer_becomes_know_and_then_takes_the_match_question(blocks, app):
    """New tapped by accident on a known word: Back changes it to Know, the page then asks
    whether the meaning matched, and the card is Good as if that had been tapped at first."""
    step, _ = block_with_cards_of(blocks, 2)
    showing, word = step.item.showing, step.item.word
    blocks.now.tick(seconds=5)
    answered_at = blocks.now()
    give(blocks, step, "new", "recognized")
    failed = blocks.state.words[word].memory
    blocks.correct(showing, "answer", "know", 1, CORRECTED_AT)
    between, _ = logged(blocks, "answer_correction"), None
    # until the match question is answered the card is still Again
    assert (between[0]["answer"], between[0]["self_grade"]) == ("know", "recognized")
    assert between[0]["grade"] == "AGAIN" and blocks.state.words[word].memory == failed
    blocks.correct(showing, "self_grade", "match", 2, CORRECTED_AT)
    expected, _ = review(None, Grade.GOOD, answered_at, 0.80, 0.5)
    assert blocks.state.words[word].memory == expected
    line = logged(blocks, "answer_correction")[-1]
    assert (line["answer"], line["self_grade"], line["grade"]) == ("know", "match", "GOOD")
    assert LaneState.from_log(blocks.log).words[word].memory == expected
    # the learner's evidence reads the same: know, and the meaning matched
    evidence = read_log(app.state.settings.observations)
    observation = next(o for o in evidence.observations if o.word == word)
    assert (observation.answer, observation.follow_up.self_grade) == ("know", "match")
    # and back again: a Know tapped by accident becomes New with the recognition question
    blocks.correct(showing, "answer", "new", 3, CORRECTED_AT)
    blocks.correct(showing, "self_grade", "unrecognized", 4, CORRECTED_AT)
    assert blocks.state.words[word].memory == failed
    with pytest.raises(ValueError):  # no self-grade outside the two questions
        blocks.correct(showing, "self_grade", "maybe", 5, CORRECTED_AT)


def test_a_corrected_probe_changes_its_logged_outcome_and_nothing_else(blocks, app):
    run_block(blocks, blocks.start(BOOK, 0), lambda word: GOOD)
    state = blocks.state
    blocks.now.tick(days=7, minutes=1)  # every probe of the first forty words is due
    step = blocks.start(BOOK, 1)
    corrected = {}  # whether the probe was a verified one -> its showing
    while not step.done and len(corrected) < 2:
        word = state.words[step.item.word]
        showing = state.showings[step.item.showing]
        step = give(blocks, step, "familiar", "recognized")
        if showing.item != "probe" or word.probe_verified in corrected:
            continue
        corrected[word.probe_verified] = showing
        memory = word.memory
        blocks.correct(showing.id, "answer", "know", 1, CORRECTED_AT)
        if word.probe_verified:
            blocks.correct(showing.id, "self_grade", "unrecognized", 2, CORRECTED_AT)
        else:
            with pytest.raises(ValueError):  # no meaning was shown: no self-grade to change
                blocks.correct(showing.id, "self_grade", "unrecognized", 2, CORRECTED_AT)
        assert step.previous.item.showing == showing.id  # as the page had it for Back
        assert word.memory == memory and word.probe_done  # the scheduler is not told
    assert set(corrected) == {True, False}
    lines = logged(blocks, "answer_correction")
    assert len(lines) == 3 and {line["item"] for line in lines} == {"probe"}
    for line in lines:
        assert not {"grade", "memory_after", "observation_correction"} & set(line)
    assert (corrected[True].answer, corrected[True].self_grade) == ("know", "unrecognized")
    assert (corrected[False].answer, corrected[False].self_grade) == ("know", None)
    probes = {probe["showing"]: probe for probe in logged(blocks, "probe_answer")}
    assert {probes[showing.id]["answer"] for showing in corrected.values()} == {"familiar"}
    assert read_log(app.state.settings.observations).corrections == []
    assert comparable(LaneState.from_log(blocks.log)) == comparable(state)


def test_a_log_in_the_old_shape_is_read_and_its_block_goes_on(blocks, app):
    """The log as the two-request flow wrote it: a `first_answer` line before each answer
    line and for the item on show, and no `session_started_at`."""
    step = blocks.start(BOOK, 0)
    answered_at = blocks.now()
    pending = give(blocks, step, *GOOD)
    tap = {"shown_at": SHOWN_AT, "answered_at": ANSWERED_AT, "duration_ms": 1500}

    def first_answer(showing: str, word: str, answer: str) -> dict:
        event = {"id": uuid4().hex, "kind": "first_answer", "time": START.isoformat()}
        event |= {"block": "any", "showing": showing, "word": word, "answer": answer}
        return event | {"tap": tap | {"time_zone": "Asia/Seoul"}}

    old_lines = []
    for event in read_events(blocks.log):
        if event["kind"] == "card_answer":
            del event["session_started_at"]
            old_lines.append(first_answer(event["showing"], event["word"], event["answer"]))
        old_lines.append(event)
    old_lines.append(first_answer(pending.item.showing, pending.item.word, "new"))
    last_kinds = [event["kind"] for event in old_lines[-5:]]
    assert last_kinds == ["item_shown", "first_answer", "card_answer", "item_shown", "first_answer"]
    blocks.log.write_text(
        "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in old_lines),
        encoding="utf-8",
    )

    record = app.state.quiz.append_evidence
    restarted = WordBlocks(app.state.reader, blocks.reading_log, lambda: QuizBank([], []), record)
    restarted.candidates, restarted.now = blocks.candidates, blocks.now
    restarted.fuzz_draw = blocks.fuzz_draw
    again = restarted.start(BOOK, 0)
    # the item that had only its first answer is on show, to be asked again whole
    assert again == pending and again.item.screens == WITH_MEANING
    assert (again.previous.item, again.previous.answer) == (step.item, "know")
    assert again.previous.self_grade == "match"
    # the card answered in the old flow can be corrected
    restarted.correct(step.item.showing, "self_grade", "miss", 1, CORRECTED_AT)
    expected, _ = review(None, Grade.AGAIN, answered_at, 0.80, 0.5)
    assert restarted.state.words[step.item.word].memory == expected
    shown = run_block(restarted, again, lambda word: GOOD)
    assert shown[0] == pending.item.word and step.item.word in shown  # the failed card is back
    assert restarted.start(BOOK, 0).done
    kinds = Counter(event["kind"] for event in read_events(blocks.log))
    assert kinds["first_answer"] == 2 and kinds["card_answer"] == len(shown) + 1
    assert comparable(LaneState.from_log(blocks.log)) == comparable(restarted.state)


# ---- what the page is sent ---------------------------------------------------------------

MARKERS = re.compile(
    r"lane|bucket|probe|timing|pre.?teach|verif|pool|in.text|out.of.text|"
    r"card|yardstick|=\"[A-E]\"|\"[A-E]\"",
    re.IGNORECASE,
)


def posted_answer(item: dict, answer: str, self_grade: str) -> dict:
    """The body the page posts for an item it was sent."""
    screens = item["follow_up"]["screens"]
    graded = self_grade if "self_grade" in screens else None
    times = asdict(screen_times(screens, answer, graded))
    return {"showing": item["showing"], "answer": answer, "self_grade": graded} | {
        "screen_times": times
    }


def test_nothing_sent_to_the_page_says_what_an_item_is(blocks, app):
    client = TestClient(app)
    run_block(blocks, blocks.start(BOOK, 0), lambda word: GOOD)
    blocks.now.tick(days=7, minutes=1)  # probes and cards in one block
    response = client.get(f"/reader/books/{BOOK}/chapters/1/word-block")
    assert response.json()["previous"] is None
    sent = [client.get(f"/reader/books/{BOOK}/chapters/1").text]
    items = {}  # showing -> the item as the page got it
    while True:
        assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
        sent.append(response.text + json.dumps(dict(response.headers)))
        step = response.json()
        assert set(step) == {"done", "item", "previous"}
        if step["done"]:
            break
        item = step["item"]
        # a quiz plan item's shape, and the opaque id of the showing
        assert set(item) == {"showing", "word", "follow_up"}
        assert set(item["follow_up"]) == {"screens", "meaning"}
        if items:  # the item before it, with its answers, for Back
            before = step["previous"]
            assert before["item"] == list(items.values())[-1]
            graded = "self_grade" in before["item"]["follow_up"]["screens"]
            expected = {"answer": "know", "self_grade": "match" if graded else None}
            assert before["responses"] == expected
        items[item["showing"]] = item
        body = posted_answer(item, "know", "match")
        response = client.post("/reader/word-block/answer", json=body)
        again = client.post("/reader/word-block/answer", json=body)  # sent twice: taken once
        assert again.status_code == 200 and again.json() == response.json()
    assert step == {"done": True, "item": None, "previous": None}
    for text in sent:
        assert not MARKERS.search(text), MARKERS.search(text)
    shown = {event["showing"]: event for event in logged(blocks, "item_shown")[-len(items) :]}
    assert set(shown) == set(items)  # an item answered twice was shown, and logged, once
    answers = logged(blocks, "card_answer") + logged(blocks, "probe_answer")
    assert Counter(event["showing"] in items for event in answers)[True] == len(items)
    kinds = Counter(event["item"] for event in shown.values())
    assert kinds["probe"] >= 40 and kinds["card"] > 0
    # but for the word, its meaning and the opaque id, an item that shows its meaning is the
    # same JSON whichever kind it is; the only other shape is the word alone
    bare = Counter()
    for showing, item in items.items():
        word = blocks.state.words[item["word"]]
        text = json.dumps(item, ensure_ascii=False).replace(showing, "ID")
        text = text.replace(json.dumps(word.gloss, ensure_ascii=False), '"MEANING"')
        bare[text.replace(word.word, "WORD")] += 1
        reveals = shown[showing]["item"] == "card" or word.probe_verified
        assert item["follow_up"]["screens"] == (list(WITH_MEANING) if reveals else ["answer"])
        assert item["follow_up"]["meaning"] == (word.gloss if reveals else None)
    assert len(bare) == 2
    # the order mixes the two kinds: neither comes as one run
    order = [shown[showing]["item"] for showing in items]
    assert 2 < sum(first != second for first, second in zip(order, order[1:], strict=False))
    unknown = posted_answer({**item, "showing": "0" * 32}, "know", "match")
    assert client.post("/reader/word-block/answer", json=unknown).status_code == 404
    assert client.post("/reader/word-block/answer", json={"showing": "x"}).status_code == 422
    assert client.post("/reader/word-block/later", json={"showing": "x"}).status_code == 404


def test_the_page_posts_a_correction_of_the_item_answered_last(blocks, app):
    client = TestClient(app)
    first = client.get(f"/reader/books/{BOOK}/chapters/0/word-block").json()["item"]
    step = client.post("/reader/word-block/answer", json=posted_answer(first, "know", "match"))
    correction = {"showing": first["showing"], "field": "self_grade", "new": "miss"}
    correction |= {"number": 1765962009000, "time": CORRECTED_AT}
    for _ in range(2):  # sent twice: taken once
        response = client.post("/reader/word-block/correction", json=correction)
        assert response.status_code == 200 and response.json() == {"recorded": True}
        assert response.headers["cache-control"] == "no-store"
        assert not MARKERS.search(response.text)
    (line,) = logged(blocks, "answer_correction")
    assert (line["old"], line["new"], line["grade"]) == ("match", "miss", "AGAIN")
    # a reload shows the same item, and Back shows the corrected answers
    reloaded = client.get(f"/reader/books/{BOOK}/chapters/0/word-block").json()
    assert reloaded["item"] == step.json()["item"]
    assert reloaded["previous"]["responses"] == {"answer": "know", "self_grade": "miss"}
    refused = {**correction, "number": 2, "new": "recognized"}
    assert client.post("/reader/word-block/correction", json=refused).status_code == 422
    missing = {**correction, "showing": "0" * 32}
    assert client.post("/reader/word-block/correction", json=missing).status_code == 404
    assert client.post("/reader/word-block/correction", json={}).status_code == 422
    assert len(logged(blocks, "answer_correction")) == 1


def test_the_quiz_page_and_the_reader_share_the_item_screens(app):
    client = TestClient(app)

    def item_screens(page: str, leave: str) -> str:
        html = client.get(page).text
        start, end = html.index('<div class="stage">'), html.index(leave)
        return html[start:end]

    quiz = item_screens("/quiz", 'id="finish-early"')
    assert quiz == item_screens("/reader", 'id="word-block-later"')
    assert quiz == item_screens("/dev/reader", 'id="word-block-later"')
    for element_id in ("word", "prompt", "meaning", "answer-row", "grade-row", "next", "back"):
        assert f'id="{element_id}"' in quiz  # what static/quiz_screens.js drives


def test_the_dev_view_has_blocks_and_a_log_of_its_own_and_gives_no_evidence(app, lexicon):
    dev = app.state.dev_word_blocks
    dev.candidates = FakeCandidates(lexicon)
    dev.now = Clock()
    client = TestClient(app)
    first = client.get(f"/dev/reader/books/{BOOK}/chapters/0/word-block").json()
    body = posted_answer(first["item"], "know", "match")
    step = client.post("/dev/reader/word-block/answer", json=body).json()
    assert step["previous"]["item"] == first["item"]
    dev.correct(first["item"]["showing"], "self_grade", "miss", 1, CORRECTED_AT)
    assert logged(dev, "answer_correction")[0]["observation_correction"] is None
    block = next(iter(dev.state.blocks.values()))
    run_block(dev, dev.current_step(block, dev.now()), lambda word: GOOD)
    assert dev.log.parent.name == "dev" and logged(dev, "card_answer")
    assert {answer["observation"] for answer in logged(dev, "card_answer")} == {None}
    assert not app.state.settings.observations.exists()
    assert not app.state.word_blocks.log.exists()
    # the reader leaves a block with Later
    later = client.get(f"/dev/reader/books/{BOOK}/chapters/1/word-block").json()
    showing = {"showing": later["item"]["showing"]}
    assert client.post("/dev/reader/word-block/later", json=showing).json()["done"] is True
    assert logged(dev, "block_end")[-1]["reason"] == "left_by_reader"
    # a book that is not a retelling has no block
    assert client.get("/reader/books/story/chapters/0/word-block").json()["done"] is True


# ---- the learner model -------------------------------------------------------------------


def test_card_answers_are_quiz_evidence_and_the_fit_takes_nothing_else(blocks, app):
    from leveler.learner.event_replay import QUIZ, occasions

    policy = {}

    def mixed(word):
        return policy.setdefault(word, (GOOD, AGAIN, ("familiar", "recognized"))[len(policy) % 3])

    # time for every item: this test is about the evidence, not the time budget
    blocks.settings = replace(
        blocks.settings, fallback_block_seconds=1e6, block_share_of_reading_time=1e3
    )
    run_block(blocks, blocks.start(BOOK, 0), mixed)
    blocks.now.tick(days=7, minutes=1)
    read_page(blocks, 1, [words_of(blocks, "C", chapter=0)[0], "끝"])
    run_block(blocks, blocks.start(BOOK, 1), mixed)
    kinds = Counter(event["kind"] for event in read_events(blocks.log))
    assert kinds["probe_answer"] and kinds["reading_review"] and kinds["assignment"] == 3

    settings = app.state.settings
    log = read_log(settings.observations)  # the observation log still parses, line by line
    cards = logged(blocks, "card_answer")
    assert [o.id for o in log.observations] == [card["observation"] for card in cards]
    for observation, card in zip(log.observations, cards, strict=True):
        assert observation.kind == "vocabulary_answer" and observation.purpose == "general"
        assert (observation.word, observation.answer) == (card["word"], card["answer"])
        assert observation.follow_up.self_grade == card["self_grade"]
        assert observation.follow_up.path == "self_test" and observation.is_real_word
        screens = [screen.screen for screen in observation.screen_times.screens]
        assert screens == ["answer", "reveal", "self_grade"]
        assert observation.source.startswith("word-block/") and observation.response_ms == 1500
        assert "lane" not in json.dumps(observation.to_dict())
    assert len(read_reading_events(blocks.reading_log.path)) == 2  # the page shown and turned

    # the same evidence as any quiz answer; nothing else of the experiment is an occasion
    quiz = [occasion for occasion in occasions([], log.observations) if occasion.channel == QUIZ]
    assert len(quiz) == len(cards)
    learner = app.state.reader.learner()  # the app's fit, on the logs the experiment wrote
    assert learner is not None and learner.quiz_count == len(cards)
    probed_only = {e["word"] for e in logged(blocks, "probe_answer")} - {c["word"] for c in cards}
    assert probed_only and not probed_only & set(learner.counts)


def test_intervals_in_the_app_are_the_models_own(blocks):
    run_block(blocks, blocks.start(BOOK, 0), lambda word: AGAIN)
    intervals = [a["memory_after"]["interval_days"] for a in logged(blocks, "card_answer")]
    assert max(intervals) * 86400 < 60 and min(intervals) > 0
    assert blocks.settings.desired_retention == 0.80 and STABILITY_MAX == 36500.0


# ---- real candidates ---------------------------------------------------------------------


def test_candidates_come_from_the_section_text_and_from_words_not_in_the_book(
    tmp_path, lexicon_path, lexicon, learner_args
):
    private = tmp_path / "external"
    observations = tmp_path / "observations.jsonl"
    shutil.copy(learner_args[1], observations)
    settings = AppSettings(
        lexicon=lexicon_path,
        private_repo=private,
        data_dir=tmp_path,
        observations=observations,
        facts=Path(learner_args[3]),
        cache_dir=tmp_path / "cache",
        prepare_plans_on_startup=False,
        backup_on_shutdown=False,
        backup_interval_seconds=None,
    )
    source = private / "books" / "story" / "book.md"
    source.parent.mkdir(parents=True)
    source.write_text("# 장\n\n민지가 아침에 바다를 보았다.", encoding="utf-8")
    write_active_run(source, ["민지"])
    text = "민지가 학교에서 친구를 만났다. 친구가 가운(gown)을 입고 책을 읽었다."
    plan = {"words": [{"lemma": "친구", "group": "kept"}, {"lemma": "책", "group": "replace"}]}
    record = {"accepted": True, "quiz": []}
    records = [
        {**record, "id": "s0", "title": "장 (1/2)", "paragraphs": [text], "plan": plan},
        {**record, "id": "s1", "title": "장 (2/2)", "paragraphs": ["나무가 있다."]},
    ]
    run = tmp_path / "run"
    run.mkdir()
    (run / "sections.jsonl").write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    path = write_book(private / "books", "story", run, records)
    dictionary = private / "glosses" / "krdict_glosses.csv"
    dictionary.parent.mkdir()
    rows = ["학교,명사,0,1,초급,school", "친구,명사,0,1,초급,friend", "가운,명사,0,1,초급,gown"]
    rows += ["만나다,동사,0,1,초급,meet", "읽다,동사,0,1,초급,read", "입다,동사,0,1,초급,wear"]
    header = "lemma,pos,homonym,sense,level,equivalent\n"
    dictionary.write_text(header + "\n".join(rows) + "\n", encoding="utf-8")
    bank = QuizBank(
        [
            Item("바다", "NOUN", 900, "sea", "krdict"),  # in the source book
            Item("나무", "NOUN", 800, "tree", "krdict"),  # in another section of the retelling
            Item("하늘", "NOUN", 700, "sky", "krdict"),
            Item("구름", "NOUN", 950, None, None),  # no meaning to reveal
        ],
        [],
    )
    app = create_app(settings, load_quiz_bank=lambda: bank)
    candidates = app.state.word_blocks.candidates

    found, excluded = candidates.in_text(path, 0, tracked={"읽다"})
    by_word = {candidate.word: candidate for candidate in found}
    assert {"학교", "친구", "만나다", "입다"} <= set(by_word)
    assert "민지" not in by_word  # a name
    assert "가운" not in by_word  # shown with an English gloss
    assert "읽다" not in by_word  # tracked already
    assert "책" not in by_word  # no dictionary meaning in the test's dictionary
    assert excluded["already_tracked"] == 1 and excluded["shown_with_english_gloss"] == 1
    assert excluded["no_dictionary_meaning"] >= 1
    assert by_word["친구"].plan_group == "kept" and by_word["학교"].plan_group is None
    assert by_word["학교"].gloss == "school"
    assert by_word["학교"].frequency_rank == candidates.frequency_rank("학교")
    assert all(0.0 <= candidate.tap_chance <= 1.0 for candidate in found)
    # the word block and the reader page give the same number for the same word: one scoring,
    # the word's first use in the section, after the sections before it
    reader = app.state.reader
    compared = 0
    for chapter in range(len(reader.chapters(path))):
        title, body = reader.chapters(path)[chapter]
        page = reader.chapter_data(path, chapter, title, body)
        first_baseline: dict[str, float] = {}
        for word in page["words"].values():
            if word["baseline"] is not None:
                first_baseline.setdefault(word["lemma"], word["baseline"])
        in_chapter, _ = candidates.in_text(path, chapter, tracked=set())
        for candidate in in_chapter:
            assert candidate.tap_chance == pytest.approx(1 - first_baseline[candidate.word])
            compared += 1
    assert compared > len(found)  # more than the first section's

    outside = candidates.out_of_text(path, tracked=set())
    assert [candidate.word for candidate in outside] == ["하늘"]
    assert outside[0].gloss == "sky" and 0.0 <= outside[0].tap_chance <= 1.0
    assert {"바다", "나무", "학교"} <= candidates.book_lemmas(path)
    assert (settings.cache_dir / "word-block" / "chapter-lemmas.json").is_file()

    # and a whole first block on them: too few words, so every band is tried and lanes shrink
    step = app.state.word_blocks.start(BOOK, 0)
    first = logged(app.state.word_blocks, "assignment")[0]
    assert len(first["bands_tried"]) == 4 and first["band"] == [0.0, 1.0]
    assert first["in_text_excluded"]["shown_with_english_gloss"] == 1
    lanes = Counter(word["lane"] for word in first["words"])
    assert lanes["B"] + lanes["C"] + lanes["D"] == len(first["in_text_pool"]) <= 12
    assert lanes["A"] + lanes["E"] == 1  # the one bank word that is nowhere in the book
    assert first["rewrite_run"] == str(run) and not step.done
