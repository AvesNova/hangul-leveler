"""The word block of the five-lane experiment in the app, on synthetic books and logs: the
flow of a block, the scheduler's reviews from cards and from reading, probes, the log and the
state rebuilt from it, what the page is sent, and what reaches the learner model."""

import itertools
import json
import re
import shutil
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from glossary_runs import write_active_run
from leveler.app.main import create_app
from leveler.app.settings import AppSettings
from leveler.app.word_block import SCREEN_ASK, SCREEN_DONE, SCREEN_SHOW, Step, TapTime, WordBlocks
from leveler.lanes.assignment import Candidate
from leveler.lanes.memory import fuzz_delta
from leveler.lanes.state import LaneState, read_events
from leveler.learner.item_bank import Item
from leveler.learner.observations import read_log
from leveler.learner.quiz_session import QuizBank
from leveler.learner.reading_events import ReadingEvent, read_reading_events
from leveler.rewrite.run import write_book
from leveler.scheduling.fsrs7 import STABILITY_MAX
from reading_snapshots import page_snapshot_fields

START = datetime(2026, 12, 17, 9, 0, tzinfo=UTC)
BOOK = "story-rewrite"
TAP = TapTime("2026-12-17T18:00:00.000+09:00", "2026-12-17T18:00:01.500+09:00", 1500, "Asia/Seoul")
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


def run_block(blocks: WordBlocks, step: Step, policy, seconds_per_item: float = 0.0) -> list[str]:
    """Answer every item until the block is done; `policy(word)` gives (answer, self-grade).
    Returns the words in the order shown."""
    shown = []
    while step.screen != SCREEN_DONE:
        assert step.screen == SCREEN_ASK and step.meaning is None
        shown.append(step.word)
        answer, self_grade = policy(step.word)
        blocks.now.tick(seconds=seconds_per_item)
        step = blocks.answer(step.showing, answer, TAP)
        if step.screen == SCREEN_SHOW:
            positive = step.grades[0]
            wanted = self_grade in ("match", "recognized")
            grade = positive if wanted else step.grades[1]
            step = blocks.grade(step.showing, grade, TAP)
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


def words_of(blocks: WordBlocks, lane: str, chapter: int | None = None) -> list[str]:
    return [
        word.word
        for word in blocks.state.words.values()
        if word.lane == lane and chapter in (None, word.chapter)
    ]


# ---- assignment and the flow of a block --------------------------------------------------


def test_the_first_block_assigns_the_section_just_read_late_and_the_next_one(blocks):
    step = blocks.start(BOOK, 0)
    assert step.screen == SCREEN_ASK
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
    assert blocks.start(BOOK, 0).screen == SCREEN_DONE  # a section has one block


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
    blocks.start(BOOK, 0)
    state = blocks.state
    keep = words_of(blocks, "A")[0]
    for word in list(state.words.values()):
        if word.word != keep:
            word.lane = "E"
    block = next(iter(state.blocks.values()))
    step = blocks.resume(block, blocks.now())
    if step.word != keep:  # the item on screen when the others were taken away
        step = blocks.grade(blocks.answer(step.showing, "know", TAP).showing, "match", TAP)
    shown = run_block(blocks, step, lambda word: AGAIN)
    assert shown == [keep] * 3


def test_the_time_budget_ends_a_block_between_items_and_never_inside_a_card(blocks):
    for number in range(3):  # three pages of 200 seconds: the block gets a fifth, 120 seconds
        read_page(blocks, 0, ["가", "나"], seconds=200.0, first_group=2 * number)
    step = blocks.start(BOOK, 0)
    start = logged(blocks, "block_start")[0]
    assert start["reading_seconds"] == 600.0 and start["budget_seconds"] == pytest.approx(120.0)
    assert start["budget_from"] == "page_times"
    step = blocks.grade(blocks.answer(step.showing, "know", TAP).showing, "match", TAP)
    assert step.screen == SCREEN_ASK
    blocks.now.tick(seconds=121)
    step = blocks.answer(step.showing, "know", TAP)
    assert step.screen == SCREEN_SHOW  # the card on screen is finished
    assert blocks.grade(step.showing, "match", TAP).screen == SCREEN_DONE
    end = logged(blocks, "block_end")[0]
    assert end["reason"] == "time_budget_spent" and end["cut_short_by_budget"] is True
    assert end["left"]["new_cards"] > 0 and end["showings"] == 2
    assert len(logged(blocks, "card_answer")) == 2


def test_the_reader_can_leave_a_block_and_what_is_left_stays_due(blocks):
    step = blocks.start(BOOK, 0)
    assert blocks.leave(step.showing).screen == SCREEN_DONE
    assert logged(blocks, "block_end")[0]["reason"] == "left_by_reader"
    assert blocks.start(BOOK, 0).screen == SCREEN_DONE
    assert blocks.start(BOOK, 1).screen == SCREEN_ASK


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
    for review in (read, tapped):
        assert review["applied"] and review["page_view"] == str(shown.page_view)
        assert review["page_shown"] == page_start.isoformat()
        assert datetime.fromisoformat(review["page_turned"]) == page_start + timedelta(seconds=60)
        assert review["desired_retention"] == 0.80 and review["fuzz_draw"] == 0.5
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
    run_block(blocks, blocks.resume(open_block, blocks.now()), lambda word: GOOD)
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
    while step.screen != SCREEN_DONE:
        word = state.words[step.word]
        is_probe = not word.probe_done and word.probe_due <= blocks.now()
        showing = step.showing
        step = blocks.answer(showing, "familiar", TAP)
        if is_probe:
            probed.append(word.word)
            if word.probe_verified:
                assert step.screen == SCREEN_SHOW and step.showing == showing
                assert step.grades == ("recognized", "unrecognized")
                step = blocks.grade(showing, "recognized", TAP)
            else:
                assert step.showing != showing  # nothing is revealed: straight to the next item
        else:
            step = blocks.grade(showing, "recognized", TAP)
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
    step = blocks.start(BOOK, 1)
    step = blocks.answer(step.showing, "know", TAP)  # the server stops in the middle of an item
    assert comparable(LaneState.from_log(blocks.log)) == comparable(blocks.state)

    restarted = WordBlocks(app.state.reader, blocks.reading_log, lambda: QuizBank([], []), None)
    restarted.candidates, restarted.now = blocks.candidates, blocks.now
    restarted.fuzz_draw = blocks.fuzz_draw
    assert comparable(restarted.state) == comparable(blocks.state)
    again = restarted.start(BOOK, 1)
    assert (again.screen, again.showing, again.word) == (step.screen, step.showing, step.word)
    run_block(restarted, restarted.grade(again.showing, again.grades[0], TAP), lambda word: GOOD)
    assert restarted.start(BOOK, 1).screen == SCREEN_DONE
    kinds = Counter(event["kind"] for event in read_events(blocks.log))
    assert kinds["block_start"] == kinds["block_end"] == 2
    assert kinds["card_answer"] + kinds["probe_answer"] <= kinds["item_shown"]
    for event in read_events(blocks.log):  # every line stands on its own: id, kind, UTC time
        assert event["id"] and datetime.fromisoformat(event["time"]).utcoffset() == timedelta(0)
    check = next(e for e in read_events(blocks.log) if e["kind"] == "reading_review")
    assert (check["outcome"], check["grade"]) == ("check", "HARD")


def test_an_answer_posted_twice_is_recorded_once(blocks):
    step = blocks.start(BOOK, 0)
    shown = blocks.answer(step.showing, "know", TAP)
    assert blocks.answer(step.showing, "new", TAP) == shown  # the first answer stands
    following = blocks.grade(step.showing, "match", TAP)
    assert blocks.grade(step.showing, "miss", TAP).screen == SCREEN_ASK
    assert len(logged(blocks, "first_answer")) == len(logged(blocks, "card_answer")) == 1
    assert logged(blocks, "card_answer")[0]["grade"] == "GOOD"
    assert following.showing != step.showing
    with pytest.raises(ValueError):
        blocks.grade(blocks.answer(following.showing, "know", TAP).showing, "recognized", TAP)


# ---- what the page is sent ---------------------------------------------------------------

MARKERS = re.compile(
    r"lane|bucket|probe|timing|pre.?teach|verif|pool|in.text|out.of.text|"
    r"card|yardstick|=\"[A-E]\"",
    re.IGNORECASE,
)


def test_nothing_sent_to_the_page_says_what_an_item_is(blocks, app):
    client = TestClient(app)
    run_block(blocks, blocks.start(BOOK, 0), lambda word: GOOD)
    blocks.now.tick(days=7, minutes=1)  # probes and cards in one block
    tap = {"shown_at": TAP.shown_at, "answered_at": TAP.answered_at}
    tap |= {"duration_ms": "1500", "time_zone": "Asia/Seoul"}
    response = client.get(f"/reader/books/{BOOK}/chapters/1/word-block")
    sent = [client.get(f"/reader/books/{BOOK}/chapters/1").text]
    screens = {}  # showing -> the html of its first screen
    while "HX-Trigger" not in response.headers:
        html = response.text
        sent.append(html + json.dumps(dict(response.headers)))
        showing = re.search(r'name="showing" value="([0-9a-f]{32})"', html).group(1)
        if 'name="answer"' in html:
            screens[showing] = html
            form = {"showing": showing, "answer": "know", **tap}
            response = client.post("/reader/word-block/answer", data=form)
        else:
            form = {"showing": showing, "grade": "match", **tap}
            response = client.post("/reader/word-block/grade", data=form)
        assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    assert response.headers["HX-Trigger"] == "wordBlockDone" and not response.text.strip()
    for text in sent:
        assert not MARKERS.search(text), MARKERS.search(text)
    shown = {e["showing"]: e for e in logged(blocks, "item_shown") if e["showing"] in screens}
    kinds = Counter(event["item"] for event in shown.values())
    assert kinds["probe"] >= 40 and kinds["card"] > 0
    # but for the word and the opaque id, a probe's screen and a card's are the same markup
    bare = {
        screens[showing].replace(showing, "ID").replace(event["word"], "WORD")
        for showing, event in shown.items()
    }
    assert len(bare) == 1
    # the order mixes the two kinds: neither comes as one run
    order = [shown[showing]["item"] for showing in screens]
    assert 2 < sum(first != second for first, second in zip(order, order[1:], strict=False))
    unknown = {"showing": "0" * 32, "answer": "know", **tap}
    assert client.post("/reader/word-block/answer", data=unknown).status_code == 404
    assert client.post("/reader/word-block/answer", data={"showing": "x"}).status_code == 422


def test_the_dev_view_has_blocks_and_a_log_of_its_own_and_gives_no_evidence(app, lexicon):
    dev = app.state.dev_word_blocks
    dev.candidates = FakeCandidates(lexicon)
    dev.now = Clock()
    client = TestClient(app)
    html = client.get(f"/dev/reader/books/{BOOK}/chapters/0/word-block").text
    assert 'hx-post="/dev/reader/word-block/answer"' in html
    run_block(dev, dev.resume(next(iter(dev.state.blocks.values())), dev.now()), lambda w: GOOD)
    assert dev.log.parent.name == "dev" and logged(dev, "card_answer")
    assert {answer["observation"] for answer in logged(dev, "card_answer")} == {None}
    assert not app.state.settings.observations.exists()
    assert not app.state.word_blocks.log.exists()
    # a book that is not a retelling has no block
    assert "HX-Trigger" in client.get("/reader/books/story/chapters/0/word-block").headers


# ---- the learner model -------------------------------------------------------------------


def test_card_answers_are_quiz_evidence_and_the_fit_takes_nothing_else(blocks, app):
    from leveler.learner.event_replay import QUIZ, occasions

    policy = {}

    def mixed(word):
        return policy.setdefault(word, (GOOD, AGAIN, ("familiar", "recognized"))[len(policy) % 3])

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
    assert first["rewrite_run"] == str(run) and step.screen == SCREEN_ASK
