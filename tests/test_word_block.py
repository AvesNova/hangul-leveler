"""The word block of the five-lane experiment in the app, on synthetic books and logs: the
flow of a block, the scheduler's reviews from cards and from reading, probes, the log and the
state rebuilt from it, what the page is sent, and what reaches the learner model."""

import itertools
import json
import re
import shutil
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from glossary_runs import write_active_run
from leveler.app.main import create_app
from leveler.app.settings import AppSettings
from leveler.app.word_block import Step, WordBlocks
from leveler.books.blocks import page_group_count
from leveler.lanes.assignment import Candidate
from leveler.lanes.block import block_generator, draw_next_item, recall_at
from leveler.lanes.memory import fuzz_delta, review
from leveler.lanes.settings import LaneSettings
from leveler.lanes.state import Block, LaneState, read_events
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
RECALL = ("show_answer", "recall_grade")
NEW_WORD = "New word"
RECALL_CARD = "Card: try to recall it"
QUICK_CHECK = "Quick check: your first guess"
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
        # lemma -> eojeol position of its first occurrence in the next section, set by tests
        self.first_occurrence_of: dict[str, int] = {}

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

    def first_occurrences(self, book_path, chapter, lemmas, start=0):
        return {w: at for w, at in self.first_occurrence_of.items() if w in lemmas and at >= start}

    def book_lemmas(self, book_path):
        return set()


def rewritten_book(private: Path, sections: int = 3) -> None:
    """A rewritten book of `sections` sections of one three-eojeol paragraph; the second
    section has two (six eojeol)."""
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
            "paragraphs": ["민지가 학교에 갔다."] * (2 if number == 1 else 1),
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
    screens,
    answer: str | None,
    self_grade: str | None,
    milliseconds: int = 1500,
    recalled: str | None = None,
) -> ScreenTimes:
    """What the page's timeline sends for an item with these screens: `milliseconds` (1.5
    seconds unless given) on each."""
    choices = {"answer": answer, "reveal": None, "self_grade": self_grade}
    choices |= {"show_answer": None, "recall_grade": recalled}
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
    only when the item shows its meaning. A card in recall format gets the recall answer of
    the same grade: "knew" for know and match (Good), "did_not_know" for anything else."""
    item = step.item
    if item.screens == RECALL:
        recalled = "knew" if (answer, self_grade) == GOOD else "did_not_know"
        times = screen_times(RECALL, None, None, milliseconds_per_screen, recalled)
        return blocks.answer(item.showing, None, None, times, recalled)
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


def without_extra_items(blocks: WordBlocks) -> None:
    """From now on the service finds no word for an extra item (as with an empty pool, or
    without a learner model): only tracked words are shown."""
    blocks.draw_extra_item = lambda block: None


def card_words(blocks: WordBlocks, shown: list[str]) -> Counter:
    """How often each tracked word was shown, of the words shown in order `shown`."""
    return Counter(word for word in shown if word in blocks.state.words)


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
    assert "budget_seconds" not in start and "budget_from" not in start
    assert "block_share_of_reading_time" not in start["settings"]
    assert start["settings"]["items_between_showings"] == 2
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
    assert end["reason"] == "nothing_left" and "cut_short_by_budget" not in end
    assert end["left"] == {"probes": 0, "due_cards": 0, "new_cards": 0}
    # every card shown is listed with why it is not shown again: due long after the return
    assert {card["word"] for card in end["cards_left"]} == expected
    assert {card["reason"] for card in end["cards_left"]} == {"due_after_return"}
    for shown_event in logged(blocks, "item_shown"):
        assert shown_event["reason"] == "new" and shown_event["due"] is None
        assert shown_event["candidates"]["showable"] >= 1 and shown_event["step"] == 1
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


def test_failed_cards_come_back_spaced_by_two_other_items_until_they_are_set_aside(blocks):
    shown = run_block(blocks, blocks.start(BOOK, 0), lambda word: AGAIN, seconds_per_item=2.0)
    counts = card_words(blocks, shown)
    # no cap: every card came back until its eighth failure made it a leech
    assert len(counts) == 20 and set(counts.values()) == {8}
    for index, word in enumerate(shown):  # at least two other items between two showings
        assert word not in shown[index + 1 : index + 3]
    answers = logged(blocks, "card_answer")
    assert {answer["grade"] for answer in answers} == {"AGAIN"}
    repeats = [answer for answer in answers if answer["memory_before"] is not None]
    assert len(repeats) == len(answers) - len(counts) == 7 * 20
    for answer in repeats:
        # the real time since the word's last showing went into the model, however short
        before = datetime.fromisoformat(answer["memory_before"]["last_review"])
        after = datetime.fromisoformat(answer["memory_after"]["last_review"])
        assert answer["elapsed_days"] == pytest.approx((after - before).total_seconds() / 86400)
        assert answer["memory_after"]["interval_days"] * 86400 < 60  # no minimum interval
    again = [event for event in logged(blocks, "item_shown") if event["memory"] is not None]
    assert {event["reason"] for event in again} <= {"due", "better_early"}
    # the last cards had no other card left to space them: extra items did
    assert shown_lines(blocks)[-2:] == [("extra", "extra"), ("card", "due")]
    assert len(logged(blocks, "card_set_aside")) == 20
    end = logged(blocks, "block_end")[0]
    assert end["reason"] == "cards_left_for_after_the_reading"
    reasons = {card["word"]: card["reason"] for card in end["cards_left"]}
    assert set(reasons) == set(counts) and set(reasons.values()) == {"leech"}
    # what is still due carries to the next block
    blocks.now.tick(minutes=30)
    again = run_block(blocks, blocks.start(BOOK, 1), lambda word: GOOD)
    assert set(counts) <= set(again)


def test_a_card_failed_seven_times_keeps_coming_back_and_the_eighth_failure_sets_it_aside(blocks):
    step, (keep,) = block_with_cards_of(blocks, 1)
    block = blocks.state.blocks[blocks.state.block_of_section[BOOK, 0]]
    before = len(logged(blocks, "item_shown")) - 1
    shown = []
    for failures in range(1, 8):
        while step.item.word != keep:  # the fillers: nothing else is left in the block
            shown.append(step.item.word)
            blocks.now.tick(seconds=20)
            step = give(blocks, step, "familiar", "recognized")
        shown.append(keep)
        blocks.now.tick(seconds=20)
        step = give(blocks, step, *AGAIN)
        assert not step.done and step.item.word != keep
        assert block.card_failures(keep) == failures
    assert shown.count(keep) == 7 and not logged(blocks, "card_set_aside")
    # two extra items between any two showings, each a word of its own
    assert [index for index, word in enumerate(shown) if word == keep] == list(range(0, 19, 3))
    assert len(set(shown)) == 13
    lines = logged(blocks, "item_shown")[before:]
    assert [(line["item"], line["reason"]) for line in lines[:4]] == [
        ("card", "new"),
        ("extra", "extra"),
        ("extra", "extra"),
        ("card", "due"),
    ]
    assert lines[-1]["candidates"] == {
        "probes_due": 0,
        "showable": 0,
        "waiting": 1,
        "better_early": 0,
        "extra_items_shown": 12,
        "set_aside": 0,
    }
    for _ in range(2):  # the two fillers before the eighth showing
        blocks.now.tick(seconds=20)
        step = give(blocks, step, "familiar", "recognized")
    assert step.item.word == keep
    memory_before = blocks.state.words[keep].memory
    blocks.now.tick(seconds=20)
    failed_at = blocks.now()
    assert give(blocks, step, *AGAIN).done  # the eighth failure: no filler, the block ends

    memory = blocks.state.words[keep].memory
    expected, _ = review(memory_before, Grade.AGAIN, failed_at, 0.80, 0.5)
    assert memory == expected  # the failure itself is a review like any other
    card = logged(blocks, "card_answer")[-1]
    assert (card["showing_in_block"], card["failures_in_block"]) == (8, 8)
    (set_aside,) = logged(blocks, "card_set_aside")
    assert (set_aside["word"], set_aside["lane"], set_aside["reason"]) == (keep, "A", "leech")
    assert (set_aside["failures"], set_aside["leech_failures_per_block"]) == (8, 8)
    assert set_aside["showings_in_block"] == 8 and set_aside["showing"] == card["showing"]
    assert set_aside["memory"] == memory.to_dict() == card["memory_after"]
    assert set_aside["block"] == card["block"] and set_aside["time"] == card["time"]
    end = logged(blocks, "block_end")[0]
    assert end["reason"] == "cards_left_for_after_the_reading"
    (left,) = end["cards_left"]
    assert (left["word"], left["reason"], left["can_be_shown"]) == (keep, "leech", False)
    assert (left["showings_in_block"], left["failures_in_block"]) == (8, 8)
    assert left["due"] == memory.due.isoformat()
    assert end["left"]["due_cards"] == 0  # due 36 seconds after the failure, as ever
    assert len(logged(blocks, "item_shown")) - before == 8 + 14

    # the state rebuilt from the log sets it aside too
    replayed = LaneState.from_log(blocks.log)
    assert replayed.blocks[end["block"]].set_aside == {keep}
    assert replayed.blocks[end["block"]].card_failures(keep) == 8
    # the next block: the card is due and shown again, and the count starts afresh
    blocks.now.tick(minutes=30)
    step = blocks.start(BOOK, 1)
    following = blocks.state.blocks[blocks.state.block_of_section[BOOK, 1]]
    assert blocks.state.words[keep].memory == memory and following.card_failures(keep) == 0
    again = run_block(blocks, step, lambda word: GOOD)
    assert keep in again
    back = next(e for e in logged(blocks, "item_shown") if e["block"] == following.id)
    assert (back["word"], back["reason"], back["format"]) == (keep, "due", "recall")
    assert len(logged(blocks, "card_set_aside")) == 1


def answers_in_turn(word: str, answers: list) -> callable:
    """A policy for `run_block`: `word` gets `answers` in turn, every other word Good."""
    turn = iter(answers)
    return lambda shown: next(turn) if shown == word else GOOD


def test_a_typical_new_card_fails_comes_back_when_due_and_then_waits_for_hours(blocks):
    step, keep = block_with_cards_of(blocks, 3)
    failed = step.item.word
    policy = answers_in_turn(failed, [AGAIN, GOOD])
    shown = run_block(blocks, step, policy, seconds_per_item=20.0)
    # two other items, forty seconds: the failed card (interval 36 seconds) is due
    assert shown[0] == shown[3] == failed and len(shown) == 4
    back = logged(blocks, "item_shown")[-1]
    assert (back["word"], back["reason"]) == (failed, "due")
    assert datetime.fromisoformat(back["due"]) <= datetime.fromisoformat(back["time"])
    assert back["candidates"] == {
        "probes_due": 0,
        "showable": 1,
        "waiting": 0,
        "better_early": 0,
        "extra_items_shown": 0,
        "set_aside": 0,
    }
    assert back["step"] == 1 and back["return_seconds"] == 1800.0
    assert back["recall_now"] < 0.80 and back["expected_return_seconds"] == 1800.0
    # answered Good, it is due hours later: after the return, half an hour away
    memory = blocks.state.words[failed].memory
    assert timedelta(hours=5) < memory.due - blocks.now() < timedelta(hours=8)
    end = logged(blocks, "block_end")[0]
    assert end["reason"] == "nothing_left" and end["expected_return_seconds"] == 1800.0
    assert {card["word"] for card in end["cards_left"]} == set(keep)
    assert {card["reason"] for card in end["cards_left"]} == {"due_after_return"}
    left = next(card for card in end["cards_left"] if card["word"] == failed)
    assert left["showings_in_block"] == 2 and left["due"] == memory.due.isoformat()
    assert left["recall_now"] > left["recall_at_return"] > 0.80


def test_a_card_that_falls_due_during_the_reading_is_left_when_the_return_is_closer(blocks):
    step, _ = block_with_cards_of(blocks, 3)
    failed = step.item.word
    run_block(blocks, step, answers_in_turn(failed, [AGAIN, GOOD]), seconds_per_item=20.0)
    memory = blocks.state.words[failed].memory
    # the next block starts 20 minutes before the card is due; the return is 30 minutes away
    blocks.now.time = memory.due - timedelta(minutes=20)
    shown = run_block(blocks, blocks.start(BOOK, 1), lambda word: GOOD, seconds_per_item=1.0)
    assert failed not in shown
    end = logged(blocks, "block_end")[1]
    assert end["reason"] == "cards_left_for_after_the_reading"
    (left,) = [card for card in end["cards_left"] if card["word"] == failed]
    assert left["reason"] == "closer_after_reading" and left["showings_in_block"] == 0
    at = datetime.fromisoformat(end["time"])
    assert at < datetime.fromisoformat(left["due"]) < at + timedelta(seconds=1800)
    assert left["recall_now"] == recall_at(memory, at)
    assert left["recall_at_return"] == recall_at(memory, at + timedelta(seconds=1800))
    assert abs(left["recall_now"] - 0.80) >= abs(left["recall_at_return"] - 0.80)
    assert left["recall_now"] > 0.80 > left["recall_at_return"]
    # the same card five minutes before it is due: now is closer, and it is shown early
    blocks.now.time = memory.due - timedelta(minutes=5)
    shown = run_block(blocks, blocks.start(BOOK, 2), lambda word: GOOD, seconds_per_item=1.0)
    assert failed in shown
    early = next(e for e in logged(blocks, "item_shown")[::-1] if e["word"] == failed)
    assert early["reason"] == "better_early"
    assert abs(early["recall_now"] - 0.80) < abs(early["recall_at_return"] - 0.80)


# ---- gap fillers: probes, then extra items -----------------------------------------------


def make_probes_due(blocks: WordBlocks, count: int, keep: list[str]) -> set[str]:
    """Make the probes of `count` words that have no card in the test due now."""
    others = [word for word in blocks.state.words.values() if word.word not in keep]
    for word in others[:count]:
        word.probe_due = blocks.now()
    return {word.word for word in others[:count]}


def shown_lines(blocks: WordBlocks, after: int = 0) -> list[tuple[str, str]]:
    """(item kind, reason) of the block's items in the order shown, from number `after` on."""
    return [(e["item"], e["reason"]) for e in logged(blocks, "item_shown")[after:]]


def test_a_single_failed_card_gets_extra_items_until_it_can_be_shown_again(blocks, app):
    step, (keep,) = block_with_cards_of(blocks, 1)
    before = len(logged(blocks, "item_shown"))
    pool = blocks.candidates.out_of_text(None, set(blocks.state.words))
    blocks.now.tick(seconds=20)
    step = give(blocks, step, *AGAIN)  # due 36 seconds later; no probe is due
    shown = [keep]
    for _ in range(2):  # two other items, forty seconds: spaced, and due
        shown.append(step.item.word)
        blocks.now.tick(seconds=20)
        step = give(blocks, step, "familiar", "recognized")
    shown.append(step.item.word)
    assert shown[3] == keep and len(set(shown)) == 3  # never the same word twice running
    assert shown_lines(blocks, before) == [("extra", "extra")] * 2 + [("card", "due")]
    first, second = logged(blocks, "item_shown")[before : before + 2]
    assert (first["step"], first["lane"], first["memory"]) == (2, None, None)
    assert first["candidates"] == {
        "probes_due": 0,
        "showable": 0,
        "waiting": 1,
        "better_early": 0,
        "extra_items_shown": 0,
        "set_aside": 0,
    }
    # the word: not tracked, drawn uniformly from the out-of-text words, never drawn again
    for number, line in enumerate((first, second)):
        extra = line["extra"]
        assert extra["word"] == line["word"] and line["word"] not in blocks.state.words
        assert extra["pool_size"] == len(pool) - number
        assert extra["selection_probability"] == 1 / extra["pool_size"]
        assert extra["gloss"] == f"({line['word']})" and extra["part_of_speech"] == "NOUN"
        assert extra["verified_probability"] == (0.30 if extra["verified"] else 0.70)
    assert first["word"] in {c.word for c in pool} and blocks.state.extra_words == set(shown[1:3])
    answers = logged(blocks, "extra_answer")
    assert [answer["word"] for answer in answers] == shown[1:3]
    blocks.now.tick(seconds=5)
    assert give(blocks, step, *GOOD).done
    end = logged(blocks, "block_end")[0]
    assert end["reason"] == "nothing_left"
    assert [card["reason"] for card in end["cards_left"]] == ["due_after_return"]
    # its answers are quiz evidence like any other, and say where they come from
    evidence = read_log(app.state.settings.observations).observations
    extras = [o for o in evidence if o.source.startswith("word-block-extra/")]
    assert [o.word for o in extras] == shown[1:3]
    for observation, answer, line in zip(extras, answers, (first, second), strict=True):
        assert observation.id == answer["observation"] == f"word-block-extra-{line['showing']}"
        assert observation.kind == "vocabulary_answer" and observation.answer == "familiar"
        assert observation.selection.design == "word_block_extra_uniform"
        assert observation.selection.probability == line["extra"]["selection_probability"]
        assert observation.selection.parameters == {"pool_size": line["extra"]["pool_size"]}
        verified = line["extra"]["verified"]
        assert observation.follow_up.path == ("self_test" if verified else "none")
        assert observation.follow_up.self_grade == ("recognized" if verified else None)
        assert observation.follow_up.path_probability == line["extra"]["verified_probability"]
    # the state rebuilt from the log knows the extra items
    replayed = LaneState.from_log(blocks.log)
    assert replayed.extra_items == blocks.state.extra_items
    assert replayed.showings == blocks.state.showings


def test_a_single_failed_card_is_left_with_reason_spacing_when_no_filler_can_be_had(blocks):
    step, (keep,) = block_with_cards_of(blocks, 1)
    without_extra_items(blocks)
    blocks.now.tick(seconds=3)
    assert give(blocks, step, *AGAIN).done  # the reading is the spacer
    assert [event["word"] for event in logged(blocks, "item_shown")].count(keep) == 1
    end = logged(blocks, "block_end")[0]
    assert end["reason"] == "cards_left_for_after_the_reading"
    (card,) = end["cards_left"]
    assert (card["word"], card["reason"], card["showings_in_block"]) == (keep, "spacing", 1)
    memory = blocks.state.words[keep].memory
    assert card["due"] == memory.due.isoformat() and card["return_seconds"] == 1800.0
    assert memory.due - blocks.now() < timedelta(minutes=1)  # due long before the return
    assert card["recall_at_return"] == recall_at(memory, blocks.now() + timedelta(seconds=1800))
    # after the reading it is due, and shown
    blocks.now.tick(minutes=30)
    assert keep in run_block(blocks, blocks.start(BOOK, 1), lambda word: GOOD)


def test_extra_items_have_no_limit_and_they_look_like_probes(blocks):
    """With a clock that stands still a failed card never falls due: extra items go on, far
    past the twenty a block once showed at most, until the card is due."""
    step, (keep,) = block_with_cards_of(blocks, 1)
    before = len(logged(blocks, "item_shown"))
    step = give(blocks, step, *AGAIN)
    sent = []
    for _ in range(45):
        assert not step.done and step.item.word != keep
        sent.append(step.to_dict()["item"])
        step = give(blocks, step, "know", "match")
    lines = logged(blocks, "item_shown")[before:-1]
    assert [line["item"] for line in lines] == ["extra"] * 45
    assert [line["candidates"]["extra_items_shown"] for line in lines] == list(range(45))
    words = [line["word"] for line in lines]
    assert len(set(words)) == 45 and not set(words) & set(blocks.state.words)
    assert "extra_items_per_block" not in logged(blocks, "block_start")[0]["settings"]
    assert "showings_per_card_per_block" not in logged(blocks, "block_start")[0]["settings"]
    assert logged(blocks, "block_start")[0]["settings"]["leech_failures_per_block"] == 8
    # time passes: after one more filler the card is due, and shown
    blocks.now.tick(seconds=40)
    step = give(blocks, step, "know", "match")
    assert step.item.word == keep and step.item.screens == RECALL
    assert give(blocks, step, *GOOD).done
    end = logged(blocks, "block_end")[0]
    assert end["reason"] == "nothing_left" and end["showings"] == before + 47
    # what the page got: a probe's JSON, with the meaning for about three in ten
    shapes = Counter()
    for item, line in zip(sent, lines, strict=True):
        assert set(item) == {"showing", "word", "label", "follow_up"}
        assert item["label"] == QUICK_CHECK and line["format"] == "quick_check"
        verified = line["extra"]["verified"]
        expected = {"screens": list(WITH_MEANING if verified else ["answer"])}
        assert item["follow_up"] == expected | {
            "meaning": f"({item['word']})" if verified else None
        }
        shapes[verified] += 1
        assert not MARKERS.search(json.dumps(item, ensure_ascii=False))
    assert shapes[True] and shapes[False]


def test_a_card_due_in_forty_seconds_gets_fillers_until_it_is_due(blocks):
    step, (keep,) = block_with_cards_of(blocks, 1)
    (probed,) = make_probes_due(blocks, 1, [keep])
    before = len(logged(blocks, "item_shown"))
    blocks.now.tick(seconds=10)
    failed_at = blocks.now()
    step = give(blocks, step, *AGAIN)  # due 36 seconds later
    shown = run_block(blocks, step, lambda word: GOOD, seconds_per_item=10.0)
    lines = logged(blocks, "item_shown")[before:]
    # the due probe first, then extra items: two fillers for the spacing, two more for the time
    assert [(line["item"], line["reason"]) for line in lines] == [
        ("probe", "spacer"),
        ("extra", "extra"),
        ("extra", "extra"),
        ("extra", "extra"),
        ("card", "due"),
    ]
    assert shown[0] == probed and shown[-1] == keep and len(set(shown)) == 5
    assert [line["candidates"]["waiting"] for line in lines[:4]] == [1] * 4
    assert [line["step"] for line in lines] == [2, 2, 2, 2, 1]
    assert datetime.fromisoformat(lines[-1]["time"]) == failed_at + timedelta(seconds=40)
    assert logged(blocks, "block_end")[0]["reason"] == "nothing_left"


def test_probes_fill_the_wait_before_any_extra_item_and_the_rest_come_at_the_end(blocks):
    step, (keep,) = block_with_cards_of(blocks, 1)
    probed = make_probes_due(blocks, 4, [keep])
    before = len(logged(blocks, "item_shown"))
    blocks.now.tick(seconds=20)
    step = give(blocks, step, *AGAIN)
    shown = run_block(blocks, step, lambda word: GOOD, seconds_per_item=20.0)
    assert shown[2] == keep and set(shown) == probed | {keep}
    assert shown_lines(blocks, before) == [
        ("probe", "spacer"),
        ("probe", "spacer"),
        ("card", "due"),
        ("probe", "probe"),
        ("probe", "probe"),
    ]
    assert [line["step"] for line in logged(blocks, "item_shown")[before:]] == [2, 2, 1, 4, 4]
    assert not blocks.state.extra_items and not logged(blocks, "extra_answer")
    end = logged(blocks, "block_end")[0]
    assert end["reason"] == "nothing_left" and end["left"]["probes"] == 0


def test_every_due_probe_is_shown_and_no_extra_item_when_no_card_is_waiting(blocks):
    step, (keep,) = block_with_cards_of(blocks, 1)
    probed = make_probes_due(blocks, 3, [keep])
    before = len(logged(blocks, "item_shown"))
    shown = run_block(blocks, step, lambda word: GOOD, seconds_per_item=2.0)
    assert shown == [keep, *shown[1:]] and set(shown[1:]) == probed
    lines = logged(blocks, "item_shown")[before:]
    assert [(line["item"], line["reason"], line["step"]) for line in lines] == [
        ("probe", "probe", 4)
    ] * 3
    assert [line["candidates"]["probes_due"] for line in lines] == [3, 2, 1]
    assert not blocks.state.extra_items
    end = logged(blocks, "block_end")[0]
    assert end["reason"] == "nothing_left" and end["left"]["probes"] == 0


def test_a_word_that_was_an_extra_item_is_never_assigned_to_a_lane(blocks):
    step, _ = block_with_cards_of(blocks, 1)
    step = give(blocks, step, *AGAIN)
    run_block(blocks, step, lambda word: GOOD, seconds_per_item=20.0)
    extras = blocks.state.extra_words
    assert len(extras) == 2
    asked_with = []
    out_of_text = blocks.candidates.out_of_text

    def recorded(book_path, tracked):
        asked_with.append(set(tracked))
        return out_of_text(book_path, tracked)

    blocks.candidates.out_of_text = recorded
    blocks.now.tick(minutes=30)
    blocks.start(BOOK, 1)  # assigns section 2
    assignment = logged(blocks, "assignment")[-1]
    assert assignment["chapter"] == 2 and asked_with and extras <= asked_with[0]
    assert not extras & {word["word"] for word in assignment["words"]}
    assert not extras & set(blocks.state.words)
    assert LaneState.from_log(blocks.log).extra_words == extras  # known after a restart too


def test_an_extra_item_can_be_corrected_and_the_correction_reaches_the_evidence(blocks, app):
    step, _ = block_with_cards_of(blocks, 1)
    blocks.now.tick(seconds=20)
    extra_step = give(blocks, step, *AGAIN)
    blocks.now.tick(seconds=20)
    following = give(blocks, extra_step, "new", "unrecognized")
    showing = extra_step.item.showing
    assert following.previous.item == extra_step.item and following.previous.answer == "new"
    memories = {word.word: word.memory for word in blocks.state.words.values()}
    blocks.correct(showing, "answer", "know", 1, CORRECTED_AT)
    (line,) = logged(blocks, "answer_correction")
    assert (line["item"], line["lane"], line["word"]) == ("extra", None, extra_step.item.word)
    assert (line["old"], line["new"], line["answer"]) == ("new", "know", "know")
    assert blocks.state.showings[showing].answer == "know"
    assert {word.word: word.memory for word in blocks.state.words.values()} == memories
    evidence = read_log(app.state.settings.observations)
    (correction,) = evidence.corrections
    assert correction.id == line["observation_correction"]
    assert correction.target == f"word-block-extra-{showing}"
    assert (correction.field, correction.old, correction.new) == ("answer", "new", "know")
    assert LaneState.from_log(blocks.log).showings[showing] == blocks.state.showings[showing]


def test_extra_items_of_the_dev_view_are_no_evidence(app, lexicon):
    dev = app.state.dev_word_blocks
    dev.candidates = FakeCandidates(lexicon)
    dev.now = Clock()
    step, _ = block_with_cards_of(dev, 1)
    step = give(dev, step, *AGAIN)
    run_block(dev, step, lambda word: GOOD, seconds_per_item=20.0)
    answers = logged(dev, "extra_answer")
    assert len(answers) == 2 and {answer["observation"] for answer in answers} == {None}
    assert not app.state.settings.observations.exists()


# ---- the next opportunity of a word whose readings are reviews ---------------------------


@pytest.mark.parametrize(
    ("lane", "first_occurrence", "outcome"),
    [
        ("B", 1, "better_early"),  # the scheduler is not told about reading: the next block
        ("C", None, "better_early"),  # not in the next section: the next block
        ("C", 1, "closer_after_reading"),  # read ten minutes from now: that is closer
        ("C", 0, "due_after_return"),  # read at once: before it is due
        ("C", 2, "better_early"),  # read twenty minutes from now: now is closer
    ],
)
def test_a_word_read_early_in_the_next_section_is_left_for_the_reading(
    blocks, lane, first_occurrence, outcome
):
    step, _ = block_with_cards_of(blocks, 3)
    failed = step.item.word
    run_block(blocks, step, answers_in_turn(failed, [AGAIN, GOOD]), seconds_per_item=20.0)
    memory = blocks.state.words[failed].memory  # the same memory state in every case
    blocks.state.words[failed].lane = lane
    if first_occurrence is not None:
        blocks.candidates.first_occurrence_of[failed] = first_occurrence
    # eight minutes before the card is due; the next block is expected half an hour later, and
    # the next section has three eojeol: ten minutes each
    blocks.now.time = memory.due - timedelta(minutes=8)
    shown = run_block(blocks, blocks.start(BOOK, 1), lambda word: GOOD, seconds_per_item=1.0)
    start = logged(blocks, "block_start")[1]
    assert (start["expected_return_seconds"], start["next_section_eojeol"]) == (1800.0, 3)
    seconds = 1800.0
    if lane == "C" and first_occurrence is not None:
        seconds = 600.0 * first_occurrence
        assert start["reading_review_returns"] == [
            {"word": failed, "first_occurrence_eojeol": first_occurrence, "seconds": seconds}
        ]
    else:
        assert start["reading_review_returns"] == []
    assert LaneState.from_log(blocks.log).blocks[start["block"]].return_seconds(failed) == seconds
    assert (failed in shown) == (outcome == "better_early")
    if outcome == "better_early":
        line = next(e for e in logged(blocks, "item_shown")[::-1] if e["word"] == failed)
        assert line["reason"] == "better_early"
        assert abs(line["recall_now"] - 0.80) < abs(line["recall_at_return"] - 0.80)
    else:
        end = logged(blocks, "block_end")[1]
        left = [card for card in end["cards_left"] if card["word"] == failed]
        if outcome == "due_after_return":  # no decision: the block does not list the card
            assert left == []
            return
        (line,) = left
        assert line["reason"] == outcome
        assert abs(line["recall_now"] - 0.80) >= abs(line["recall_at_return"] - 0.80)
    at = datetime.fromisoformat(line["time"] if "time" in line else end["time"])
    assert line["return_seconds"] == seconds
    assert line["recall_now"] == recall_at(memory, at)
    assert line["recall_at_return"] == recall_at(memory, at + timedelta(seconds=seconds))
    assert line["recall_now"] > 0.80


# ---- the expected time until the next block ----------------------------------------------


def test_the_expected_return_is_the_measured_pace_times_the_length_of_the_next_section(blocks):
    for number in range(3):  # three pages of 200 seconds over the section's three eojeol
        read_page(blocks, 0, ["가", "나"], seconds=200.0, first_group=2 * number)
    blocks.start(BOOK, 0)
    start = logged(blocks, "block_start")[0]
    assert start["reading_seconds"] == 600.0
    assert (start["section_eojeol"], start["next_section_eojeol"]) == (3, 6)
    assert start["reading_seconds_per_eojeol"] == pytest.approx(200.0)
    assert start["expected_return_seconds"] == pytest.approx(1200.0)
    assert start["expected_return_from"] == "pace_and_next_section"
    (block,) = blocks.state.blocks.values()
    assert block.expected_return_seconds == start["expected_return_seconds"]
    # rebuilt from the log, the block keeps it
    (replayed,) = LaneState.from_log(blocks.log).blocks.values()
    assert replayed.expected_return_seconds == start["expected_return_seconds"]
    assert logged(blocks, "item_shown")[0]["expected_return_seconds"] == pytest.approx(1200.0)


def test_the_expected_return_is_the_reading_time_when_the_next_section_is_not_written(blocks):
    read_page(blocks, 2, ["가", "나"], seconds=450.0)
    blocks.start(BOOK, 2)  # the last section written
    start = logged(blocks, "block_start")[0]
    assert (start["section_eojeol"], start["next_section_eojeol"]) == (3, None)
    assert start["reading_seconds"] == start["expected_return_seconds"] == 450.0
    assert start["expected_return_from"] == "section_just_read"


def test_the_expected_return_falls_back_on_half_an_hour_when_no_page_time_was_logged(blocks):
    blocks.start(BOOK, 0)
    start = logged(blocks, "block_start")[0]
    assert start["reading_seconds"] == 0.0 and start["expected_return_seconds"] == 1800.0
    assert start["expected_return_from"] == "fallback"
    assert start["settings"]["fallback_expected_return_seconds"] == 1800.0


def test_no_amount_of_time_ends_a_block(blocks):
    for number in range(3):  # ten minutes of reading: a fifth of it was once the block's limit
        read_page(blocks, 0, ["가", "나"], seconds=200.0, first_group=2 * number)
    step = blocks.start(BOOK, 0)
    expected = logged(blocks, "block_start")[0]
    shown = []
    while not step.done:
        shown.append(step.item.word)
        blocks.now.tick(hours=1)  # an hour passes before every answer
        step = give(blocks, step, *GOOD, milliseconds_per_screen=600_000)  # ten minutes a screen
    state = blocks.state
    new_cards = {
        word.word
        for word in state.words.values()
        if word.lane == "A"
        or (word.lane in "BC" and (word.chapter == 0 or word.timing == "pre_teach"))
    }
    assert set(shown) == new_cards and len(shown) == len(new_cards) > 10
    end = logged(blocks, "block_end")[0]
    assert end["reason"] == "nothing_left" and end["showings"] == len(shown)
    assert end["elapsed_seconds"] == 3600.0 * len(shown)
    assert end["seconds_on_screen"] == pytest.approx(1800.0 * len(shown))
    assert end["seconds_on_screen"] > 10 * expected["expected_return_seconds"]
    assert end["left"] == {"probes": 0, "due_cards": 0, "new_cards": 0}


def test_time_away_from_a_block_does_not_end_it(blocks):
    step = give(blocks, blocks.start(BOOK, 0), *GOOD)
    blocks.now.tick(days=2)  # the page stays closed for two days with an item on show
    again = blocks.start(BOOK, 0)
    assert again.item == step.item
    assert not give(blocks, again, *GOOD).done
    assert not logged(blocks, "block_end")


def test_the_reader_can_leave_a_block_and_what_is_left_stays_due(blocks):
    step = blocks.start(BOOK, 0)
    blocks.now.tick(seconds=5)
    step = give(blocks, step, *AGAIN)
    failed = logged(blocks, "card_answer")[0]["word"]
    assert blocks.leave(step.item.showing).done
    end = logged(blocks, "block_end")[0]
    assert end["reason"] == "left_by_reader" and end["left"]["new_cards"] > 10
    # the cards the block had shown: the failed one, and the one left on show
    reasons = {card["word"]: card["reason"] for card in end["cards_left"]}
    assert reasons == {failed: "spacing", step.item.word: "on_show_unanswered"}
    assert blocks.start(BOOK, 0).done
    assert not blocks.start(BOOK, 1).done


# ---- a block started from the menu ---------------------------------------------------------


def due_now(blocks: WordBlocks) -> set[str]:
    """The words with a due card or a due probe now."""
    now = blocks.now()
    return {
        word.word
        for word in blocks.state.words.values()
        if (word.lane in "ABC" and word.memory is not None and word.memory.due <= now)
        or (not word.probe_done and word.probe_due <= now)
    }


def test_a_block_from_the_menu_shows_what_is_due_and_the_section_block_still_comes(blocks):
    run_block(blocks, blocks.start(BOOK, 0), lambda word: GOOD)
    blocks.now.tick(days=40)  # every card and every probe is due
    read_page(blocks, 1, ["가", "나", "다"], seconds=60.0)  # half of the second section
    due = due_now(blocks)
    after_the_section = {
        word.word
        for word in blocks.state.words.values()
        if word.lane in "BC" and word.chapter == 1 and word.timing == "after"
    }
    assert due and after_the_section
    step = blocks.study_now(BOOK, 1, 3)
    menu_start = logged(blocks, "block_start")[1]
    assert (menu_start["trigger"], menu_start["chapter"]) == ("menu", 1)
    assert logged(blocks, "block_start")[0]["trigger"] == "section_end"
    assert (BOOK, 1) not in blocks.state.block_of_section
    # the rest of the section at the pace of its first half: 20 seconds an eojeol
    assert (menu_start["section_eojeol"], menu_start["position_eojeol"]) == (6, 3)
    assert (menu_start["rest_of_section_eojeol"], menu_start["eojeol_read"]) == (3, 3)
    assert menu_start["reading_seconds"] == 60.0
    assert menu_start["reading_seconds_per_eojeol"] == pytest.approx(20.0)
    assert menu_start["expected_return_seconds"] == pytest.approx(60.0)
    assert menu_start["expected_return_from"] == "pace_in_section_so_far"
    assert len(logged(blocks, "assignment")) == 2  # a block from the menu assigns no words
    # what is due, by the same rule; the second section's own cards wait for its end
    shown = run_block(blocks, step, lambda word: GOOD, seconds_per_item=2.0)
    assert set(card_words(blocks, shown)) == due
    end = logged(blocks, "block_end")[1]
    assert end["reason"] == "nothing_left" and end["left"]["probes"] == 0
    # their probes are due (a probe's time does not wait for the section), their cards are not
    menu_items = [e for e in logged(blocks, "item_shown") if e["block"] == menu_start["block"]]
    cards = {e["word"] for e in menu_items if e["item"] == "card"}
    probes = {e["word"] for e in menu_items if e["item"] == "probe"}
    assert not after_the_section & cards and after_the_section <= probes
    # the block at the section's end comes as always, with the section's own new cards
    step = blocks.start(BOOK, 1)
    section_start = logged(blocks, "block_start")[2]
    assert (section_start["trigger"], section_start["chapter"]) == ("section_end", 1)
    assert blocks.state.block_of_section[BOOK, 1] == section_start["block"]
    shown = run_block(blocks, step, lambda word: GOOD)
    assert after_the_section <= set(shown)
    replayed = LaneState.from_log(blocks.log)
    assert comparable(replayed) == comparable(blocks.state)
    assert replayed.blocks[menu_start["block"]].trigger == "menu"


def test_a_block_from_the_menu_shows_the_items_a_block_at_a_section_end_would(blocks):
    """Its first draw and that of a block after the last section read to its end (the first;
    the reader left its block with Later), at the same moment."""
    step = blocks.start(BOOK, 0)
    blocks.leave(step.item.showing)
    blocks.now.tick(days=3)  # some probes are due too
    section_end = Block("trial", BOOK, 0, blocks.now(), 1800.0, 0, "section_end")
    expected = draw_next_item(blocks.state, section_end, blocks.now(), blocks.settings)
    first = blocks.study_now(BOOK, 1, 0)
    shown = logged(blocks, "item_shown")[-1]
    assert shown["showing"] == first.item.showing
    assert shown["candidates"] == expected.candidates
    assert expected.candidates["showable"] > 10 and expected.candidates["probes_due"] > 0


def test_a_block_from_the_menu_is_written_only_when_something_is_due(blocks):
    run_block(blocks, blocks.start(BOOK, 0), lambda word: GOOD)
    lines = len(read_events(blocks.log))
    assert blocks.study_now(BOOK, 1, 0).done  # every card was just answered; no probe is due
    assert len(read_events(blocks.log)) == lines
    assert blocks.study_now("story", 0, 0).done  # a book that is not a retelling
    with pytest.raises(ValueError):
        blocks.study_now(BOOK, 1, 6)  # the section has six eojeol
    assert not blocks.start(BOOK, 1).done


def test_a_block_from_the_menu_expects_the_rest_of_the_section_at_the_last_pace(blocks):
    for number in range(3):  # 200 seconds an eojeol in the first section
        read_page(blocks, 0, ["가"], seconds=200.0, first_group=number)
    run_block(blocks, blocks.start(BOOK, 0), lambda word: GOOD)
    lane_c = words_of(blocks, "C", 0)[0]
    blocks.candidates.first_occurrence_of = {lane_c: 4, words_of(blocks, "C", 0)[1]: 1}
    blocks.now.tick(days=40)
    blocks.study_now(BOOK, 1, 2)  # nothing of the second section read yet
    start = logged(blocks, "block_start")[1]
    assert start["expected_return_from"] == "pace_of_section_before"
    assert start["expected_return_seconds"] == pytest.approx(800.0)  # four eojeol left
    # met two eojeol into the reading; the word read before the position is not met again
    assert start["reading_review_returns"] == [
        {"word": lane_c, "first_occurrence_eojeol": 4, "seconds": pytest.approx(400.0)}
    ]


def test_a_block_from_the_menu_falls_back_on_its_share_of_half_an_hour(blocks):
    blocks.start(BOOK, 0)
    blocks.now.tick(days=40)
    blocks.study_now(BOOK, 1, 4)
    start = logged(blocks, "block_start")[1]
    assert start["expected_return_from"] == "fallback"
    assert start["expected_return_seconds"] == pytest.approx(600.0)  # a third of the section
    assert logged(blocks, "block_end")[0]["reason"] == "another_block_started"


def test_the_menu_route_opens_a_block_of_the_dev_view_and_says_when_nothing_is_due(app, lexicon):
    dev = app.state.dev_word_blocks
    dev.candidates = FakeCandidates(lexicon)
    dev.now = Clock()
    client = TestClient(app)
    page = client.get("/dev/reader").text
    menu = page.split('<dialog id="reader-menu"')[1].split("</dialog>")[0]
    assert '<button type="button" id="study-now" class="choice study-now" hidden>' in menu
    data = json.loads(page.split('id="reader-data">')[1].split("</script>")[0])
    # the menu offers the cards in a retelling only
    assert (data["books"][BOOK]["word_blocks"], data["books"]["story"]["word_blocks"]) == (
        True,
        False,
    )
    url = f"/dev/reader/books/{BOOK}/chapters/1/word-block/study-now"
    assert client.post(url, json={"position": 0}).json()["done"] is True  # no word tracked yet
    assert not dev.log.exists()
    first = client.get(f"/dev/reader/books/{BOOK}/chapters/0/word-block").json()
    client.post("/dev/reader/word-block/later", json={"showing": first["item"]["showing"]})
    # the cards the reader left with Later
    step = client.post(url, json={"position": 3}).json()
    assert step["done"] is False and step["item"]["label"] == NEW_WORD
    assert [start["trigger"] for start in logged(dev, "block_start")] == ["section_end", "menu"]
    assert not app.state.word_blocks.log.exists()
    assert client.post(url, json={"position": 6}).status_code == 422
    # the block at the section's end replaces the one left open
    assert client.get(f"/dev/reader/books/{BOOK}/chapters/1/word-block").json()["done"] is False
    assert logged(dev, "block_end")[-1]["reason"] == "another_block_started"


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
    without_extra_items(blocks)  # tracked words only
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


def test_every_draw_of_a_block_can_be_made_again_from_the_log(blocks):
    policy = {}

    def mixed(word):
        return policy.setdefault(word, (GOOD, AGAIN, ("familiar", "recognized"))[len(policy) % 3])

    run_block(blocks, blocks.start(BOOK, 0), mixed, seconds_per_item=1.0)
    blocks.now.tick(days=7, minutes=1)  # probes, due cards and new cards in one block
    run_block(blocks, blocks.start(BOOK, 1), mixed, seconds_per_item=3.0)
    state, settings = LaneState(), LaneSettings()
    reasons = Counter()
    for event in read_events(blocks.log):
        # the state as the log gives it up to this line draws the item the line names
        if event["kind"] in ("item_shown", "block_end"):
            block = state.blocks[event["block"]]
            draw = draw_next_item(state, block, datetime.fromisoformat(event["time"]), settings)
        if event["kind"] == "item_shown":
            assert (draw.reason, draw.step) == (event["reason"], event["step"])
            assert draw.candidates == event["candidates"]
            if event["item"] == "extra":  # the word: the same generator over the logged pool
                generator = block_generator(block)
                extra = event["extra"]
                assert int(generator.integers(extra["pool_size"])) == extra["pool_index"]
                assert bool(generator.random() < 0.30) == extra["verified"]
            else:
                assert (draw.item.word, draw.item.item) == (event["word"], event["item"])
            reasons[event["reason"]] += 1
        if event["kind"] == "block_end":
            assert draw.item is None
        state.apply(event)
    assert comparable(state) == comparable(blocks.state)
    assert reasons["new"] and reasons["probe"] and reasons["due"]
    assert reasons["spacer"] and reasons["extra"]


def test_a_log_from_the_time_budget_is_read_and_its_block_goes_on_without_a_time_limit(blocks, app):
    """The log as it was written while a block had a time budget: `budget_seconds` and
    `budget_from` in `block_start` and no expected return, the budget's settings, `waiting`
    in `item_shown`, and a block that the budget ended."""
    for number in range(3):
        read_page(blocks, 0, ["가", "나"], seconds=200.0, first_group=2 * number)
    step = blocks.start(BOOK, 0)
    blocks.now.tick(seconds=3)
    pending = give(blocks, step, *AGAIN)  # the server stops with the second item on show

    old_settings = {"block_share_of_reading_time": 0.20, "fallback_block_seconds": 300.0}
    old_lines = [
        {"id": "1", "kind": "block_start", "time": START.isoformat(), "block": "budgeted"}
        | {"book": BOOK, "chapter": 2, "reading_seconds": 0.0, "seed": "7"}
        | {"trigger": "section_end"}
        | {"budget_seconds": 300.0, "budget_from": "fallback", "settings": old_settings},
        {"id": "2", "kind": "block_end", "time": START.isoformat(), "block": "budgeted"}
        | {"reason": "time_budget_spent", "cut_short_by_budget": True, "budget_seconds": 300.0}
        | {"elapsed_seconds": 400.0, "seconds_on_screen": 301.0, "showings": 0}
        | {"left": {"probes": 0, "due_cards": 0, "new_cards": 12}},
    ]
    for event in read_events(blocks.log):
        if "settings" in event:
            del event["settings"]["items_between_showings"]
            del event["settings"]["seconds_worth_waiting"]
            del event["settings"]["leech_failures_per_block"]
            event["settings"] |= {"showings_per_card_per_block": 3, "extra_items_per_block": 20}
            del event["settings"]["fallback_expected_return_seconds"]
            event["settings"] |= old_settings
        if event["kind"] == "block_start":
            assert event["expected_return_seconds"] == pytest.approx(1200.0)  # the new rule's
            for field in ("expected_return_seconds", "expected_return_from", "section_eojeol"):
                del event[field]
            del event["next_section_eojeol"], event["reading_seconds_per_eojeol"]
            del event["reading_review_returns"]
            event |= {"budget_seconds": 120.0, "budget_from": "page_times"}
        if event["kind"] == "item_shown":
            for field in ("reason", "candidates", "expected_return_seconds", "due"):
                del event[field]
            del event["recall_now"], event["recall_at_return"]
            del event["step"], event["return_seconds"], event["extra"], event["format"]
            event["waiting"] = 16
        if event["kind"] == "card_answer":
            del event["format"], event["recalled"], event["failures_in_block"]
        old_lines.append(event)
    blocks.log.write_text(
        "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in old_lines),
        encoding="utf-8",
    )

    restarted = WordBlocks(app.state.reader, blocks.reading_log, lambda: QuizBank([], []), None)
    restarted.candidates, restarted.now = blocks.candidates, blocks.now
    restarted.fuzz_draw = blocks.fuzz_draw
    state = restarted.state
    assert state.blocks["budgeted"].ended  # no page time was logged for it: the fallback
    assert state.blocks["budgeted"].expected_return_seconds == 1800.0
    block = state.blocks[state.block_of_section[BOOK, 0]]
    # the block in progress expects the return after the reading time it logged
    assert not block.ended and block.expected_return_seconds == 600.0
    again = restarted.start(BOOK, 0)
    assert again == pending and again.item.label == NEW_WORD
    shown = run_block(restarted, again, lambda word: GOOD, seconds_per_item=30.0)
    assert step.item.word in shown  # the failed card came back, under the new rule
    # in recall format: its word has a memory state, whatever format its first card had
    formats = {event["showing"]: event.get("format") for event in logged(blocks, "item_shown")}
    assert formats[step.item.showing] is None
    assert restarted.state.showings[step.item.showing].format == "first_meeting"
    back = [e for e in logged(restarted, "card_answer") if e["word"] == step.item.word][-1]
    assert (back["format"], back["recalled"], back["answer"]) == ("recall", "knew", None)
    events = read_events(blocks.log)
    back = next(e for e in events[::-1] if e["kind"] == "item_shown")
    assert back["reason"] in ("new", "due") and back["expected_return_seconds"] == 600.0
    end = events[-1]
    assert (end["kind"], end["reason"]) == ("block_end", "nothing_left")
    assert end["expected_return_seconds"] == 600.0 and "budget_seconds" not in end
    assert {card["reason"] for card in end["cards_left"]} == {"due_after_return"}
    assert restarted.start(BOOK, 2).done  # the section whose block the budget ended has one
    assert comparable(LaneState.from_log(blocks.log)) == comparable(state)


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


# ---- cards in recall format --------------------------------------------------------------


def until_on_show(blocks: WordBlocks, step: Step, word: str, seconds_per_item=20.0) -> Step:
    """Answer the items on show (Good) until `word` is the one on show."""
    while step.item.word != word:
        blocks.now.tick(seconds=seconds_per_item)
        step = give(blocks, step, *GOOD)
    return step


def recall_times(recalled: str | None) -> ScreenTimes:
    return screen_times(RECALL, None, None, recalled=recalled)


@pytest.mark.parametrize(
    ("recalled", "grade", "other", "other_grade"),
    [
        ("knew", Grade.GOOD, "did_not_know", Grade.AGAIN),
        ("did_not_know", Grade.AGAIN, "knew", Grade.GOOD),
    ],
)
def test_a_recall_answer_is_one_decision_graded_good_or_again_and_can_be_corrected(
    blocks, app, recalled, grade, other, other_grade
):
    step, keep = block_with_cards_of(blocks, 3)
    word, first_showing = step.item.word, step.item.showing
    assert (step.item.label, step.item.screens) == (NEW_WORD, WITH_MEANING)
    blocks.now.tick(seconds=5)
    step = until_on_show(blocks, give(blocks, step, *AGAIN), word)
    make_probes_due(blocks, 2, keep)  # so that the block goes on after the card
    # the word's second card: the word and Show answer, then the meaning and two answers
    item = step.item
    assert (item.label, item.screens) == (RECALL_CARD, RECALL)
    assert item.meaning == blocks.state.words[word].gloss
    before = blocks.state.words[word].memory
    evidence_before = read_log(app.state.settings.observations).observations
    cards_before = logged(blocks, "card_answer")
    blocks.now.tick(seconds=30)
    answered_at = blocks.now()

    # what does not fit the format is refused, and nothing is recorded
    refused = [
        ("know", "match", recall_times("knew"), None),  # the other formats' answers
        ("know", None, recall_times("knew"), "knew"),  # a first answer beside the recall answer
        (None, "match", recall_times("knew"), "knew"),  # a self-grade beside it
        (None, None, recall_times(None), None),  # no recall answer
        (None, None, recall_times("maybe"), "maybe"),  # not one of the two
        (None, None, screen_times(WITH_MEANING, "know", "match"), recalled),  # other screens
    ]
    for answer, self_grade, times, given in refused:
        with pytest.raises(ValueError):
            blocks.answer(item.showing, answer, self_grade, times, given)
    assert logged(blocks, "card_answer") == cards_before
    assert blocks.state.words[word].memory == before

    following = blocks.answer(item.showing, None, None, recall_times(recalled), recalled)
    # sent twice, even with the other answer: taken once, the same reply
    assert blocks.answer(item.showing, None, None, recall_times(other), other) == following
    # the memory a first-meeting-format answer of that grade would give at that time
    expected, elapsed_days = review(before, grade, answered_at, 0.80, 0.5)
    assert blocks.state.words[word].memory == expected
    assert len(logged(blocks, "card_answer")) == len(cards_before) + 1
    card = logged(blocks, "card_answer")[-1]
    assert (card["format"], card["recalled"], card["grade"]) == ("recall", recalled, grade.name)
    assert (card["answer"], card["self_grade"], card["observation"]) == (None, None, None)
    assert [screen["screen"] for screen in card["screens"]] == list(RECALL)
    assert [screen["choice"] for screen in card["screens"]] == [None, recalled]
    assert [screen["duration_ms"] for screen in card["screens"]] == [1500, 1500]
    assert card["memory_before"] == before.to_dict() and card["elapsed_days"] == elapsed_days
    assert card["memory_after"] == expected.to_dict() and card["fuzz_draw"] == 0.5
    assert card["showing_in_block"] == 2
    assert card["failures_in_block"] == (1 if grade == Grade.GOOD else 2)
    shown = {event["showing"]: event for event in logged(blocks, "item_shown")}
    assert (shown[first_showing]["format"], shown[item.showing]["format"]) == (
        "first_meeting",
        "recall",
    )
    first_card = next(e for e in cards_before if e["showing"] == first_showing)
    assert {earlier["format"] for earlier in cards_before} == {"first_meeting"}
    assert (first_card["format"], first_card["recalled"]) == ("first_meeting", None)
    assert first_card["observation"] == f"word-block-{first_showing}"
    # the learner's evidence: the first cards wrote an observation each, the recall card none
    evidence = read_log(app.state.settings.observations)
    assert evidence.observations == evidence_before
    assert [o.id for o in evidence_before] == [e["observation"] for e in cards_before]
    assert item.showing not in json.dumps([o.to_dict() for o in evidence.observations])

    # Back: the previous item with its recall answer, which can be changed either way
    previous = following.previous
    assert (previous.item, previous.recalled) == (item, recalled)
    assert previous.to_dict()["responses"] == {
        "answer": None,
        "self_grade": None,
        "recalled": recalled,
    }
    for field, new in (("answer", "know"), ("self_grade", "match"), ("recalled", "maybe")):
        with pytest.raises(ValueError):  # a recall card has one answer, with two values
            blocks.correct(item.showing, field, new, 1, CORRECTED_AT)
    with pytest.raises(ValueError, match="reviewed again"):  # the first card: an older review
        blocks.correct(first_showing, "answer", "know", 1, CORRECTED_AT)
    with pytest.raises(ValueError, match="cannot correct field"):  # and it has no recall answer
        blocks.correct(first_showing, "recalled", "knew", 1, CORRECTED_AT)
    blocks.now.tick(seconds=20)
    for _ in range(2):  # sent twice: taken once
        blocks.correct(item.showing, "recalled", other, 7, CORRECTED_AT)
    corrected, _ = review(before, other_grade, answered_at, 0.80, 0.5)
    assert blocks.state.words[word].memory == corrected != expected
    (line,) = logged(blocks, "answer_correction")
    assert (line["field"], line["old"], line["new"]) == ("recalled", recalled, other)
    assert (line["format"], line["recalled"]) == ("recall", other)
    assert (line["answer"], line["self_grade"]) == (None, None)
    assert (line["grade_before"], line["grade"]) == (grade.name, other_grade.name)
    assert line["review_time"] == card["time"] == answered_at.isoformat()
    assert line["memory_before"] == before.to_dict() and line["elapsed_days"] == elapsed_days
    assert line["memory_replaced"] == expected.to_dict()
    assert line["memory_after"] == corrected.to_dict()
    assert line["observation_correction"] is None  # no observation to correct
    showing = blocks.state.showings[item.showing]
    assert (showing.recalled, showing.grade, showing.format) == (other, other_grade, "recall")
    # the state rebuilt from the log is the same
    replayed = LaneState.from_log(blocks.log)
    assert replayed.words[word].memory == corrected
    assert replayed.showings == blocks.state.showings
    # and back again
    blocks.correct(item.showing, "recalled", recalled, 8, CORRECTED_AT)
    assert blocks.state.words[word].memory == expected
    assert LaneState.from_log(blocks.log).words[word].memory == expected
    assert LaneState.from_log(blocks.log).showings == blocks.state.showings
    assert read_log(app.state.settings.observations).corrections == []
    assert read_log(app.state.settings.observations).observations == evidence_before


def test_a_recall_answer_cannot_be_given_to_an_item_of_another_format(blocks):
    step, (keep,) = block_with_cards_of(blocks, 1)
    make_probes_due(blocks, 1, [keep])
    cards_before = len(logged(blocks, "card_answer"))
    with pytest.raises(ValueError, match="no recall answer"):  # a first card
        times = screen_times(WITH_MEANING, "know", "match")
        blocks.answer(step.item.showing, "know", "match", times, "knew")
    with pytest.raises(ValueError):
        blocks.answer(step.item.showing, None, None, recall_times("knew"), "knew")
    probe = give(blocks, step, *AGAIN)
    assert probe.item.label == QUICK_CHECK
    with pytest.raises(ValueError):  # a probe
        blocks.answer(probe.item.showing, None, None, recall_times("knew"), "knew")
    extra = give(blocks, probe, *GOOD)
    assert blocks.state.showings[extra.item.showing].item == "extra"
    with pytest.raises(ValueError):  # an extra item
        blocks.answer(extra.item.showing, None, None, recall_times("knew"), "knew")
    assert len(logged(blocks, "card_answer")) == cards_before + 1
    assert not logged(blocks, "extra_answer")


def test_a_correction_can_make_a_card_a_leech_and_can_take_the_eighth_failure_back(blocks):
    step, (keep,) = block_with_cards_of(blocks, 1)
    block = blocks.state.blocks[blocks.state.block_of_section[BOOK, 0]]
    for _ in range(7):
        blocks.now.tick(seconds=20)
        step = until_on_show(blocks, give(blocks, step, *AGAIN), keep)
    assert block.card_failures(keep) == 7 and step.item.screens == RECALL
    blocks.now.tick(seconds=20)
    following = give(blocks, step, *GOOD)  # the eighth showing: knew it
    passed = blocks.state.words[keep].memory
    assert not logged(blocks, "card_set_aside") and block.card_failures(keep) == 7
    # Back: it was a misclick. The eighth failure sets the card aside, when it is corrected
    blocks.now.tick(seconds=5)
    blocks.correct(step.item.showing, "recalled", "did_not_know", 1, CORRECTED_AT)
    (set_aside,) = logged(blocks, "card_set_aside")
    correction = logged(blocks, "answer_correction")[0]
    assert (set_aside["word"], set_aside["failures"]) == (keep, 8)
    assert set_aside["showing"] == step.item.showing and set_aside["time"] == correction["time"]
    failed = blocks.state.words[keep].memory
    assert set_aside["memory"] == failed.to_dict() == correction["memory_after"]
    assert failed.due < passed.due and block.set_aside == {keep}
    if not following.done:  # whatever was on show goes on; the card does not come back
        rest = run_block(blocks, following, lambda word: GOOD, seconds_per_item=20.0)
        assert keep not in rest
        (left,) = logged(blocks, "block_end")[0]["cards_left"]
        assert (left["word"], left["reason"], left["failures_in_block"]) == (keep, "leech", 8)
    # corrected back: seven failures stand, the card is no leech, and the line is not repeated
    blocks.correct(step.item.showing, "recalled", "knew", 2, CORRECTED_AT)
    assert block.card_failures(keep) == 7 and blocks.state.words[keep].memory == passed
    blocks.correct(step.item.showing, "recalled", "did_not_know", 3, CORRECTED_AT)
    assert block.card_failures(keep) == 8 and len(logged(blocks, "card_set_aside")) == 1
    replayed = LaneState.from_log(blocks.log)
    assert replayed.showings == blocks.state.showings
    assert replayed.blocks[block.id].set_aside == {keep}
    assert replayed.blocks[block.id].card_failures(keep) == 8
    assert replayed.words[keep].memory == failed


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
    step, keep = block_with_cards_of(blocks, 4)
    word = step.item.word
    others = set(keep) - {word}
    blocks.now.tick(seconds=5)
    answered_at = blocks.now()
    following = give(blocks, step, *first)
    assert following.item.word in others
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
    rest = run_block(blocks, current, lambda word: GOOD, seconds_per_item=10.0)
    assert set(rest[:3]) == others
    assert rest[3:] == ([word] if grade == Grade.AGAIN else [])


def test_a_correction_of_a_later_review_starts_from_the_memory_before_it(blocks):
    step, _ = block_with_cards_of(blocks, 3)
    keep = step.item.word
    blocks.now.tick(seconds=5)
    second = give(blocks, step, *AGAIN)
    while second.item.word != keep:  # the two other cards, then the failed one comes back
        blocks.now.tick(seconds=5)
        second = give(blocks, second, *GOOD)
    before = blocks.state.words[keep].memory
    blocks.now.tick(seconds=30)
    answered_at = blocks.now()
    assert second.item.screens == RECALL  # the word's second card
    third = give(blocks, second, *AGAIN)
    blocks.correct(second.item.showing, "recalled", "knew", 1, CORRECTED_AT)
    expected, elapsed_days = review(before, Grade.GOOD, answered_at, 0.80, 0.5)
    assert blocks.state.words[keep].memory == expected
    (line,) = logged(blocks, "answer_correction")
    assert line["memory_before"] == before.to_dict() and line["elapsed_days"] == elapsed_days
    assert elapsed_days == pytest.approx((answered_at - before.last_review).total_seconds() / 86400)
    assert elapsed_days > 36 / 86400  # it came back when it was due
    # the first showing can no longer be changed: the word was reviewed again since
    assert third.item.word != keep
    with pytest.raises(ValueError, match="reviewed again"):
        blocks.correct(step.item.showing, "answer", "know", 2, CORRECTED_AT)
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
    shown = run_block(restarted, again, lambda word: GOOD, seconds_per_item=2.0)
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
    """The body the page posts for an item it was sent; for a card in recall format the
    recall answer of the same grade, as `give` chooses it."""
    screens = item["follow_up"]["screens"]
    if screens == list(RECALL):
        recalled = "knew" if (answer, self_grade) == GOOD else "did_not_know"
        times = asdict(screen_times(screens, None, None, recalled=recalled))
        body = {"showing": item["showing"], "answer": None, "self_grade": None}
        return body | {"recalled": recalled, "screen_times": times}
    graded = self_grade if "self_grade" in screens else None
    times = asdict(screen_times(screens, answer, graded))
    body = {"showing": item["showing"], "answer": answer, "self_grade": graded}
    return body | {"recalled": None, "screen_times": times}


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
        # a quiz plan item's shape, the opaque id of the showing and the label of its format
        assert set(item) == {"showing", "word", "label", "follow_up"}
        assert set(item["follow_up"]) == {"screens", "meaning"}
        if items:  # the item before it, with its answers, for Back
            before = step["previous"]
            assert before["item"] == list(items.values())[-1]
            graded = "self_grade" in before["item"]["follow_up"]["screens"]
            expected = {"answer": "know", "self_grade": "match" if graded else None}
            assert before["responses"] == expected | {"recalled": None}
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
    # but for the word, its meaning and the opaque id, there are three JSONs: a first card,
    # and a probe with and without its meaning
    bare = Counter()
    for showing, item in items.items():
        word = blocks.state.words[item["word"]]
        text = json.dumps(item, ensure_ascii=False).replace(showing, "ID")
        text = text.replace(json.dumps(word.gloss, ensure_ascii=False), '"MEANING"')
        bare[text.replace(word.word, "WORD")] += 1
        reveals = shown[showing]["item"] == "card" or word.probe_verified
        assert item["follow_up"]["screens"] == (list(WITH_MEANING) if reveals else ["answer"])
        assert item["follow_up"]["meaning"] == (word.gloss if reveals else None)
        is_card = shown[showing]["item"] == "card"
        assert item["label"] == (NEW_WORD if is_card else QUICK_CHECK)
        assert shown[showing]["format"] == ("first_meeting" if is_card else "quick_check")
    assert len(bare) == 3
    # the order mixes the two kinds: neither comes as one run
    order = [shown[showing]["item"] for showing in items]
    assert 2 < sum(first != second for first, second in zip(order, order[1:], strict=False))
    unknown = posted_answer({**item, "showing": "0" * 32}, "know", "match")
    assert client.post("/reader/word-block/answer", json=unknown).status_code == 404
    assert client.post("/reader/word-block/answer", json={"showing": "x"}).status_code == 422
    assert client.post("/reader/word-block/later", json={"showing": "x"}).status_code == 404


def bare_item(item: dict, gloss: str) -> str:
    """An item's JSON without what any item has of its own: the id, the word, the meaning."""
    text = json.dumps(item, ensure_ascii=False).replace(item["showing"], "ID")
    text = text.replace(json.dumps(gloss, ensure_ascii=False), '"MEANING"')
    return text.replace(json.dumps(item["word"], ensure_ascii=False), '"WORD"')


# What must never reach the page: the lane, the timing arm, the bucket or the pool of a word,
# and which kind of quick check an item is.
HIDDEN = re.compile(
    r"lane|bucket|probe|extra|timing|pre.?teach|after|verif|pool|in.text|out.of.text|"
    r"yardstick|spacer|\"[A-E]\"",
    re.IGNORECASE,
)


def test_the_three_formats_look_different_and_a_quick_check_never_says_which_kind_it_is(
    blocks, app
):
    client = TestClient(app)
    step, (keep,) = block_with_cards_of(blocks, 1)
    others = [word for word in blocks.state.words.values() if word.word != keep]
    for number, word in enumerate(others[:8]):  # eight due probes, half of them verified
        word.probe_due, word.probe_verified = blocks.now(), number % 2 == 0
    url = f"/reader/books/{BOOK}/chapters/0/word-block"
    sent = {}  # showing -> the item as the page got it

    def answer(item: dict, answer: str, self_grade: str) -> dict:
        sent[item["showing"]] = item
        body = posted_answer(item, answer, self_grade)
        reply = client.post("/reader/word-block/answer", json=body)
        assert reply.status_code == 200
        return reply.json()["item"]

    first = client.get(url).json()["item"]
    assert first == step.to_dict()["item"] and first["word"] == keep
    # the first showing of a card: the format of today, and a label that says what it is
    assert first["label"] == "New word"
    assert first["follow_up"]["screens"] == ["answer", "reveal", "self_grade"]
    item = answer(first, *AGAIN)
    # the clock stands still, so the failed card is not due: probes fill the wait, then
    # extra items, until both kinds were seen with and without their meaning
    kinds = Counter()
    while len(kinds) < 4 or min(kinds.values()) < 4:
        assert item["word"] != keep
        showing = blocks.state.showings[item["showing"]]
        kinds[showing.item, item["follow_up"]["meaning"] is not None] += 1
        item = answer(item, "familiar", "recognized")
    assert set(kinds) == {("probe", True), ("probe", False), ("extra", True), ("extra", False)}
    blocks.now.tick(seconds=40)
    item = answer(item, "familiar", "recognized")
    # the same card again: recall format
    assert item["word"] == keep and item["label"] == "Card: try to recall it"
    assert item["follow_up"] == {
        "screens": ["show_answer", "recall_grade"],
        "meaning": blocks.state.words[keep].gloss,
    }
    assert answer(item, *GOOD) is None  # knew it: due after the reading, the block is over

    # (item kind, or the format of a card; shows its meaning) -> the bare JSONs sent for it
    shapes = {}
    for showing, item in sent.items():
        assert set(item) == {"showing", "word", "label", "follow_up"}
        assert set(item["follow_up"]) == {"screens", "meaning"}
        kind = blocks.state.showings[showing].item
        gloss = item["follow_up"]["meaning"]
        key = blocks.state.showings[showing].format if kind == "card" else kind
        shapes.setdefault((key, gloss is not None), set()).add(bare_item(item, gloss))
        if kind != "card":
            assert item["label"] == "Quick check: your first guess"
            assert not HIDDEN.search(json.dumps(item, ensure_ascii=False))
    assert all(len(bare) == 1 for bare in shapes.values())
    # a probe of a tracked word and an extra item are the same JSON
    assert shapes["probe", True] == shapes["extra", True]
    assert shapes["probe", False] == shapes["extra", False]
    # and the three formats are three different ones
    different = [("first_meeting", True), ("recall", True), ("probe", True), ("probe", False)]
    assert len(set().union(*(shapes[key] for key in different))) == 4
    formats = Counter(event["format"] for event in logged(blocks, "item_shown"))
    assert formats["first_meeting"] >= 1 and formats["recall"] == 1
    assert formats["quick_check"] == sum(kinds.values()) + 1


def test_a_card_looks_the_same_whatever_its_lane_and_its_timing_arm(blocks):
    step = blocks.start(BOOK, 0)
    failed_once = set()

    def fail_once(word):
        if word in failed_once:
            return GOOD
        failed_once.add(word)
        return AGAIN

    shapes = {}  # format -> the bare JSONs sent in it
    arms = {}  # format -> the (lane, timing arm) of the words shown in it
    while not step.done:
        item = step.to_dict()["item"]
        showing = blocks.state.showings[item["showing"]]
        if showing.item == "card":
            word = blocks.state.words[showing.word]
            shapes.setdefault(showing.format, set()).add(bare_item(item, word.gloss))
            arms.setdefault(showing.format, set()).add((word.lane, word.timing))
            assert (
                item["label"] == {"first_meeting": NEW_WORD, "recall": RECALL_CARD}[showing.format]
            )
            without_label = json.dumps({**item, "label": ""}, ensure_ascii=False)
            assert not HIDDEN.search(without_label) and "card" not in without_label.lower()
        blocks.now.tick(seconds=5)
        step = give(blocks, step, *fail_once(step.item.word))
    # every lane with cards, pre-taught and not: one JSON per format
    expected = {("A", None), ("B", "after"), ("C", "after"), ("B", "pre_teach")}
    assert expected <= arms["first_meeting"] == arms["recall"]
    assert len(shapes["first_meeting"]) == len(shapes["recall"]) == 1
    assert shapes["first_meeting"] != shapes["recall"]
    for label in (NEW_WORD, RECALL_CARD, QUICK_CHECK):
        assert not HIDDEN.search(label)


def test_the_page_posts_a_recall_answer_and_a_correction_of_it(blocks, app):
    client = TestClient(app)
    step, (keep,) = block_with_cards_of(blocks, 1)
    url = f"/reader/books/{BOOK}/chapters/0/word-block"
    item = client.get(url).json()["item"]
    cards_before = len(logged(blocks, "card_answer"))
    reply = client.post("/reader/word-block/answer", json=posted_answer(item, *AGAIN))
    while reply.json()["item"]["word"] != keep:
        blocks.now.tick(seconds=20)
        body = posted_answer(reply.json()["item"], "familiar", "recognized")
        reply = client.post("/reader/word-block/answer", json=body)
    recall = reply.json()["item"]
    assert recall["follow_up"]["screens"] == list(RECALL)
    body = posted_answer(recall, *GOOD)
    assert (body["answer"], body["self_grade"], body["recalled"]) == (None, None, "knew")
    for wrong in ({"answer": "know"}, {"self_grade": "match"}, {"recalled": "maybe"}):
        refused = client.post("/reader/word-block/answer", json=body | wrong)
        assert refused.status_code == 422
    as_first_meeting = posted_answer({**recall, "follow_up": item["follow_up"]}, *GOOD)
    assert client.post("/reader/word-block/answer", json=as_first_meeting).status_code == 422
    assert len(logged(blocks, "card_answer")) == cards_before + 1
    blocks.now.tick(seconds=20)
    done = client.post("/reader/word-block/answer", json=body)
    assert done.status_code == 200 and done.json() == client.post(
        "/reader/word-block/answer", json=body
    ).json() == {"done": True, "item": None, "previous": None}
    card = logged(blocks, "card_answer")[-1]
    assert (card["format"], card["recalled"], card["grade"]) == ("recall", "knew", "GOOD")
    correction = {"showing": recall["showing"], "field": "recalled", "new": "did_not_know"}
    correction |= {"number": 1765962009000, "time": CORRECTED_AT}
    for _ in range(2):
        response = client.post("/reader/word-block/correction", json=correction)
        assert response.status_code == 200 and response.json() == {"recorded": True}
    (line,) = logged(blocks, "answer_correction")
    assert (line["old"], line["new"], line["grade"]) == ("knew", "did_not_know", "AGAIN")
    for wrong in ({"field": "answer", "new": "know"}, {"new": "miss"}):
        refused = client.post(
            "/reader/word-block/correction", json=correction | wrong | {"number": 2}
        )
        assert refused.status_code == 422
    assert len(logged(blocks, "answer_correction")) == 1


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
    assert reloaded["previous"]["responses"] == {
        "answer": "know",
        "self_grade": "miss",
        "recalled": None,
    }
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
    # the word block's own elements are in the shared markup, hidden until a screen of a
    # word-block item shows them: no quiz item has a label or lists those screens
    for element_id in ("item-label", "show-answer", "recall-row"):
        (tag,) = re.findall(rf'<[^>]*id="{element_id}"[^>]*>', quiz)
        assert " hidden" in tag
    assert re.findall(r'data-recalled="(\w+)">([^<]+)<', quiz) == [
        ("did_not_know", "Didn&#39;t know"),
        ("knew", "Knew it"),
    ]
    assert ">Show answer<" in quiz
    screens = client.get("/static/quiz_screens.js").text
    for name in ("show_answer: showAnswer", "recall_grade: recallGrade", '"show-answer"'):
        assert name in screens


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

    without_extra_items(blocks)  # cards and probes only
    run_block(blocks, blocks.start(BOOK, 0), mixed)
    blocks.now.tick(days=7, minutes=1)
    read_page(blocks, 1, [words_of(blocks, "C", chapter=0)[0], "끝"])
    run_block(blocks, blocks.start(BOOK, 1), mixed)
    kinds = Counter(event["kind"] for event in read_events(blocks.log))
    assert kinds["probe_answer"] and kinds["reading_review"] and kinds["assignment"] == 3

    settings = app.state.settings
    log = read_log(settings.observations)  # the observation log still parses, line by line
    every_card = logged(blocks, "card_answer")
    # a word's first card is evidence; its later cards, in recall format, are not (yet)
    cards = [card for card in every_card if card["format"] == "first_meeting"]
    recalls = [card for card in every_card if card["format"] == "recall"]
    assert recalls and len(cards) + len(recalls) == len(every_card)
    assert {card["observation"] for card in recalls} == {None}
    assert {card["memory_before"] is None for card in cards} == {True}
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
    carded = {card["word"] for card in every_card}
    probed_only = {e["word"] for e in logged(blocks, "probe_answer")} - carded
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
        {**record, "id": "ch00-s00-x", "title": "장 (1/2)", "paragraphs": [text], "plan": plan},
        {**record, "id": "ch00-s01-x", "title": "장 (2/2)", "paragraphs": ["나무가 있다."]},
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

    # where a word is first read in a section, in eojeol as the reader pages the section
    wanted = {"학교", "친구", "읽다", "가운", "하늘"}
    positions = candidates.first_occurrences(path, 0, wanted)
    assert set(positions) == {"학교", "친구", "읽다"}  # not the glossed word, not an absent one
    assert positions["친구"] == positions["학교"] + 1  # its first use, not the second
    title, body = app.state.reader.chapters(path)[0]
    assert positions["읽다"] == page_group_count(body, title) - 1  # the section's last eojeol
    assert candidates.first_occurrences(path, 5, wanted) == {}  # no such section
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
