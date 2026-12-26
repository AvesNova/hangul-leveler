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
from html import unescape
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from dictionary_tables import write_headwords
from glossary_runs import write_active_run
from leveler.app.main import create_app
from leveler.app.reader import revision
from leveler.app.settings import AppSettings
from leveler.app.word_block import REFUSED_FILE, Step, WordBlocks
from leveler.app.word_candidates import WordCandidates
from leveler.books.blocks import page_group_count
from leveler.books.word_record import SectionRecord, save_record
from leveler.lanes.assignment import Candidate
from leveler.lanes.block import block_generator, draw_item_after, draw_next_item, recall_at
from leveler.lanes.lead_time_analysis import check_log
from leveler.lanes.memory import fuzz_delta, review
from leveler.lanes.settings import LaneSettings
from leveler.lanes.state import Block, LaneState, read_events
from leveler.learner.item_bank import Item
from leveler.learner.observations import read_log
from leveler.learner.quiz_session import QuizBank
from leveler.learner.reading_events import ReadingEvent, read_reading_events
from leveler.learner.screen_times import ScreenAction, ScreenTime, ScreenTimes
from leveler.rewrite.meanings import DEFAULT_LANGUAGES, recorded_units
from leveler.rewrite.run import write_book
from leveler.scheduling.fsrs7 import STABILITY_MAX, Grade
from leveler.text.lexicon.words import spelled
from private_repo import current_format_repo
from reading_snapshots import page_snapshot_fields, word_per_token_resolver
from records import write_code_records

START = datetime(2026, 12, 17, 9, 0, tzinfo=UTC)
BOOK = "story-rewrite"
SHOWN_AT = "2026-12-17T18:00:00.000+09:00"
ANSWERED_AT = "2026-12-17T18:00:01.500+09:00"
CORRECTED_AT = "2026-12-17T18:00:09.000+09:00"
FOUR_BUTTONS = "unknown_familiar_guess_known"
WITH_REVEAL = ("answer", "reveal")
# The two taps of an item (the second is given only when the item has a reveal), named by the
# grade they give a card.
GOOD = ("known", "known")
HARD = ("guess", "known")
AGAIN = ("unknown", "unknown")
FAMILIAR = ("familiar", "unknown")  # Again too: familiar is no claim to know the meaning
ANSWER_KINDS = ("card_answer", "probe_answer", "extra_answer")


class Clock:
    def __init__(self) -> None:
        self.time = START

    def __call__(self) -> datetime:
        return self.time

    def tick(self, **delta) -> None:
        self.time += timedelta(**delta)


class FakeCandidates:
    """Candidates from the test lexicon's ranked lemmas, each the word spelled so (the app of
    these tests has no dictionary): forty a section, and four hundred that are in no section."""

    def __init__(self, lexicon) -> None:
        ranked = sorted(
            (min(entry.rank for entry in entries if entry.rank), lemma)
            for lemma, entries in lexicon.by_lemma.items()
            if any(entry.rank for entry in entries)
        )
        self.ranked = ranked[:2000]
        # distinct word -> eojeol position of its first occurrence in the next section, set by
        # tests
        self.first_occurrence_of: dict[str, int] = {}
        self.sections_before_of: dict[int, int] = {}  # chapter -> what in_text was asked with
        # the sections whose text has no per-word record yet, set by tests
        self.sections_without_record: set[int] = set()

    def candidate(self, number: int) -> Candidate:
        rank, lemma = self.ranked[number]
        tap_chance = 0.10 + 0.6 * ((number * 7) % 40) / 39
        return Candidate(spelled(lemma), "NOUN", rank, tap_chance, f"({lemma})")

    def has_record(self, book_path, chapter):
        return chapter not in self.sections_without_record

    def in_text(self, book_path, chapter, tracked, sections_before=0):
        assert self.has_record(book_path, chapter)
        self.sections_before_of[chapter] = sections_before
        numbers = range(40 * chapter, 40 * chapter + 40)
        found = [self.candidate(number) for number in numbers]
        return [c for c in found if c.word not in tracked], {"already_tracked": 0}

    def out_of_text(self, book_path, tracked):
        found = [self.candidate(number) for number in range(1000, 1400)]
        return [c for c in found if c.word not in tracked]

    def out_of_text_at_hand(self, book_path, tracked):
        return self.out_of_text(book_path, tracked)

    def first_occurrences(self, book_path, chapter, words, start=0):
        return {w: at for w, at in self.first_occurrence_of.items() if w in words and at >= start}

    def book_lemmas(self, book_path):
        return set()


def rewritten_book(private: Path, sections: int = 3) -> None:
    """A rewritten book of `sections` sections of one three-eojeol paragraph; the second
    section has two (six eojeol)."""
    source = private / "books" / "story" / "book.md"
    source.parent.mkdir(parents=True)
    source.write_text("# 장\n\n민지가 학교에 갔다.", encoding="utf-8")
    write_active_run(source, ["민지"])
    write_sections(private, sections)


def write_sections(private: Path, sections: int) -> None:
    """The rewritten book as it is once `sections` sections are written."""
    question = {"question": "Where?", "options": list("vwxyz"), "answer": "C", "paragraphs": [1]}
    records = [
        {
            "id": f"ch00-s{number:02d}-x",
            "title": f"장 ({number + 1}/{sections})",
            "level": "at level",
            "lost_facts": 0,
            "quiz": [question],
            "paragraphs": ["민지가 학교에 갔다."] * (2 if number == 1 else 1),
        }
        for number in range(sections)
    ]
    write_book(private / "books", "story", private / "run", records)


def record_as_code_reads_it(reader, book: str) -> None:
    """Write the per-word record of every section of `book` from the code's analysis alone,
    with no model's answers: every position is what code reads it as."""
    path = reader.books()[book]
    lexicon = reader.lexicon(revision(reader.settings.lexicon))
    for chapter in range(len(reader.chapters(path))):
        analysed = reader.rendered_chapter(book, chapter, from_record=False)
        entries = recorded_units(
            analysed["layout"].paragraph_texts, analysed["units"], lexicon, {}, {}, Counter()
        )
        record = SectionRecord(analysed["version"], DEFAULT_LANGUAGES, None, None, entries)
        save_record(path, chapter, record)


def build_app(tmp_path, lexicon_path):
    private = current_format_repo(tmp_path / "external")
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
def app(tmp_path, lexicon_path):
    return build_app(tmp_path, lexicon_path)


def fake_blocks(app, lexicon, made_up_pages: bool = True) -> WordBlocks:
    """The real reading's word blocks with fake candidates, a clock the test moves, and no
    fuzz (the draw that leaves an interval as it is). `made_up_pages`: the pages the tests log
    (`read_page`) are no text of the book, and each word of one is read as the word spelled
    so; without it a logged page is read as the reader reads it (from its text's record)."""
    blocks = app.state.word_blocks
    if made_up_pages:
        blocks.reader.units_of_shown_page = word_per_token_resolver
    blocks.candidates = FakeCandidates(lexicon)
    blocks.now = Clock()
    blocks.fuzz_draw = lambda: 0.5
    seeds = itertools.count(2026)  # the same draws in every run of a test
    blocks.new_seed = lambda: next(seeds)
    return blocks


@pytest.fixture
def blocks(app, lexicon) -> WordBlocks:
    return fake_blocks(app, lexicon)


def logged(blocks: WordBlocks, kind: str) -> list[dict]:
    return [event for event in read_events(blocks.log) if event["kind"] == kind]


def screen_times(
    screens, answer: str | None, self_grade: str | None, milliseconds: int = 1500
) -> ScreenTimes:
    """What the page's timeline sends for an item with these screens: `milliseconds` (1.5
    seconds unless given) on each."""
    choices = {"answer": answer, "reveal": self_grade}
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
    """Answer the item on show as the page does: all its screens in one call, the second tap
    (`self_grade`) only when the item has a reveal."""
    item = step.item
    second = self_grade if "reveal" in item.screens else None
    times = screen_times(item.screens, answer, second, milliseconds_per_screen)
    return blocks.answer(item.showing, answer, second, times)


def word_on_show(blocks: WordBlocks, step: Step) -> str:
    """The distinct word of the item a step shows, as the log names it (the page gets its
    spelling alone)."""
    return blocks.state.showings[step.item.showing].word


def run_block(blocks: WordBlocks, step: Step, policy, seconds_per_item: float = 0.0) -> list[str]:
    """Answer every item until the block is done; `policy(word)` gives (answer, self-grade)
    for the distinct word on show. Returns the distinct words in the order shown."""
    shown = []
    while not step.done:
        word = word_on_show(blocks, step)
        shown.append(word)
        blocks.now.tick(seconds=seconds_per_item)
        step = give(blocks, step, *policy(word))
    return shown


def read_page(
    blocks: WordBlocks,
    chapter: int,
    lemmas: list[str],
    marks=(),
    seconds=60.0,
    first_group=0,
    turned=True,
):
    """Log a view of a page of `lemmas` (the spellings of its words, space-separated) shown now
    and turned `seconds` later (not `turned`: left then, the app going to the background),
    with (seconds, kind, index of the word) marks; the clock ends when the view does. Pages of
    one section must start at different groups to be different text."""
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
    blocks.reading_log.append([shown, *marked, event("advance" if turned else "hidden", seconds)])
    blocks.now.tick(seconds=seconds)
    return shown


def block_with_cards_of(blocks: WordBlocks, count: int, prepare=None) -> tuple[Step, list[str]]:
    """Start the first block with `count` lane A words as the only words with cards: the others
    are taken out once the words are assigned, before the block's first decision, and so is
    whatever `prepare(kept words)` changes. Returns the step that shows one of them (with the
    item decided after it), and the words."""
    assign = blocks.assign_sections
    keep: list[str] = []

    def assign_then_keep(*args):
        assign(*args)
        keep.extend(words_of(blocks, "A")[:count])
        for word in blocks.state.words.values():
            if word.word not in keep:
                word.lane = "E"
        if prepare is not None:
            prepare(keep)

    blocks.assign_sections = assign_then_keep
    try:
        step = blocks.start(BOOK, 0)
    finally:
        del blocks.assign_sections
    assert word_on_show(blocks, step) in keep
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


def card_started(word, last_section_read: int) -> bool:
    """Whether the word's first card may be shown in the block after section `last_section_read`
    (the same rule as `new_card_has_started`, written out from the README)."""
    if word.lane == "A":
        return word.chapter - 1 <= last_section_read
    if word.first_card == "lead":
        return word.chapter - word.lead_sections - 1 <= last_section_read
    return word.chapter <= last_section_read


# ---- assignment and the flow of a block --------------------------------------------------


def read_to_the_end_of_the_written_text(blocks: WordBlocks) -> None:
    for chapter in range(3):
        run_block(blocks, blocks.start(BOOK, chapter), lambda word: GOOD)


def test_a_section_written_after_the_block_before_it_gets_a_block_for_its_words(blocks, app):
    read_to_the_end_of_the_written_text(blocks)
    assert blocks.state.sections_awaited == {(BOOK, 3)}
    assert blocks.start(BOOK, 2).done  # while the next section is not written: nothing more
    write_sections(app.state.reader.settings.private_repo, 4)
    blocks.now.tick(hours=2)
    step = blocks.start(BOOK, 2)  # the reader goes on
    assert not step.done
    assignment = logged(blocks, "assignment")[-1]
    # the new section has not been read: its words can be taught right before it
    assert (assignment["chapter"], assignment["sections_before"]) == (3, 0)
    assert {w["lead_sections"] for w in assignment["words"] if w["first_card"] == "lead"} == {0}
    assert {w["first_card_probability"] for w in assignment["words"] if w["lane"] in "BC"} == {
        0.8,
        0.2,
    }
    assert not blocks.state.sections_awaited
    starts = logged(blocks, "block_start")
    assert [(start["chapter"], start["trigger"]) for start in starts][2:] == [
        (2, "section_end"),
        (2, "section_end"),
    ]
    assert comparable(LaneState.from_log(blocks.log)) == comparable(blocks.state)
    run_block(blocks, step, lambda word: GOOD)
    assert blocks.start(BOOK, 2).done  # once: the section's words are assigned now
    assert len(logged(blocks, "block_start")) == 4


def test_a_section_whose_text_has_no_per_word_record_yet_offers_no_card_words(blocks):
    blocks.candidates.sections_without_record.add(1)
    step = blocks.start(BOOK, 0)
    assert [assignment["chapter"] for assignment in logged(blocks, "assignment")] == [0, 2]
    skipped = logged(blocks, "assignment_skipped")
    assert [(e["chapter"], e["reason"]) for e in skipped] == [(1, "section_has_no_word_record")]
    assert blocks.state.sections_awaited == {(BOOK, 1)}
    run_block(blocks, step, lambda word: GOOD)
    assert blocks.start(BOOK, 0).done  # while it has no record: nothing more
    blocks.candidates.sections_without_record.clear()  # its record is written
    blocks.now.tick(hours=2)
    assert not blocks.start(BOOK, 0).done  # the reader goes on: the section's words are assigned
    assignment = logged(blocks, "assignment")[-1]
    assert (assignment["chapter"], assignment["sections_before"]) == (1, 0)
    assert not blocks.state.sections_awaited
    assert len(logged(blocks, "assignment_skipped")) == 1
    assert comparable(LaneState.from_log(blocks.log)) == comparable(blocks.state)


def test_a_section_the_reader_has_already_opened_has_no_lead(blocks, app):
    read_to_the_end_of_the_written_text(blocks)
    write_sections(app.state.reader.settings.private_repo, 4)
    read_page(blocks, 3, ["가", "나"], turned=False)  # opened from the list of sections
    assert not blocks.start(BOOK, 2).done
    assignment = logged(blocks, "assignment")[-1]
    assert (assignment["chapter"], assignment["sections_before"]) == (3, None)
    timed = [w for w in assignment["words"] if w["lane"] in "BC"]
    assert {(w["first_card"], w["lead_sections"], w["first_card_probability"]) for w in timed} == {
        ("after", None, 1.0)
    }


def test_a_section_whose_words_could_not_be_assigned_is_not_awaited_again(blocks, app):
    read_to_the_end_of_the_written_text(blocks)
    write_sections(app.state.reader.settings.private_repo, 4)
    blocks.candidates.in_text = lambda book_path, chapter, tracked, sections_before=0: ([], {})
    run_block(blocks, blocks.start(BOOK, 2), lambda word: GOOD)
    skipped = logged(blocks, "assignment_skipped")[-1]
    assert (skipped["chapter"], skipped["reason"]) == (3, "no_candidates")
    assert not blocks.state.sections_awaited
    assert blocks.start(BOOK, 2).done


def test_the_first_block_assigns_every_written_section_with_the_sections_before_it(blocks):
    step = blocks.start(BOOK, 0)
    assert not step.done
    first, second, third = logged(blocks, "assignment")
    assert [(a["chapter"], a["sections_before"]) for a in (first, second, third)] == [
        (0, None),
        (1, 0),
        (2, 1),
    ]
    assert blocks.candidates.sections_before_of == {0: 0, 1: 0, 2: 1}
    assert first["section"] == "ch00-s00-x" and first["settings"]["desired_retention"] == 0.80
    assert "late" not in first and "timing" not in first["words"][0]
    for assignment in (first, second, third):
        assert Counter(word["lane"] for word in assignment["words"]) == dict.fromkeys("ABCDE", 6)
        assert assignment["seed"] and assignment["band"] == [0.10, 0.70]
        assert len(assignment["in_text_pool"]) == 40 and assignment["out_of_text_pool_size"] > 0
        for word in assignment["words"]:
            assert word["selection_probability"] == word["bucket_quota"] / word["bucket_size"]
            share = 1 / 3 if word["pool"] == "in_text" else 1 / 2
            assert set(word["lane_probabilities"].values()) == {share}
            delay = timedelta(days=word["probe_delay_days"])
            assert datetime.fromisoformat(word["probe_due"]) == START + delay
            assert "probe_verified" not in word  # the kind of item decides the reveal
    assert {
        (w["first_card"], w["lead_sections"], w["first_card_probability"])
        for w in first["words"]
        if w["lane"] in "BC"
    } == {("after", None, 1.0)}
    for assignment, leads in ((second, {0}), (third, {0})):  # the leads that fit are 0 only
        for word in assignment["words"]:
            if word["lane"] not in "BC":
                assert word["first_card"] is None and word["lead_sections"] is None
            elif word["first_card"] == "after":
                assert (word["lead_sections"], word["first_card_probability"]) == (None, 0.2)
            else:
                assert word["lead_sections"] in leads
                assert word["first_card_probability"] == pytest.approx(0.8 / len(leads))
    assert len(blocks.state.words) == 90  # a word is tracked once
    start = logged(blocks, "block_start")[0]
    assert "budget_seconds" not in start and "budget_from" not in start
    assert "block_share_of_reading_time" not in start["settings"]
    assert "probe_verified_share" not in start["settings"]
    assert start["settings"]["extra_reveal_share"] == 0.30
    assert start["settings"]["items_between_showings"] == 2
    # the block after the last written section says that the next one is not written yet
    run_block(blocks, step, lambda word: GOOD)
    blocks.start(BOOK, 1)
    blocks.start(BOOK, 2)
    skipped = logged(blocks, "assignment_skipped")
    assert [(e["chapter"], e["reason"]) for e in skipped] == [(3, "section_not_written_yet")]
    assert len(blocks.state.words) == 90


def test_sections_far_ahead_that_are_not_written_yet_are_left_for_a_later_block(blocks, app):
    blocks.start(BOOK, 0)  # three sections are written: 0, 1 and 2
    assert not logged(blocks, "assignment_skipped")  # section 3 is not the next one here
    write_sections(app.state.reader.settings.private_repo, 12)
    run_block(blocks, blocks.start(BOOK, 0), lambda word: GOOD)
    blocks.now.tick(hours=1)
    blocks.start(BOOK, 1)
    # the block after section 1 assigns up to 1 + 1 + 6 = 8, with the sections before them
    later = [(a["chapter"], a["sections_before"]) for a in logged(blocks, "assignment")][3:]
    assert later == [(3, 1), (4, 2), (5, 3), (6, 4), (7, 5), (8, 6)]
    assert not logged(blocks, "assignment_skipped")
    for assignment in logged(blocks, "assignment")[3:]:
        for word in assignment["words"]:
            if word["first_card"] == "lead":
                assert word["lead_sections"] <= assignment["sections_before"]


def test_a_block_shows_new_cards_once_when_known_and_lanes_d_and_e_never(blocks):
    shown = run_block(blocks, blocks.start(BOOK, 0), lambda word: GOOD)
    state = blocks.state
    # the cards whose first block this is: lane A of the next section, the read section's B and
    # C, and the words with a lead long enough to reach back to here
    expected = {
        word.word for word in state.words.values() if word.lane in "ABC" and card_started(word, 0)
    }
    cards = [word for word in shown if word in state.words]
    assert set(cards) == expected and len(cards) == len(expected)
    assert not {state.words[word].lane for word in cards} & {"D", "E"}
    # the last card had no other card to come after it: while it was on show an extra item
    # was decided, which the block ends after (no probe is due)
    assert shown[:-1] == cards and shown_lines(blocks)[-1] == ("extra", "extra_ahead")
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
    for shown_event in logged(blocks, "item_shown")[:-1]:
        assert shown_event["reason"] == "new" and shown_event["due"] is None
        assert (shown_event["answer_scale"], shown_event["with_reveal"]) == (FOUR_BUTTONS, True)
        assert shown_event["probe"] is False and "format" not in shown_event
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
    # no cap: every card of the block (lane A and the pre-taught words of lanes B and C) came
    # back until its eighth failure made it a leech
    cards = sum(
        word.lane in "ABC" and card_started(word, 0) for word in blocks.state.words.values()
    )
    assert len(counts) == cards > 12 and set(counts.values()) == {8}
    for index, word in enumerate(shown):  # at least two other items between two showings
        assert word not in shown[index + 1 : index + 3]
    answers = logged(blocks, "card_answer")
    assert {answer["grade"] for answer in answers} == {"AGAIN"}
    repeats = [answer for answer in answers if answer["memory_before"] is not None]
    assert len(repeats) == len(answers) - len(counts) == 7 * cards
    for answer in repeats:
        # the real time since the word's last showing went into the model, however short
        before = datetime.fromisoformat(answer["memory_before"]["last_review"])
        after = datetime.fromisoformat(answer["memory_after"]["last_review"])
        assert answer["elapsed_days"] == pytest.approx((after - before).total_seconds() / 86400)
        assert answer["memory_after"]["interval_days"] * 86400 < 60  # no minimum interval
    again = [event for event in logged(blocks, "item_shown") if event["memory"] is not None]
    assert {event["reason"] for event in again} <= {"due", "better_early"}
    # the last cards had no other card left to space them: extra items did, and one was
    # decided while the last card was on show, which the block ends after
    assert ("extra", "extra") in shown_lines(blocks)
    assert shown_lines(blocks)[-2:] == [("card", "due"), ("extra", "extra_ahead")]
    assert len(logged(blocks, "card_set_aside")) == cards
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
    shown = []
    for failures in range(1, 8):
        while word_on_show(blocks, step) != keep:  # the fillers: nothing else is left
            shown.append(word_on_show(blocks, step))
            blocks.now.tick(seconds=20)
            step = give(blocks, step, *FAMILIAR)
        shown.append(keep)
        blocks.now.tick(seconds=20)
        step = give(blocks, step, *AGAIN)
        assert not step.done and word_on_show(blocks, step) != keep
        assert block.card_failures(keep) == failures
    assert shown.count(keep) == 7 and not logged(blocks, "card_set_aside")
    # extra items between any two showings, each a word of its own: one decided while the
    # card is on show, then as many as spacing and its due time take. The first failure is
    # due 35 seconds later, so it takes three; a repeated failure is due at once, so two.
    assert [index for index, word in enumerate(shown) if word == keep] == [0, *range(4, 20, 3)]
    assert len(set(shown)) == 14
    lines = logged(blocks, "item_shown")
    assert [(line["item"], line["reason"]) for line in lines[:5]] == [
        ("card", "new"),
        ("extra", "extra_ahead"),
        ("extra", "extra"),
        ("extra", "extra"),
        ("card", "due"),
    ]
    # the last decision: after the filler decided while the seventh showing was on show
    assert (lines[-2]["reason"], lines[-1]["reason"]) == ("extra_ahead", "extra")
    assert lines[-1]["candidates"] == {
        "probes_due": 0,
        "cards_with_probe_due": 0,
        "showable": 0,
        "waiting": 1,
        "better_early": 0,
        "extra_items_shown": 14,
        "set_aside": 0,
    }
    for _ in range(2):  # the two fillers before the eighth showing
        blocks.now.tick(seconds=20)
        step = give(blocks, step, *FAMILIAR)
    assert word_on_show(blocks, step) == keep and step.item.word == blocks.spelling(keep)
    memory_before = blocks.state.words[keep].memory
    blocks.now.tick(seconds=20)
    failed_at = blocks.now()
    # the eighth failure: the filler decided while it was on show is the block's last item
    step = give(blocks, step, *AGAIN)
    assert step.last and step.next_item is None and logged(blocks, "card_set_aside")
    assert give(blocks, step, *FAMILIAR).done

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
    assert len(logged(blocks, "item_shown")) == 8 + 16 == end["showings"]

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
    assert (back["word"], back["reason"], back["with_reveal"]) == (keep, "due", True)
    assert len(logged(blocks, "card_set_aside")) == 1


def answers_in_turn(word: str, answers: list) -> callable:
    """A policy for `run_block`: `word` gets `answers` in turn, every other word Good."""
    turn = iter(answers)
    return lambda shown: next(turn) if shown == word else GOOD


def test_a_typical_new_card_fails_comes_back_when_due_and_then_waits_for_hours(blocks):
    step, keep = block_with_cards_of(blocks, 3)
    failed = word_on_show(blocks, step)
    policy = answers_in_turn(failed, [AGAIN, GOOD])
    shown = run_block(blocks, step, policy, seconds_per_item=20.0)
    # the two other cards; while the third is on show the failed card (interval 35 seconds)
    # is not due yet, so an extra item comes next, and after it the failed card is due. The
    # last card on show gets an extra item after it too, and the block ends there.
    assert shown[0] == shown[4] == failed and len(shown) == 6
    assert [shown_lines(blocks)[index] for index in (3, 5)] == [("extra", "extra_ahead")] * 2
    back = logged(blocks, "item_shown")[4]
    assert (back["word"], back["reason"]) == (failed, "due")
    assert datetime.fromisoformat(back["due"]) <= datetime.fromisoformat(back["time"])
    assert back["candidates"] == {
        "probes_due": 0,
        "cards_with_probe_due": 0,
        "showable": 1,
        "waiting": 0,
        "better_early": 0,
        "extra_items_shown": 1,
        "set_aside": 0,
    }
    assert back["step"] == 1 and back["return_seconds"] == 1800.0
    assert back["recall_now"] < 0.80 and back["expected_return_seconds"] == 1800.0
    # answered Good, it is due hours later: after the return, half an hour away
    memory = blocks.state.words[failed].memory
    assert timedelta(hours=5) < memory.due - blocks.now() < timedelta(hours=10)
    end = logged(blocks, "block_end")[0]
    assert end["reason"] == "nothing_left" and end["expected_return_seconds"] == 1800.0
    assert {card["word"] for card in end["cards_left"]} == set(keep)
    assert {card["reason"] for card in end["cards_left"]} == {"due_after_return"}
    left = next(card for card in end["cards_left"] if card["word"] == failed)
    assert left["showings_in_block"] == 2 and left["due"] == memory.due.isoformat()
    assert left["recall_now"] > left["recall_at_return"] > 0.80


def test_a_card_that_falls_due_during_the_reading_is_left_when_the_return_is_closer(blocks):
    step, _ = block_with_cards_of(blocks, 3)
    failed = word_on_show(blocks, step)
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
    pool = blocks.candidates.out_of_text(None, set(blocks.state.words))
    # decided at the block's start, while the card was on show: no other card, no probe due
    assert step.next_item is not None and not step.last
    blocks.now.tick(seconds=20)
    step = give(blocks, step, *AGAIN)  # due 35 seconds later; no probe is due
    shown = [keep]
    while word_on_show(blocks, step) != keep:  # spaced by two items, then until it is due
        shown.append(word_on_show(blocks, step))
        blocks.now.tick(seconds=20)
        step = give(blocks, step, *FAMILIAR)
    shown.append(keep)
    assert len(shown) == 5 and len(set(shown)) == 4  # never the same word twice running
    assert shown_lines(blocks) == [
        ("card", "new"),
        ("extra", "extra_ahead"),
        ("extra", "extra"),
        ("extra", "extra"),
        ("card", "due"),
        ("extra", "extra_ahead"),  # decided as the card came back on show
    ]
    blocks.now.tick(seconds=5)
    step = give(blocks, step, *GOOD)
    assert step.last  # the extra item decided while the card was on show is the last
    blocks.now.tick(seconds=5)
    assert give(blocks, step, *FAMILIAR).done
    lines = [line for line in logged(blocks, "item_shown") if line["item"] == "extra"]
    # an extra item decided while the card is on show saw it neither showable nor waiting;
    # the ordinary rule after it saw it waiting
    nothing = dict.fromkeys(("probes_due", "cards_with_probe_due", "showable", "waiting"), 0)
    nothing |= {"better_early": 0, "extra_items_shown": 0, "set_aside": 0}
    assert lines[0]["candidates"] == nothing
    assert lines[1]["candidates"] == nothing | {"waiting": 1, "extra_items_shown": 1}
    for number, line in enumerate(lines):
        assert (line["step"], line["lane"], line["memory"]) == (2, None, None)
        # the word: not tracked, drawn uniformly from the out-of-text words, never drawn again
        extra = line["extra"]
        assert extra["word"] == line["word"] and line["word"] not in blocks.state.words
        assert extra["pool_size"] == len(pool) - number
        assert extra["selection_probability"] == 1 / extra["pool_size"]
        assert extra["gloss"] == f"({blocks.spelling(line['word'])})"
        assert extra["part_of_speech"] == "NOUN"
        # whether it has a reveal was drawn when it was shown, with the chance logged
        assert extra["with_reveal_probability"] == (0.30 if line["with_reveal"] else 0.70)
        assert "verified" not in extra and "with_reveal" not in extra
        assert (line["answer_scale"], line["probe"]) == (FOUR_BUTTONS, False)
    words = [line["word"] for line in lines]
    assert words[0] in {c.word for c in pool} and blocks.state.extra_words == set(words)
    assert words[:3] == shown[1:4]
    answers = logged(blocks, "extra_answer")
    assert [answer["word"] for answer in answers] == words
    end = logged(blocks, "block_end")[0]
    assert end["reason"] == "nothing_left" and end["showings"] == 6
    assert [card["reason"] for card in end["cards_left"]] == ["due_after_return"]
    # its answers are quiz evidence like any other, and say where they come from
    evidence = read_log(app.state.settings.observations).observations
    extras = [o for o in evidence if o.source.startswith("word-block-extra/")]
    # each names the spelling that was shown and the distinct word it is evidence about
    assert [o.word for o in extras] == [blocks.spelling(word) for word in words]
    assert [o.distinct_word for o in extras] == words
    for observation, answer, line in zip(extras, answers, lines, strict=True):
        assert observation.id == answer["observation"] == f"word-block-extra-{line['showing']}"
        assert observation.kind == "vocabulary_answer" and observation.answer == "familiar"
        assert observation.answer_scale == FOUR_BUTTONS == answer["answer_scale"]
        assert observation.selection.design == "word_block_extra_uniform"
        assert observation.selection.probability == line["extra"]["selection_probability"]
        assert observation.selection.parameters == {"pool_size": line["extra"]["pool_size"]}
        with_reveal = line["with_reveal"]
        assert observation.follow_up.path == ("self_test" if with_reveal else "none")
        assert observation.follow_up.self_grade == ("unknown" if with_reveal else None)
        assert observation.follow_up.self_grade == answer["self_grade"]
        assert observation.follow_up.reveal_protocol is None
        probability = line["extra"]["with_reveal_probability"]
        assert observation.follow_up.path_probability == probability
    # the state rebuilt from the log knows the extra items
    replayed = LaneState.from_log(blocks.log)
    assert replayed.extra_items == blocks.state.extra_items
    assert replayed.showings == blocks.state.showings


def test_a_single_failed_card_is_left_with_reason_spacing_when_no_filler_can_be_had(blocks):
    step, (keep,) = block_with_cards_of(blocks, 1, lambda keep: without_extra_items(blocks))
    # nothing could be decided ahead of the card's answer: no other card, no probe due and
    # no extra item, so the next item is decided at the answer (the page waits for it)
    assert step.next_item is None and not step.last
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


def test_extra_items_have_no_limit_and_about_three_in_ten_have_a_reveal(blocks):
    """With a clock that stands still a failed card never falls due: extra items go on, far
    past the twenty a block once showed at most, until the card is due."""
    step, (keep,) = block_with_cards_of(blocks, 1)
    step = give(blocks, step, *AGAIN)
    sent = []
    for _ in range(45):
        assert not step.done and word_on_show(blocks, step) != keep
        sent.append(step.to_dict()["item"])
        step = give(blocks, step, *GOOD)
    # the extra items on show in turn; the first was decided while the card was on show
    lines = logged(blocks, "item_shown")[1:46]
    assert [line["item"] for line in lines] == ["extra"] * 45
    assert [line["candidates"]["extra_items_shown"] for line in lines] == list(range(45))
    words = [line["word"] for line in lines]
    assert len(set(words)) == 45 and not set(words) & set(blocks.state.words)
    assert "extra_items_per_block" not in logged(blocks, "block_start")[0]["settings"]
    assert "showings_per_card_per_block" not in logged(blocks, "block_start")[0]["settings"]
    assert logged(blocks, "block_start")[0]["settings"]["leech_failures_per_block"] == 8
    # time passes: the card is due, and decided after the filler already on show
    blocks.now.tick(seconds=40)
    step = give(blocks, step, *GOOD)
    assert word_on_show(blocks, step) != keep and step.next_item.word == blocks.spelling(keep)
    step = give(blocks, step, *GOOD)
    assert word_on_show(blocks, step) == keep and step.item.screens == WITH_REVEAL
    step = give(blocks, step, *GOOD)
    assert step.last and give(blocks, step, *GOOD).done
    end = logged(blocks, "block_end")[0]
    assert end["reason"] == "nothing_left" and end["showings"] == 1 + 47 + 1 + 1
    # what the page got: the one item, with a reveal for about three in ten
    shapes = Counter()
    for item, line in zip(sent, lines, strict=True):
        assert set(item) == {"showing", "word", "follow_up"}
        assert line["answer_scale"] == FOUR_BUTTONS and "format" not in line
        with_reveal = line["with_reveal"]
        expected = {"screens": list(WITH_REVEAL if with_reveal else ["answer"])}
        assert item["follow_up"] == expected | {
            "meaning": f"({item['word']})" if with_reveal else None,
            "dictionary_meaning": None,
        }
        shapes[with_reveal] += 1
        assert not MARKERS.search(json.dumps(item, ensure_ascii=False))
    assert shapes[True] and shapes[False]


def test_a_card_due_in_forty_seconds_gets_fillers_until_it_is_due(blocks):
    probed = set()
    step, (keep,) = block_with_cards_of(
        blocks, 1, lambda keep: probed.update(make_probes_due(blocks, 1, keep))
    )
    blocks.now.tick(seconds=10)
    failed_at = blocks.now()
    step = give(blocks, step, *AGAIN)  # due 35 seconds later
    shown = run_block(blocks, step, lambda word: GOOD, seconds_per_item=10.0)
    lines = logged(blocks, "item_shown")[1:]
    # the due probe first (decided while the new card was on show), then extra items until the
    # card is due; each is decided one item before it is shown, so the card is decided at the
    # answer to the last-but-one filler, 40 seconds after the failure
    assert [(line["item"], line["reason"]) for line in lines] == [
        ("probe", "spacer_ahead"),
        ("extra", "extra"),
        ("extra", "extra"),
        ("extra", "extra"),
        ("extra", "extra"),
        ("card", "due"),
        ("extra", "extra_ahead"),
    ]
    assert {shown[0]} == probed and shown[-2] == keep and len(set(shown)) == 7
    assert [line["candidates"]["waiting"] for line in lines[:5]] == [0, 1, 1, 1, 1]
    assert [line["step"] for line in lines] == [2, 2, 2, 2, 2, 1, 2]
    assert datetime.fromisoformat(lines[-2]["time"]) == failed_at + timedelta(seconds=40)
    assert logged(blocks, "block_end")[0]["reason"] == "nothing_left"


def test_probes_fill_the_wait_before_any_extra_item_and_the_rest_come_at_the_end(blocks):
    probed = set()
    step, (keep,) = block_with_cards_of(
        blocks, 1, lambda keep: probed.update(make_probes_due(blocks, 4, keep))
    )
    blocks.now.tick(seconds=20)
    step = give(blocks, step, *AGAIN)
    shown = run_block(blocks, step, lambda word: GOOD, seconds_per_item=20.0)
    assert shown[3] == keep and set(shown) == probed | {keep} and len(shown) == 5
    # a due probe is the filler decided while a card is on show; the last one is shown so
    assert shown_lines(blocks, 1) == [
        ("probe", "spacer_ahead"),
        ("probe", "spacer"),
        ("probe", "spacer"),
        ("card", "due"),
        ("probe", "spacer_ahead"),
    ]
    assert [line["step"] for line in logged(blocks, "item_shown")[1:]] == [2, 2, 2, 1, 2]
    assert not blocks.state.extra_items and not logged(blocks, "extra_answer")
    end = logged(blocks, "block_end")[0]
    assert end["reason"] == "nothing_left" and end["left"]["probes"] == 0


def test_every_due_probe_is_shown_and_no_extra_item_when_no_card_is_waiting(blocks):
    probed = set()
    step, (keep,) = block_with_cards_of(
        blocks, 1, lambda keep: probed.update(make_probes_due(blocks, 3, keep))
    )
    shown = run_block(blocks, step, lambda word: GOOD, seconds_per_item=2.0)
    assert shown == [keep, *shown[1:]] and set(shown[1:]) == probed
    lines = logged(blocks, "item_shown")[1:]
    # the first decided while the card was on show; a probe item on show is not due again
    assert [(line["item"], line["reason"], line["step"]) for line in lines] == [
        ("probe", "spacer_ahead", 2),
        ("probe", "probe", 4),
        ("probe", "probe", 4),
    ]
    assert [line["candidates"]["probes_due"] for line in lines] == [3, 2, 1]
    assert not blocks.state.extra_items
    end = logged(blocks, "block_end")[0]
    assert end["reason"] == "nothing_left" and end["left"]["probes"] == 0


def test_a_word_that_was_an_extra_item_is_never_assigned_to_a_lane(blocks, app):
    step, _ = block_with_cards_of(blocks, 1)
    step = give(blocks, step, *AGAIN)
    run_block(blocks, step, lambda word: GOOD, seconds_per_item=20.0)
    extras = blocks.state.extra_words
    assert len(extras) == 4
    asked_with = []
    out_of_text = blocks.candidates.out_of_text

    def recorded(book_path, tracked):
        asked_with.append(set(tracked))
        return out_of_text(book_path, tracked)

    blocks.candidates.out_of_text = recorded
    blocks.now.tick(minutes=30)
    write_sections(app.state.reader.settings.private_repo, 4)
    blocks.start(BOOK, 1)  # assigns section 3
    assignment = logged(blocks, "assignment")[-1]
    assert assignment["chapter"] == 3 and asked_with and extras <= asked_with[0]
    assert not extras & {word["word"] for word in assignment["words"]}
    assert not extras & set(blocks.state.words)
    assert LaneState.from_log(blocks.log).extra_words == extras  # known after a restart too


def test_an_extra_item_can_be_corrected_and_the_correction_reaches_the_evidence(blocks, app):
    step, _ = block_with_cards_of(blocks, 1)
    blocks.now.tick(seconds=20)
    extra_step = give(blocks, step, *AGAIN)
    blocks.now.tick(seconds=20)
    following = give(blocks, extra_step, *AGAIN)
    showing = extra_step.item.showing
    assert following.previous.item == extra_step.item and following.previous.answer == "unknown"
    memories = {word.word: word.memory for word in blocks.state.words.values()}
    blocks.correct(showing, "answer", "known", 1, CORRECTED_AT)
    (line,) = logged(blocks, "answer_correction")
    extra_word = blocks.state.showings[showing].word
    assert (line["item"], line["lane"], line["word"]) == ("extra", None, extra_word)
    assert extra_step.item.word == blocks.spelling(extra_word)
    assert (line["old"], line["new"], line["answer"]) == ("unknown", "known", "known")
    assert line["answer_scale"] == FOUR_BUTTONS and "format" not in line
    assert blocks.state.showings[showing].answer == "known"
    assert {word.word: word.memory for word in blocks.state.words.values()} == memories
    evidence = read_log(app.state.settings.observations)
    (correction,) = evidence.corrections
    assert correction.id == line["observation_correction"]
    assert correction.target == f"word-block-extra-{showing}"
    assert (correction.field, correction.old, correction.new) == ("answer", "unknown", "known")
    assert LaneState.from_log(blocks.log).showings[showing] == blocks.state.showings[showing]


def test_extra_items_of_the_dev_view_are_no_evidence(app, lexicon):
    dev = app.state.dev_word_blocks
    dev.candidates = FakeCandidates(lexicon)
    dev.now = Clock()
    step, _ = block_with_cards_of(dev, 1)
    step = give(dev, step, *AGAIN)
    run_block(dev, step, lambda word: GOOD, seconds_per_item=20.0)
    answers = logged(dev, "extra_answer")
    assert len(answers) == 4 and {answer["observation"] for answer in answers} == {None}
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
    failed = word_on_show(blocks, step)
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
        shown.append(word_on_show(blocks, step))
        blocks.now.tick(minutes=20)  # twenty minutes pass before every answer
        step = give(blocks, step, *GOOD, milliseconds_per_screen=300_000)  # five minutes a screen
    state = blocks.state
    new_cards = {
        word.word for word in state.words.values() if word.lane in "ABC" and card_started(word, 0)
    }
    # every new card, then the extra item decided while the last was on show
    assert set(shown[:-1]) == new_cards and len(shown) - 1 == len(new_cards) > 10
    assert shown[-1] in state.extra_words
    end = logged(blocks, "block_end")[0]
    assert end["reason"] == "nothing_left" and end["showings"] == len(shown)
    assert end["elapsed_seconds"] == 1200.0 * len(shown)
    screens = sum(
        len(answer["screens"]) for kind in ANSWER_KINDS for answer in logged(blocks, kind)
    )
    assert end["seconds_on_screen"] == pytest.approx(300.0 * screens)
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
    assert reasons == {failed: "spacing", word_on_show(blocks, step): "on_show_unanswered"}
    # the card held ahead never reached the screen: the block counts it out, and it is still
    # a new card that this block could have shown, and no showing of its word
    held = blocks.state.showings[step.next_item.showing]
    assert end["showings"] == 2 and len(logged(blocks, "item_shown")) == 3
    assert held.withdrawn and held not in blocks.state.blocks[end["block"]].showings
    assert blocks.state.words[held.word].memory is None and held.word not in reasons
    replayed = LaneState.from_log(blocks.log)
    assert replayed.showings == blocks.state.showings and replayed.showings[held.id].withdrawn
    assert blocks.start(BOOK, 0).done
    assert not blocks.start(BOOK, 1).done


def test_an_item_held_ahead_is_no_showing_whichever_way_the_block_ends(blocks, app):
    # the reader leaves while the page waits after an answer: neither item after it was shown
    step = blocks.start(BOOK, 0)
    answered = step.item.showing
    step = give(blocks, step, *GOOD)
    with pytest.raises(ValueError, match="not the last one on screen"):
        blocks.leave(step.next_item.showing)  # held ahead: the page never showed it
    with pytest.raises(ValueError, match="not the one on show"):
        give(blocks, Step(step.next_item), *GOOD)  # nor can it be answered before it
    blocks.leave(answered)
    end = logged(blocks, "block_end")[0]
    assert end["showings"] == 1 and len(logged(blocks, "item_shown")) == 3
    assert [s.id for s in blocks.state.blocks[end["block"]].showings] == [answered]
    assert "on_show_unanswered" not in {card["reason"] for card in end["cards_left"]}
    # another block replaces one with an item held ahead: the item on show was shown, the
    # item held was not
    blocks.now.tick(minutes=30)
    step = blocks.study_now(BOOK, 1, 0)
    blocks.start(BOOK, 1)
    replaced = logged(blocks, "block_end")[1]
    assert replaced["reason"] == "another_block_started" and replaced["showings"] == 1
    assert blocks.state.showings[step.next_item.showing].withdrawn
    assert not blocks.state.showings[step.item.showing].withdrawn
    # the lead-time analysis reads the log as it is, and counts what was held and not shown
    assert check_log(read_events(blocks.log))["items_held_ahead_never_shown"] == 3
    assert LaneState.from_log(blocks.log).showings == blocks.state.showings


def test_an_extra_item_held_ahead_and_never_shown_leaves_its_word_free(blocks):
    step, _ = block_with_cards_of(blocks, 1)
    held = blocks.state.showings[step.next_item.showing]
    assert held.item == "extra"  # one card: a filler is sent after it
    word = held.word
    assert word in blocks.state.extra_words
    blocks.leave(step.item.showing)  # the card was the last on screen
    assert held.withdrawn and word not in blocks.state.extra_words
    assert held.id not in blocks.state.extra_items
    # so it can be drawn as an extra item again, and be assigned to a lane (both leave out
    # the tracked words and the extra words)
    excluded = set(blocks.state.words) | blocks.state.extra_words
    pool = blocks.candidates.out_of_text_at_hand(BOOK, excluded)
    assert word in {candidate.word for candidate in pool}
    assert LaneState.from_log(blocks.log).extra_words == blocks.state.extra_words


def test_the_end_of_a_block_is_decided_at_the_answer_to_its_last_item(blocks):
    step, (keep,) = block_with_cards_of(blocks, 1)
    blocks.now.tick(seconds=5)
    step = give(blocks, step, *GOOD)  # due after the reading: nothing more after the filler
    assert step.last and step.next_item is None  # the page's hint: it waits for the server
    blocks.now.tick(seconds=5)
    corrected = blocks.correct(step.previous.item.showing, "self_grade", "unknown", 1, CORRECTED_AT)
    # a correction decides nothing: the item on show is answered first
    assert corrected.item == step.item and corrected.next_item is None
    shown = len(logged(blocks, "item_shown"))
    # failed now: at the filler's answer the rule finds the card waiting, and the block goes on
    after = give(blocks, corrected, *GOOD)
    assert not after.done and len(logged(blocks, "item_shown")) == shown + 2
    assert not logged(blocks, "block_end")
    step = until_on_show(blocks, after, keep, seconds_per_item=60.0)
    step = give(blocks, step, *GOOD)
    assert step.last
    assert give(blocks, step, *GOOD).done  # nothing changed while the filler was on screen
    assert logged(blocks, "block_end")[0]["reason"] == "nothing_left"


def test_a_card_that_fell_due_while_the_last_item_was_on_screen_is_shown_in_the_block(blocks):
    step, (keep,) = block_with_cards_of(blocks, 1)
    step = give(blocks, step, *GOOD)
    assert step.last
    blocks.now.tick(days=30)  # the filler stays on screen for long: the card is due again
    after = give(blocks, step, *GOOD)
    assert not after.done and not logged(blocks, "block_end")
    assert keep in run_block(blocks, after, lambda word: GOOD)
    (again,) = [line for line in logged(blocks, "item_shown")[2:] if line["word"] == keep]
    assert again["reason"] in ("due", "probe")  # its probe may be due as well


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
        if word.lane in "BC" and word.chapter == 1 and word.first_card == "after"
    }
    assert due and after_the_section
    waiting = {  # cards not started in the menu block (the section just read is the first)
        word.word
        for word in blocks.state.words.values()
        if word.lane in "ABC" and word.memory is None and not card_started(word, 0)
    }
    assert after_the_section <= waiting <= due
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
    assert len(logged(blocks, "assignment")) == 3  # a block from the menu assigns no words
    # what is due, by the same rule; the second section's own cards wait for its end, and
    # their probes, though due, wait with them: a word's first showing is its first card
    shown = run_block(blocks, step, lambda word: GOOD, seconds_per_item=2.0)
    assert set(card_words(blocks, shown)) == due - waiting
    end = logged(blocks, "block_end")[1]
    assert end["reason"] == "nothing_left" and end["left"]["probes"] == len(waiting)
    menu_items = [e for e in logged(blocks, "item_shown") if e["block"] == menu_start["block"]]
    cards = {e["word"] for e in menu_items if e["item"] == "card"}
    probes = {e["word"] for e in menu_items if e["item"] == "probe"}
    assert {blocks.state.words[word].lane for word in probes} == {"D", "E"}
    assert {blocks.state.words[word].lane for word in cards} == {"A", "B", "C"}
    assert {e["probe"] for e in menu_items if e["item"] == "card"} == {True}
    # the block at the section's end comes as always, with the section's own new cards
    step = blocks.start(BOOK, 1)
    section_start = logged(blocks, "block_start")[2]
    assert (section_start["trigger"], section_start["chapter"]) == ("section_end", 1)
    assert blocks.state.block_of_section[BOOK, 1] == section_start["block"]
    shown = run_block(blocks, step, lambda word: GOOD)
    assert after_the_section <= set(shown)
    firsts = [e for e in logged(blocks, "item_shown") if e["word"] in after_the_section]
    assert len(firsts) == len(after_the_section)
    assert {(e["item"], e["reason"], e["probe"]) for e in firsts} == {("card", "new", True)}
    assert all(blocks.state.words[word].probe_done for word in after_the_section)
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
    shown, ahead = logged(blocks, "item_shown")[-2:]  # the first item and the one after it
    assert (shown["showing"], ahead["showing"]) == (first.item.showing, first.next_item.showing)
    assert shown["candidates"] == expected.candidates
    assert expected.candidates["showable"] > 10 and expected.candidates["probes_due"] > 0


def test_a_block_from_the_menu_is_written_only_when_something_is_due(blocks):
    run_block(blocks, blocks.start(BOOK, 0), lambda word: GOOD)
    lines = read_events(blocks.log)
    blocks.now.tick(seconds=5)
    assert blocks.study_now(BOOK, 1, 2).done  # every card was just answered; no probe is due
    # no block: one line that records the request
    (record,) = read_events(blocks.log)[len(lines) :]
    assert record["kind"] == "study_now_nothing_due" and record["time"] == blocks.now().isoformat()
    assert (record["book"], record["chapter"], record["position_eojeol"]) == (BOOK, 1, 2)
    assert len(blocks.state.blocks) == 1
    assert comparable(LaneState.from_log(blocks.log)) == comparable(blocks.state)
    assert blocks.study_now("story", 0, 0).done  # a book that is not a retelling: no record
    assert len(read_events(blocks.log)) == len(lines) + 1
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
    write_code_records(app.state.reader, BOOK)  # its sections are ready: the book is listed
    dev = app.state.dev_word_blocks
    dev.candidates = FakeCandidates(lexicon)
    dev.now = Clock()
    client = TestClient(app)
    page = client.get("/dev/reader").text
    menu = page.split('<dialog id="reader-menu"')[1].split("</dialog>")[0]
    assert '<button type="button" id="study-now" class="choice study-now" hidden>' in menu
    data = json.loads(page.split('id="reader-data">')[1].split("</script>")[0])
    # the reader's books only: a book the pipeline did not prepare is not offered
    assert BOOK in data["books"] and "story" not in data["books"]
    url = f"/dev/reader/books/{BOOK}/chapters/1/word-block/study-now"
    assert client.post(url, json={"position": 0}).json()["done"] is True  # no word tracked yet
    assert [event["kind"] for event in read_events(dev.log)] == ["study_now_nothing_due"]
    first = client.get(f"/dev/reader/books/{BOOK}/chapters/0/word-block").json()
    client.post("/dev/reader/word-block/later", json={"showing": first["item"]["showing"]})
    # the cards the reader left with Later
    step = client.post(url, json={"position": 3}).json()
    assert step["done"] is False and set(step["item"]) == {"showing", "word", "follow_up"}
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
    waiting = next(
        w for w in words_of(blocks, "C", chapter=1) if state.words[w].first_card == "after"
    )
    before = {word: state.words[word].memory for word in (reviewed, untold)}
    blocks.now.tick(hours=2)
    page_start = blocks.now()
    # the lane C word twice (the second time tapped, 45 seconds in), lane B's once
    lemmas = [*map(blocks.spelling, (reviewed, untold, waiting, reviewed)), "끝"]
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
    # read with the page left open, then turned at once on coming back: one moment for all
    read_page(blocks, 1, [blocks.spelling(reviewed)] * 3, seconds=6.0, turned=False)
    read_page(blocks, 1, [blocks.spelling(reviewed)] * 3, seconds=0.0)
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


def test_a_word_opened_twice_and_then_checked_is_one_hard_review(blocks):
    run_block(blocks, blocks.start(BOOK, 0), lambda word: GOOD)
    reviewed = words_of(blocks, "C", chapter=0)[0]
    before = blocks.state.words[reviewed].memory
    blocks.now.tick(hours=2)
    page_start = blocks.now()
    marks = [(10.0, "tap", 0), (12.0, "tap", 0), (13.0, "check", 0)]
    read_page(blocks, 1, [blocks.spelling(reviewed), "끝"], marks=marks)
    blocks.start(BOOK, 1)
    (check,) = logged(blocks, "reading_review")
    assert (check["outcome"], check["grade"], check["applied"]) == ("check", "HARD", True)
    assert datetime.fromisoformat(check["review_time"]) == page_start + timedelta(seconds=10)
    assert check["memory_before"] == before.to_dict()


def test_a_meeting_already_reviewed_is_not_reviewed_again_for_a_later_mark(blocks):
    run_block(blocks, blocks.start(BOOK, 0), lambda word: GOOD)
    reviewed = words_of(blocks, "C", chapter=0)[0]
    blocks.now.tick(hours=2)
    shown = read_page(blocks, 1, [blocks.spelling(reviewed), "끝"])
    blocks.study_now(BOOK, 1, 0)
    assert [r["outcome"] for r in logged(blocks, "reading_review")] == ["no_tap"]
    # back on the page in the same section, the word is looked up
    blocks.now.tick(minutes=1)
    again = {"page_view": uuid4(), "time": blocks.now()}
    tap = ReadingEvent(
        id=uuid4(),
        kind="tap",
        word="0:0",
        elapsed_ms=1000.0,
        **shown.model_dump(include={"visit", "book", "chapter", "version", "start", "end"}),
        **again,
    )
    blocks.reading_log.append([shown.model_copy(update={"id": uuid4(), **again}), tap])
    (view, _) = blocks.page_views()
    assert view.outcome("0:0") == "tap"  # the learner model hears of it
    blocks.now.tick(minutes=1)
    blocks.start(BOOK, 1)
    assert len(logged(blocks, "reading_review")) == 1


def test_a_block_opened_in_the_middle_of_a_page_leaves_the_page_for_a_later_block(blocks):
    run_block(blocks, blocks.start(BOOK, 0), lambda word: GOOD)
    reviewed = words_of(blocks, "C", chapter=0)[0]
    blocks.now.tick(hours=2)
    words = [blocks.spelling(reviewed), "끝"]
    read_page(blocks, 1, words, turned=False)
    blocks.study_now(BOOK, 1, 0)
    assert logged(blocks, "reading_review") == []
    read_page(blocks, 1, words, marks=[(5.0, "tap", 0)])
    blocks.start(BOOK, 1)
    assert [r["outcome"] for r in logged(blocks, "reading_review")] == ["tap"]


def test_a_repaired_card_takes_no_correction_of_an_older_answer_and_a_closed_one_no_reading(blocks):
    step = blocks.start(BOOK, 0)
    run_block(blocks, step, lambda word: GOOD)
    reviewed, closed = words_of(blocks, "C", chapter=0)[:2]
    blocks.now.tick(hours=1)
    for word, is_closed in ((reviewed, False), (closed, True)):
        tracked_word = blocks.state.words[word]
        blocks.write(
            "card_repair",
            blocks.now(),
            word=word,
            word_after=word,
            gloss=tracked_word.gloss,
            closed=is_closed,
            memory_after=None if is_closed else tracked_word.memory.to_dict(),
        )
    showing = next(s for s in blocks.state.showings.values() if s.word == reviewed)
    with pytest.raises(ValueError, match="repaired after this answer"):
        blocks.correct(showing.id, "answer", "unknown", 1, "2026-12-16T12:00:00.000+09:00")
    blocks.now.tick(hours=1)
    read_page(blocks, 1, [*map(blocks.spelling, (reviewed, closed)), "끝"])
    blocks.start(BOOK, 1)
    assert [r["word"] for r in logged(blocks, "reading_review")] == [reviewed]
    assert comparable(LaneState.from_log(blocks.log)) == comparable(blocks.state)


def restarted_card(blocks: WordBlocks) -> tuple[Step, str]:
    """A lane A word answered in the first block and then started again by a repair, and the
    step of a block opened later that shows its card as a new one."""
    step, (word,) = block_with_cards_of(blocks, 1)
    run_block(blocks, step, lambda word: GOOD)
    blocks.now.tick(hours=1)
    gloss = blocks.state.words[word].gloss
    repair = dict(word=word, word_after=word, gloss=gloss, closed=False, memory_after=None)
    blocks.write("card_repair", blocks.now(), **repair)
    blocks.loaded = None  # a restart: what follows is known from the log alone
    for other in blocks.state.words.values():
        if other.word != word:
            other.lane, other.probe_done = "E", True
    blocks.now.tick(hours=1)
    step = blocks.study_now(BOOK, 1, 0)
    assert word_on_show(blocks, step) == word
    return step, word


def test_a_card_started_again_by_a_repair_writes_no_second_first_answer_to_the_evidence(
    blocks, app
):
    step, word = restarted_card(blocks)
    evidence = read_log(app.state.settings.observations).observations
    of_the_word = [o for o in evidence if o.distinct_word == word]
    assert len(of_the_word) == 1  # its first card ever
    give(blocks, step, *GOOD)
    answered = [card for card in logged(blocks, "card_answer") if card["word"] == word][-1]
    assert (answered["memory_before"], answered["observation"]) == (None, None)
    assert blocks.state.words[word].memory is not None
    after = read_log(app.state.settings.observations).observations
    assert [o for o in after if o.distinct_word == word] == of_the_word


def test_an_answer_given_after_a_repair_can_be_corrected(blocks):
    step, word = restarted_card(blocks)
    showing = step.item.showing
    give(blocks, step, *GOOD)
    good = blocks.state.words[word].memory
    blocks.correct(showing, "self_grade", "unknown", 1, "2026-12-16T12:00:00.000+09:00")
    (correction,) = logged(blocks, "answer_correction")
    assert (correction["grade"], correction["memory_before"]) == ("AGAIN", None)
    assert correction["observation_correction"] is None
    assert blocks.state.words[word].memory.due < good.due
    assert comparable(LaneState.from_log(blocks.log))[0][word] == blocks.state.words[word]


def test_an_out_of_text_word_that_turns_up_in_a_read_page_is_logged_and_keeps_its_lane(blocks):
    run_block(blocks, blocks.start(BOOK, 0), lambda word: GOOD)
    stray = words_of(blocks, "E")[0]
    blocks.now.tick(hours=1)
    read_page(blocks, 1, [blocks.spelling(stray), "끝", blocks.spelling(stray)])
    blocks.start(BOOK, 1)
    (seen,) = logged(blocks, "out_of_text_word_seen")
    assert (seen["word"], seen["lane"], seen["chapter"]) == (stray, "E", 1)
    assert blocks.state.words[stray].seen_in_text and blocks.state.words[stray].lane == "E"


# ---- probes ------------------------------------------------------------------------------


def first_time_then_good(first: tuple[str, str]) -> callable:
    """A policy for `run_block`: `first` at a word's first showing from now on, Good after."""
    seen = set()

    def policy(word):
        if word in seen:
            return GOOD
        seen.add(word)
        return first

    return policy


def test_every_word_is_probed_once_a_card_by_a_review_and_a_probe_item_reaches_nothing(blocks, app):
    without_extra_items(blocks)  # tracked words only
    run_block(blocks, blocks.start(BOOK, 0), lambda word: GOOD)
    state = blocks.state
    # the block after section 1 (`blocks.start(BOOK, 1)` below) starts the cards of these words
    first_forty = {
        word.word: word.memory
        for word in state.words.values()
        if word.lane in "DE" or card_started(word, 1)
    }
    cards_before = len(logged(blocks, "card_answer"))
    evidence_before = len(read_log(app.state.settings.observations).observations)
    blocks.now.tick(days=7, minutes=1)  # every probe is due
    step = blocks.start(BOOK, 1)
    policy = first_time_then_good(FAMILIAR)
    while not step.done:
        word = state.words[word_on_show(blocks, step)]
        showing = state.showings[step.item.showing]
        if word.lane in "DE":  # a probe item: the first tap alone, straight to the next item
            assert (showing.item, showing.with_reveal, showing.probe) == ("probe", False, False)
            assert step.item.screens == ("answer",) and step.item.meaning is None
            with pytest.raises(ValueError, match="no reveal"):
                times = screen_times(("answer",), "familiar", None)
                blocks.answer(step.item.showing, "familiar", "unknown", times)
        else:  # a card, as ever: its showing is the word's probe when that is due
            assert (showing.item, showing.with_reveal) == ("card", True)
            assert step.item.screens == WITH_REVEAL and step.item.meaning == word.gloss
        blocks.now.tick(seconds=5)
        step = give(blocks, step, *policy(word.word))
    assert all(state.words[word].probe_done for word in first_forty)  # every started word
    probes = logged(blocks, "probe_answer")
    assert len(probes) == 36 and {probe["answer"] for probe in probes} == {"familiar"}
    assert Counter(probe["lane"] for probe in probes) == dict.fromkeys("DE", 18)
    for probe in probes:
        assert (probe["answer_scale"], probe["self_grade"]) == (FOUR_BUTTONS, None)
        assert len(probe["screens"]) == 1 and "verified" not in probe
        assert datetime.fromisoformat(probe["probe_due"]) <= blocks.now()
        assert state.words[probe["word"]].memory is None  # the scheduler is not told
    # a card-lane word has no probe item: one showing of its card is its probe, a review
    new_cards = logged(blocks, "card_answer")[cards_before:]
    as_probe = [card for card in new_cards if card["probe"]]
    wanted = Counter(
        state.words[word].lane for word in first_forty if state.words[word].lane in "ABC"
    )
    assert Counter(card["lane"] for card in as_probe) == wanted
    assert len({card["word"] for card in as_probe}) == sum(wanted.values())  # once each
    shown = {event["showing"]: event for event in logged(blocks, "item_shown")}
    for card in as_probe:
        line = shown[card["showing"]]
        before = first_forty[card["word"]]
        # the word's first showing in the block, whatever the schedule said: none was due
        assert (line["probe"], line["reason"]) == (True, "probe" if before else "new")
        assert card["grade"] == "AGAIN" and (card["answer"], card["self_grade"]) == FAMILIAR
        assert card["memory_before"] == (before.to_dict() if before else None)
        assert card["showing_in_block"] == 1
        assert datetime.fromisoformat(card["probe_due"]) <= datetime.fromisoformat(card["time"])
        assert state.words[card["word"]].memory != before
    # and it came back in the block as any failed card does, no probe any more (but for the
    # last ones, which found no filler for their wait and were left for after the reading)
    again = {
        card["word"] for card in new_cards if card["word"] in first_forty and not card["probe"]
    }
    assert again and again <= {card["word"] for card in as_probe}
    # the learner's evidence: the first showing of a word's card, nothing else
    firsts = [card for card in new_cards if card["memory_before"] is None]
    evidence = read_log(app.state.settings.observations).observations
    assert firsts and len(evidence) - evidence_before == len(firsts) < len(new_cards)
    assert [o.id for o in evidence[evidence_before:]] == [card["observation"] for card in firsts]
    assert {card["observation"] for card in new_cards if card["memory_before"]} == {None}
    assert not {o.id for o in evidence} & {f"word-block-{probe['showing']}" for probe in probes}
    # no word is probed again
    blocks.now.tick(days=30)
    run_block(blocks, blocks.start(BOOK, 2), lambda word: GOOD)
    later = {p["word"] for p in logged(blocks, "probe_answer")[len(probes) :]}
    later |= {
        c["word"]
        for c in logged(blocks, "card_answer")[cards_before + len(new_cards) :]
        if c["probe"]
    }
    assert later and not later & set(first_forty)


# ---- the log, and the state rebuilt from it ----------------------------------------------


def comparable(state: LaneState) -> tuple:
    return (
        state.words,
        state.assigned_sections,
        state.sections_awaited,
        state.blocks,
        state.block_of_section,
        state.meetings_reviewed,
    )


def test_the_state_is_rebuilt_from_the_log_and_a_block_goes_on_after_a_restart(blocks, app):
    run_block(blocks, blocks.start(BOOK, 0), lambda word: AGAIN if hash(word) % 2 else GOOD)
    reviewed = words_of(blocks, "C", chapter=0)[0]
    blocks.now.tick(hours=3)
    page = [blocks.spelling(reviewed), "끝"]
    read_page(blocks, 1, page, marks=[(10.0, "tap", 0), (12.0, "check", 0)])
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
        return policy.setdefault(word, (GOOD, AGAIN, HARD)[len(policy) % 3])

    run_block(blocks, blocks.start(BOOK, 0), mixed, seconds_per_item=1.0)
    blocks.now.tick(days=7, minutes=1)  # probes, due cards and new cards in one block
    # every card fails once: the last ones wait for their time, first behind probe items
    # (spacers), then behind extra items
    fail_once = first_time_then_good(AGAIN)
    run_block(blocks, blocks.start(BOOK, 1), fail_once, seconds_per_item=1.0)
    state, settings = LaneState(), LaneSettings()
    reasons = Counter()
    events = read_events(blocks.log)
    for number, event in enumerate(events):
        # the state as the log gives it up to this line draws the item the line names
        if event["kind"] in ("item_shown", "block_end"):
            block = state.blocks[event["block"]]
            draw = draw_item_after(state, block, datetime.fromisoformat(event["time"]), settings)
        if event["kind"] == "item_shown":
            assert (draw.reason, draw.step) == (event["reason"], event["step"])
            assert draw.candidates == event["candidates"]
            if event["item"] == "extra":  # the word: the same generator over the logged pool
                generator = block_generator(block)
                extra = event["extra"]
                assert int(generator.integers(extra["pool_size"])) == extra["pool_index"]
                assert bool(generator.random() < 0.30) == event["with_reveal"]
            else:
                assert (draw.item.word, draw.item.item) == (event["word"], event["item"])
                assert draw.item.probe == event["probe"]
                assert event["with_reveal"] == (event["item"] == "card")
            reasons[event["reason"]] += 1
        if event["kind"] == "block_end":
            assert block.on_show() is None  # every item was answered, the block was done
        state.apply(event)
        decisions = ("item_shown", "block_end", *ANSWER_KINDS)  # not a leech's record
        following = next((e for e in events[number + 1 :] if e["kind"] in decisions), None)
        if event["kind"] in ANSWER_KINDS and following["kind"] != "item_shown":
            block = state.blocks[event["block"]]
            draw = draw_item_after(state, block, datetime.fromisoformat(event["time"]), settings)
            if following["kind"] == "block_end":  # the rule ended the block at this answer
                assert draw.reason is None and block.on_show() is None
                reasons["end"] += 1
            else:  # nothing after the filler on show for now: decided again at its answer
                assert draw.reason is None and block.on_show().item != "card"
                reasons["nothing ahead"] += 1
    assert comparable(state) == comparable(blocks.state)
    assert reasons["new"] and reasons["probe"] and reasons["due"] and reasons["end"] >= 2
    assert reasons["nothing ahead"] >= 2
    assert reasons["spacer"] + reasons["spacer_ahead"] and reasons["extra"] + reasons["extra_ahead"]


def test_an_answer_posted_twice_is_recorded_once(blocks):
    step = blocks.start(BOOK, 0)
    following = give(blocks, step, *GOOD)
    assert give(blocks, step, *AGAIN) == following  # the first answer stands; the same reply
    # the first two at the start, the third at the answer
    assert len(logged(blocks, "card_answer")) == 1 and len(logged(blocks, "item_shown")) == 3
    assert following.item == step.next_item
    assert logged(blocks, "card_answer")[0]["grade"] == "GOOD"
    assert following.item.showing != step.item.showing
    assert following.previous.item == step.item
    assert (following.previous.answer, following.previous.self_grade) == GOOD
    showing = following.item.showing
    with pytest.raises(ValueError, match="unknown second tap"):  # a first tap is no second tap
        blocks.answer(showing, "known", "guess", screen_times(WITH_REVEAL, "known", "guess"))
    with pytest.raises(ValueError, match="unknown second tap"):  # the reveal asks for one
        blocks.answer(showing, "known", None, screen_times(WITH_REVEAL, "known", None))
    with pytest.raises(ValueError, match="screen times"):  # not the item's screens
        blocks.answer(showing, "known", "known", screen_times(("answer",), "known", None))
    for old_button in ("know", "new"):  # the three buttons are gone
        with pytest.raises(ValueError, match="unknown answer"):
            times = screen_times(WITH_REVEAL, old_button, "known")
            blocks.answer(showing, old_button, "known", times)
    assert len(logged(blocks, "card_answer")) == 1


def test_a_card_logs_when_each_screen_was_shown_and_tapped(blocks):
    give(blocks, blocks.start(BOOK, 0), *GOOD)
    (card,) = logged(blocks, "card_answer")
    assert [screen["screen"] for screen in card["screens"]] == list(WITH_REVEAL)
    assert [screen["choice"] for screen in card["screens"]] == ["known", "known"]
    for screen in card["screens"]:
        assert (screen["shown_at"], screen["answered_at"]) == (SHOWN_AT, ANSWERED_AT)
        assert screen["duration_ms"] == 1500
    assert card["time_zone"] == "Asia/Seoul" and card["session_started_at"] == SHOWN_AT


def test_time_with_the_page_hidden_is_logged_and_not_counted_as_time_on_the_card(blocks):
    step = blocks.start(BOOK, 0)
    item = step.item
    assert item.screens == WITH_REVEAL
    # the phone was locked for an hour with the word on show; the meaning took 1.5 seconds
    times = ScreenTimes(
        SHOWN_AT,
        "Asia/Seoul",
        (
            ScreenTime("answer", SHOWN_AT, ANSWERED_AT, 3_602_000, "known", hidden_ms=3_600_000),
            ScreenTime("reveal", SHOWN_AT, ANSWERED_AT, 1500, "known", hidden_ms=0),
        ),
    )
    blocks.answer(item.showing, "known", "known", times)
    (card,) = logged(blocks, "card_answer")
    assert [screen["hidden_ms"] for screen in card["screens"]] == [3_600_000, 0]
    assert [screen["duration_ms"] for screen in card["screens"]] == [3_602_000, 1500]
    (block,) = blocks.state.blocks.values()
    assert block.seconds_spent() == pytest.approx(3.5)
    (replayed,) = LaneState.from_log(blocks.log).blocks.values()  # and after a restart
    assert replayed.seconds_spent() == pytest.approx(3.5)


# ---- every showing of a card is a review ---------------------------------------------------


def until_on_show(blocks: WordBlocks, step: Step, word: str, seconds_per_item=20.0) -> Step:
    """Answer the items on show (Good) until the distinct word `word` is the one on show."""
    while word_on_show(blocks, step) != word:
        blocks.now.tick(seconds=seconds_per_item)
        step = give(blocks, step, *GOOD)
    return step


@pytest.mark.parametrize(
    ("taps", "grade", "other", "other_grade"),
    [
        (GOOD, Grade.GOOD, ("self_grade", "unknown"), Grade.AGAIN),
        (HARD, Grade.HARD, ("answer", "known"), Grade.GOOD),
        (("known", "unknown"), Grade.AGAIN, ("self_grade", "known"), Grade.GOOD),
        (("familiar", "known"), Grade.AGAIN, ("answer", "guess"), Grade.HARD),
        (AGAIN, Grade.AGAIN, ("answer", "known"), Grade.AGAIN),  # the second tap holds it down
    ],
)
def test_a_later_showing_of_a_card_is_the_same_item_graded_by_its_two_taps(
    blocks, app, taps, grade, other, other_grade
):
    step, keep = block_with_cards_of(blocks, 3)
    word, first_showing = word_on_show(blocks, step), step.item.showing
    first_item = step.item
    assert first_item.screens == WITH_REVEAL
    blocks.now.tick(seconds=5)
    step = until_on_show(blocks, give(blocks, step, *AGAIN), word)
    make_probes_due(blocks, 2, keep)  # so that the block goes on after the card
    # the word's second showing: the same item as the first, but for its id
    item = step.item
    assert (item.word, item.screens, item.meaning) == (
        blocks.spelling(word),
        WITH_REVEAL,
        first_item.meaning,
    )
    assert item.meaning == blocks.state.words[word].gloss
    before = blocks.state.words[word].memory
    evidence_before = read_log(app.state.settings.observations).observations
    cards_before = logged(blocks, "card_answer")
    blocks.now.tick(seconds=30)
    answered_at = blocks.now()

    following = blocks.answer(item.showing, *taps, screen_times(WITH_REVEAL, *taps))
    # sent twice, even with other taps: taken once, the same reply
    assert blocks.answer(item.showing, *GOOD, screen_times(WITH_REVEAL, *GOOD)) == following
    assert blocks.answer(item.showing, *AGAIN, screen_times(WITH_REVEAL, *AGAIN)) == following
    # a review like the first: the memory that grade gives at that time
    expected, elapsed_days = review(before, grade, answered_at, 0.80, 0.5)
    assert blocks.state.words[word].memory == expected
    assert len(logged(blocks, "card_answer")) == len(cards_before) + 1
    card = logged(blocks, "card_answer")[-1]
    assert (card["answer_scale"], card["answer"], card["self_grade"]) == (FOUR_BUTTONS, *taps)
    assert (card["grade"], card["probe"], card["observation"]) == (grade.name, False, None)
    assert "format" not in card and "recalled" not in card
    assert [screen["screen"] for screen in card["screens"]] == list(WITH_REVEAL)
    assert [screen["choice"] for screen in card["screens"]] == list(taps)
    assert [screen["duration_ms"] for screen in card["screens"]] == [1500, 1500]
    assert card["memory_before"] == before.to_dict() and card["elapsed_days"] == elapsed_days
    assert card["memory_after"] == expected.to_dict() and card["fuzz_draw"] == 0.5
    assert card["showing_in_block"] == 2
    assert card["failures_in_block"] == (2 if grade == Grade.AGAIN else 1)
    shown = {event["showing"]: event for event in logged(blocks, "item_shown")}
    for showing in (first_showing, item.showing):
        line = shown[showing]
        assert (line["answer_scale"], line["with_reveal"]) == (FOUR_BUTTONS, True)
        assert "format" not in line
    assert shown[first_showing]["memory"] is None and shown[item.showing]["memory"] is not None
    first_card = next(e for e in cards_before if e["showing"] == first_showing)
    assert (first_card["grade"], first_card["memory_before"]) == ("AGAIN", None)
    assert first_card["observation"] == f"word-block-{first_showing}"
    # the learner's evidence: each word's first showing wrote an observation, this one none
    evidence = read_log(app.state.settings.observations)
    assert evidence.observations == evidence_before
    of_cards = [o for o in evidence_before if o.source.startswith("word-block/")]
    assert [o.id for o in of_cards] == [e["observation"] for e in cards_before]
    assert {o.answer_scale for o in evidence_before} == {FOUR_BUTTONS}
    assert item.showing not in json.dumps([o.to_dict() for o in evidence.observations])

    # "Change the last answer": the previous item with both taps, each of which can be changed
    previous = following.previous
    assert (previous.item, previous.answer, previous.self_grade) == (item, *taps)
    assert previous.to_dict()["responses"] == {"answer": taps[0], "self_grade": taps[1]}
    with pytest.raises(ValueError, match="reviewed again"):  # the first card: an older review
        blocks.correct(first_showing, "answer", "known", 1, CORRECTED_AT)
    with pytest.raises(ValueError, match="cannot correct field"):  # no such answer any more
        blocks.correct(item.showing, "recalled", "knew", 1, CORRECTED_AT)
    blocks.now.tick(seconds=20)
    field, new = other
    for _ in range(2):  # sent twice: taken once
        blocks.correct(item.showing, field, new, 7, CORRECTED_AT)
    corrected, _ = review(before, other_grade, answered_at, 0.80, 0.5)
    assert blocks.state.words[word].memory == corrected
    (line,) = logged(blocks, "answer_correction")
    original = dict(zip(("answer", "self_grade"), taps, strict=True))
    assert (line["field"], line["old"], line["new"]) == (field, original[field], new)
    changed = original | {field: new}
    assert (line["answer"], line["self_grade"]) == (changed["answer"], changed["self_grade"])
    assert line["answer_scale"] == FOUR_BUTTONS and "format" not in line and "recalled" not in line
    assert (line["grade_before"], line["grade"]) == (grade.name, other_grade.name)
    assert line["review_time"] == card["time"] == answered_at.isoformat()
    assert line["memory_before"] == before.to_dict() and line["elapsed_days"] == elapsed_days
    assert line["memory_replaced"] == expected.to_dict()
    assert line["memory_after"] == corrected.to_dict()
    assert line["observation_correction"] is None  # no observation to correct
    showing = blocks.state.showings[item.showing]
    assert (showing.answer, showing.self_grade) == (changed["answer"], changed["self_grade"])
    assert showing.grade == other_grade
    # the state rebuilt from the log is the same
    replayed = LaneState.from_log(blocks.log)
    assert replayed.words[word].memory == corrected
    assert replayed.showings == blocks.state.showings
    # and back again
    blocks.correct(item.showing, field, original[field], 8, CORRECTED_AT)
    assert blocks.state.words[word].memory == expected
    assert LaneState.from_log(blocks.log).words[word].memory == expected
    assert LaneState.from_log(blocks.log).showings == blocks.state.showings
    assert read_log(app.state.settings.observations).corrections == []
    assert read_log(app.state.settings.observations).observations == evidence_before


def test_a_correction_can_make_a_card_a_leech_and_can_take_the_eighth_failure_back(blocks):
    step, (keep,) = block_with_cards_of(blocks, 1)
    block = blocks.state.blocks[blocks.state.block_of_section[BOOK, 0]]
    for _ in range(7):
        blocks.now.tick(seconds=20)
        step = until_on_show(blocks, give(blocks, step, *AGAIN), keep)
    assert block.card_failures(keep) == 7 and step.item.screens == WITH_REVEAL
    blocks.now.tick(seconds=20)
    following = give(blocks, step, *GOOD)  # the eighth showing: known
    passed = blocks.state.words[keep].memory
    assert not logged(blocks, "card_set_aside") and block.card_failures(keep) == 7
    # it was a misclick. The eighth failure sets the card aside, when it is corrected
    blocks.now.tick(seconds=5)
    blocks.correct(step.item.showing, "self_grade", "unknown", 1, CORRECTED_AT)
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
    blocks.correct(step.item.showing, "self_grade", "known", 2, CORRECTED_AT)
    assert block.card_failures(keep) == 7 and blocks.state.words[keep].memory == passed
    blocks.correct(step.item.showing, "answer", "familiar", 3, CORRECTED_AT)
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
        (("known", "unknown"), "self_grade", "known", Grade.GOOD),  # Again becomes Good
        (GOOD, "self_grade", "unknown", Grade.AGAIN),  # Good becomes Again
        (GOOD, "answer", "guess", Grade.HARD),  # a guess that was right: Hard
        (GOOD, "answer", "familiar", Grade.AGAIN),  # no claim to know it any more: Again
    ],
)
def test_a_corrected_card_is_reviewed_again_as_if_the_new_grade_was_given_then(
    blocks, app, first, field, new, grade
):
    step, keep = block_with_cards_of(blocks, 4)
    word = word_on_show(blocks, step)
    others = set(keep) - {word}
    blocks.now.tick(seconds=5)
    answered_at = blocks.now()
    following = give(blocks, step, *first)
    assert word_on_show(blocks, following) in others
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
    assert others <= set(rest) and len(rest) == len(set(rest))
    cards = {shown for shown in rest if shown in blocks.state.words}  # not the extra items
    assert cards - others == ({word} if grade == Grade.AGAIN else set())


def test_a_correction_of_a_later_review_starts_from_the_memory_before_it(blocks):
    step, _ = block_with_cards_of(blocks, 3)
    keep = word_on_show(blocks, step)
    blocks.now.tick(seconds=5)
    second = give(blocks, step, *AGAIN)
    while word_on_show(blocks, second) != keep:  # the two other cards, then the failed one
        blocks.now.tick(seconds=5)
        second = give(blocks, second, *GOOD)
    before = blocks.state.words[keep].memory
    blocks.now.tick(seconds=30)
    answered_at = blocks.now()
    assert second.item.screens == WITH_REVEAL  # the word's second showing
    third = give(blocks, second, "known", "unknown")
    blocks.correct(second.item.showing, "self_grade", "known", 1, CORRECTED_AT)
    expected, elapsed_days = review(before, Grade.GOOD, answered_at, 0.80, 0.5)
    assert blocks.state.words[keep].memory == expected
    (line,) = logged(blocks, "answer_correction")
    assert line["memory_before"] == before.to_dict() and line["elapsed_days"] == elapsed_days
    assert elapsed_days == pytest.approx((answered_at - before.last_review).total_seconds() / 86400)
    assert elapsed_days > 36 / 86400  # it came back when it was due
    # the first showing can no longer be changed: the word was reviewed again since
    assert word_on_show(blocks, third) != keep
    with pytest.raises(ValueError, match="reviewed again"):
        blocks.correct(step.item.showing, "answer", "known", 2, CORRECTED_AT)
    assert len(logged(blocks, "answer_correction")) == 1


def test_a_correction_must_be_one_the_page_offers(blocks):
    step = blocks.start(BOOK, 0)
    showing = step.item.showing
    with pytest.raises(ValueError, match="not been answered"):
        blocks.correct(showing, "answer", "known", 1, CORRECTED_AT)
    give(blocks, step, *FAMILIAR)
    refused = [
        ("self_grade", "guess"),  # a first tap is no second tap
        ("answer", "know"),  # the buttons of the old formats
        ("self_grade", "match"),
        ("answer", "maybe"),
    ]
    for field, new in refused:
        with pytest.raises(ValueError, match="cannot be changed"):
            blocks.correct(showing, field, new, 1, CORRECTED_AT)
    for field, new in (("grade", "GOOD"), ("recalled", "knew")):
        with pytest.raises(ValueError, match="cannot correct field"):
            blocks.correct(showing, field, new, 1, CORRECTED_AT)
    with pytest.raises(ValueError):  # a time without a UTC offset
        blocks.correct(showing, "answer", "known", 1, "2026-12-17T18:00:09")
    blocks.correct(showing, "answer", "familiar", 1, CORRECTED_AT)  # no change: nothing to log
    assert not logged(blocks, "answer_correction")


def test_both_taps_of_the_last_item_can_be_changed_to_any_of_their_buttons(blocks, app):
    """Unknown tapped twice by accident on a known word: the first tap alone changed to Known
    is still Again (the second tap holds the grade down); with the second changed too the
    card is Good, as if that had been tapped at first."""
    step, _ = block_with_cards_of(blocks, 2)
    showing, word = step.item.showing, word_on_show(blocks, step)
    blocks.now.tick(seconds=5)
    answered_at = blocks.now()
    give(blocks, step, *AGAIN)
    failed = blocks.state.words[word].memory
    blocks.correct(showing, "answer", "known", 1, CORRECTED_AT)
    (between,) = logged(blocks, "answer_correction")
    assert (between["answer"], between["self_grade"]) == ("known", "unknown")
    assert between["grade"] == "AGAIN" and blocks.state.words[word].memory == failed
    blocks.correct(showing, "self_grade", "known", 2, CORRECTED_AT)
    expected, _ = review(None, Grade.GOOD, answered_at, 0.80, 0.5)
    assert blocks.state.words[word].memory == expected
    line = logged(blocks, "answer_correction")[-1]
    assert (line["answer"], line["self_grade"], line["grade"]) == ("known", "known", "GOOD")
    assert LaneState.from_log(blocks.log).words[word].memory == expected
    # the learner's evidence reads the same: known, and known after the meaning
    evidence = read_log(app.state.settings.observations)
    observation = next(o for o in evidence.observations if o.distinct_word == word)
    assert (observation.answer, observation.follow_up.self_grade) == GOOD
    # any button of either tap: a guess that was right is Hard, and wrong after all is Again
    blocks.correct(showing, "answer", "guess", 3, CORRECTED_AT)
    hard, _ = review(None, Grade.HARD, answered_at, 0.80, 0.5)
    assert blocks.state.words[word].memory == hard
    assert logged(blocks, "answer_correction")[-1]["grade"] == "HARD"
    blocks.correct(showing, "self_grade", "unknown", 4, CORRECTED_AT)
    assert blocks.state.words[word].memory == failed
    with pytest.raises(ValueError):  # no second tap outside its two buttons
        blocks.correct(showing, "self_grade", "maybe", 5, CORRECTED_AT)
    observation = next(
        o for o in read_log(app.state.settings.observations).observations if o.distinct_word == word
    )
    assert (observation.answer, observation.follow_up.self_grade) == ("guess", "unknown")


def test_a_corrected_probe_item_changes_its_logged_tap_and_a_card_probe_its_review(blocks, app):
    without_extra_items(blocks)
    run_block(blocks, blocks.start(BOOK, 0), lambda word: GOOD)
    state = blocks.state
    blocks.now.tick(days=7, minutes=1)  # every probe is due
    step = blocks.start(BOOK, 1)
    policy = first_time_then_good(FAMILIAR)
    corrected = {}  # the kind of item -> a showing of it that was a probe
    while not step.done:
        word = state.words[word_on_show(blocks, step)]
        showing = state.showings[step.item.showing]
        blocks.now.tick(seconds=5)
        step = give(blocks, step, *policy(word.word))
        is_probe = showing.item == "probe" or showing.probe
        if not is_probe or showing.item in corrected:
            continue
        corrected[showing.item] = showing
        assert step.previous.item.showing == showing.id  # as the page had it to change
        memory = word.memory
        blocks.correct(showing.id, "answer", "known", 1, CORRECTED_AT)
        if showing.item == "probe":  # logged, and nothing else: the scheduler is not told
            with pytest.raises(ValueError):  # no reveal: no second tap to change
                blocks.correct(showing.id, "self_grade", "known", 2, CORRECTED_AT)
            assert word.memory is None and memory is None and word.probe_done
        else:  # a review: graded again, and still the word's probe
            assert word.memory == memory and showing.grade == Grade.AGAIN  # known, then unknown
            blocks.correct(showing.id, "self_grade", "known", 2, CORRECTED_AT)
            assert word.memory != memory and showing.grade == Grade.GOOD and word.probe_done
    assert set(corrected) == {"probe", "card"}
    lines = logged(blocks, "answer_correction")
    assert [line["item"] for line in lines].count("probe") == 1 and len(lines) == 3
    (probe_line,) = [line for line in lines if line["item"] == "probe"]
    assert not {"grade", "memory_after", "observation_correction"} & set(probe_line)
    assert (corrected["probe"].answer, corrected["probe"].self_grade) == ("known", None)
    assert (corrected["card"].answer, corrected["card"].self_grade) == ("known", "known")
    probes = {probe["showing"]: probe for probe in logged(blocks, "probe_answer")}
    assert probes[corrected["probe"].id]["answer"] == "familiar"  # the line stays as pressed
    assert comparable(LaneState.from_log(blocks.log)) == comparable(state)


# ---- what the page is sent ---------------------------------------------------------------

MARKERS = re.compile(
    r"lane|bucket|probe|timing|lead|first.card|pre.?teach|verif|pool|in.text|out.of.text|"
    r"card|yardstick|=\"[A-E]\"|\"[A-E]\"",
    re.IGNORECASE,
)


def posted_answer(item: dict, answer: str, self_grade: str) -> dict:
    """The body the page posts for an item it was sent: the first tap and, when the item has
    a reveal, the second."""
    screens = item["follow_up"]["screens"]
    second = self_grade if "reveal" in screens else None
    times = asdict(screen_times(screens, answer, second))
    return {"showing": item["showing"], "answer": answer, "self_grade": second} | {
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
    held = None  # the item the page got to show after the one on show
    while True:
        assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
        sent.append(response.text + json.dumps(dict(response.headers)))
        step = response.json()
        assert set(step) == {"done", "item", "next", "last", "previous"}
        if step["done"]:
            break
        item = step["item"]
        assert held is None or item == held  # the item held is the one shown next
        held = step["next"]
        assert step["last"] == (held is None)  # never left to the answer here: fillers abound
        # a quiz plan item's shape and the opaque id of the showing
        assert set(item) == {"showing", "word", "follow_up"}
        assert set(item["follow_up"]) == {"screens", "meaning", "dictionary_meaning"}
        if items:  # the item before it, with its two taps, to change them
            before = step["previous"]
            assert before["item"] == list(items.values())[-1]
            revealed = "reveal" in before["item"]["follow_up"]["screens"]
            expected = {"answer": "known", "self_grade": "known" if revealed else None}
            assert before["responses"] == expected
        items[item["showing"]] = item
        body = posted_answer(item, *GOOD)
        response = client.post("/reader/word-block/answer", json=body)
        again = client.post("/reader/word-block/answer", json=body)  # sent twice: taken once
        assert again.status_code == 200 and again.json() == response.json()
    assert step == {"done": True, "item": None, "next": None, "last": False, "previous": None}
    for text in sent:
        assert not MARKERS.search(text), MARKERS.search(text)
    shown = {event["showing"]: event for event in logged(blocks, "item_shown")[-len(items) :]}
    assert set(shown) == set(items)  # an item answered twice was shown, and logged, once
    answers = logged(blocks, "card_answer") + logged(blocks, "probe_answer")
    assert Counter(event["showing"] in items for event in answers)[True] == len(items)
    kinds = Counter(event["item"] for event in shown.values())
    assert kinds["probe"] == 36 and kinds["card"] > 24
    # but for the word, its meaning and the opaque id, there are two JSONs: an item with a
    # reveal and one without, whatever the item is (a new card, a card that is a probe, ...)
    bare = Counter()
    for showing, item in items.items():
        if shown[showing]["item"] == "extra":  # the block's last, after its last card
            continue
        word = blocks.state.words[shown[showing]["word"]]
        assert item["word"] == blocks.spelling(word.word)  # the page gets the spelling
        text = json.dumps(item, ensure_ascii=False).replace(showing, "ID")
        text = text.replace(json.dumps(word.gloss, ensure_ascii=False), '"MEANING"')
        bare[text.replace(item["word"], "WORD")] += 1
        reveals = shown[showing]["with_reveal"]
        assert reveals == (shown[showing]["item"] == "card")
        assert item["follow_up"]["screens"] == (list(WITH_REVEAL) if reveals else ["answer"])
        assert item["follow_up"]["meaning"] == (word.gloss if reveals else None)
    assert len(bare) == 2
    assert {(e["reason"], e["probe"]) for e in shown.values() if e["item"] == "card"} == {
        ("new", True),
        ("probe", True),
    }
    unknown = posted_answer({**item, "showing": "0" * 32}, *GOOD)
    assert client.post("/reader/word-block/answer", json=unknown).status_code == 404
    assert client.post("/reader/word-block/answer", json={"showing": "x"}).status_code == 422
    assert client.post("/reader/word-block/later", json={"showing": "x"}).status_code == 404
    # the block's refusals are kept on record, with the request (a malformed one is refused
    # before it reaches the block: the server's console says why)
    refused = [json.loads(line) for line in blocks.log.with_name(REFUSED_FILE).open()]
    assert [(r["action"], r["reason"]) for r in refused] == [
        ("answer", "Nothing is on show"),
        ("later", "Nothing is on show"),
    ]
    assert refused[0]["request"]["showing"] == "0" * 32
    assert refused[0]["received"] == blocks.now().isoformat()  # the service's own clock


def test_only_a_request_refused_before_anything_is_written_is_a_refusal(blocks, app):
    """An answer the block's checks refuse is a refusal (422, on record); a ValueError once
    the answer is written is the server's fault (500), and no refusal: the answer was saved."""
    client = TestClient(app, raise_server_exceptions=False)
    step = client.get(f"/reader/books/{BOOK}/chapters/0/word-block").json()
    held = posted_answer(step["next"], *GOOD)
    assert client.post("/reader/word-block/answer", json=held).status_code == 422
    assert len(blocks.log.with_name(REFUSED_FILE).read_text().splitlines()) == 1

    def broken(block, now):
        raise ValueError("a fault after the answer line")

    blocks.after_answer = broken
    answered = posted_answer(step["item"], *GOOD)
    assert client.post("/reader/word-block/answer", json=answered).status_code == 500
    answers = [event for event in read_events(blocks.log) if event["kind"].endswith("_answer")]
    assert [event["showing"] for event in answers] == [step["item"]["showing"]]
    assert len(blocks.log.with_name(REFUSED_FILE).read_text().splitlines()) == 1


def bare_item(item: dict, gloss: str) -> str:
    """An item's JSON without what any item has of its own: the id, the word, the meaning."""
    text = json.dumps(item, ensure_ascii=False).replace(item["showing"], "ID")
    text = text.replace(json.dumps(gloss, ensure_ascii=False), '"MEANING"')
    return text.replace(json.dumps(item["word"], ensure_ascii=False), '"WORD"')


# What must never reach the page: the lane, the first-card kind, the bucket or the pool of a word,
# and what kind of item it is.
HIDDEN = re.compile(
    r"lane|bucket|probe|extra|card|timing|lead|first.card|pre.?teach|after|verif|pool|in.text|out.of.text|"
    r"yardstick|spacer|\"[A-E]\"",
    re.IGNORECASE,
)


def test_every_item_is_one_of_two_shapes_and_never_says_what_kind_it_is(blocks, app):
    client = TestClient(app)
    step, (keep,) = block_with_cards_of(blocks, 1, lambda keep: make_probes_due(blocks, 8, keep))
    url = f"/reader/books/{BOOK}/chapters/0/word-block"
    sent = {}  # showing -> the item as the page got it

    def answer(item: dict, answer: str, self_grade: str) -> dict:
        sent[item["showing"]] = item
        body = posted_answer(item, answer, self_grade)
        reply = client.post("/reader/word-block/answer", json=body)
        assert reply.status_code == 200
        return reply.json()["item"]

    first = client.get(url).json()["item"]
    front = blocks.spelling(keep)  # what the card shows of the word
    assert first == step.to_dict()["item"] and first["word"] == front
    gloss = blocks.state.words[keep].gloss
    assert first["follow_up"] == {
        "screens": ["answer", "reveal"],
        "meaning": gloss,
        "dictionary_meaning": None,  # the meaning shown is the dictionary's already
    }
    item = answer(first, *AGAIN)
    # the clock stands still, so the failed card is not due: probe items fill the wait, then
    # extra items, until an extra item was seen with and without a reveal
    kinds = Counter()
    while len(kinds) < 3 or min(kinds.values()) < 4:
        assert item["word"] != front
        showing = blocks.state.showings[item["showing"]]
        kinds[showing.item, item["follow_up"]["meaning"] is not None] += 1
        item = answer(item, *FAMILIAR)
    assert set(kinds) == {("probe", False), ("extra", True), ("extra", False)}
    assert kinds["probe", False] == 8
    blocks.now.tick(seconds=40)
    item = answer(item, *FAMILIAR)  # the card is due: decided after the filler on show
    assert item["word"] != front
    item = answer(item, *FAMILIAR)
    # the same card again: the same item as its first showing, but for the id
    assert item["word"] == front and item["follow_up"] == first["follow_up"]
    assert bare_item(item, gloss) == bare_item(first, gloss)
    # known: due after the reading; the filler decided while it was on show is the last
    item = answer(item, *GOOD)
    assert blocks.state.showings[item["showing"]].item == "extra"
    assert answer(item, *FAMILIAR) is None

    shapes = {}  # has a reveal -> the bare JSONs sent for such items
    for showing, item in sent.items():
        assert set(item) == {"showing", "word", "follow_up"}
        assert set(item["follow_up"]) == {"screens", "meaning", "dictionary_meaning"}
        assert blocks.state.showings[showing].with_reveal == (
            item["follow_up"]["meaning"] is not None
        )
        gloss = item["follow_up"]["meaning"]
        shapes.setdefault(gloss is not None, set()).add(bare_item(item, gloss))
        assert not HIDDEN.search(json.dumps(item, ensure_ascii=False))
    # a card (new or repeated) and an extra item with a reveal are the same JSON; a probe item
    # and an extra item without one are the same JSON
    assert len(shapes[True]) == len(shapes[False]) == 1 and shapes[True] != shapes[False]
    lines = logged(blocks, "item_shown")
    assert {line["answer_scale"] for line in lines} == {FOUR_BUTTONS}
    assert not any("format" in line for line in lines)


def test_a_card_looks_the_same_whatever_its_lane_its_timing_arm_and_its_showing(blocks):
    step = blocks.start(BOOK, 0)
    policy = first_time_then_good(AGAIN)
    shapes = set()  # the bare JSONs sent for cards
    arms = {True: set(), False: set()}  # a first showing or not -> (lane, first-card kind) shown so
    while not step.done:
        item = step.to_dict()["item"]
        showing = blocks.state.showings[item["showing"]]
        if showing.item == "card":
            word = blocks.state.words[showing.word]
            shapes.add(bare_item(item, word.gloss))
            arms[word.memory is None].add((word.lane, word.first_card))
            assert not HIDDEN.search(json.dumps(item, ensure_ascii=False))
        blocks.now.tick(seconds=5)
        step = give(blocks, step, *policy(showing.word))
    # every lane with cards, pre-taught and not, first showing and later ones: one JSON
    expected = {("A", None), ("B", "after"), ("C", "after"), ("B", "lead")}
    assert expected <= arms[True] == arms[False]
    assert len(shapes) == 1


def test_the_page_posts_both_taps_of_a_repeated_card_and_a_correction_of_them(blocks, app):
    client = TestClient(app)
    step, (keep,) = block_with_cards_of(blocks, 1)
    url = f"/reader/books/{BOOK}/chapters/0/word-block"
    item = client.get(url).json()["item"]
    cards_before = len(logged(blocks, "card_answer"))
    reply = client.post("/reader/word-block/answer", json=posted_answer(item, *AGAIN))
    while reply.json()["item"]["word"] != blocks.spelling(keep):
        blocks.now.tick(seconds=20)
        body = posted_answer(reply.json()["item"], *FAMILIAR)
        reply = client.post("/reader/word-block/answer", json=body)
    again = reply.json()["item"]
    assert again["follow_up"] == item["follow_up"]
    body = posted_answer(again, *GOOD)
    assert (body["answer"], body["self_grade"]) == GOOD and set(body) == {
        "showing",
        "answer",
        "self_grade",
        "screen_times",
    }
    wrong_bodies = [
        {"answer": "know"},  # a button of the old scale
        {"answer": None},
        {"self_grade": "match"},
        {"self_grade": None},  # the item has a reveal
        {"screen_times": asdict(screen_times(("answer",), "known", None))},
    ]
    for wrong in wrong_bodies:
        refused = client.post("/reader/word-block/answer", json=body | wrong)
        assert refused.status_code == 422
    assert len(logged(blocks, "card_answer")) == cards_before + 1
    blocks.now.tick(seconds=20)
    after = client.post("/reader/word-block/answer", json=body)
    assert (
        after.status_code == 200
        and after.json() == client.post("/reader/word-block/answer", json=body).json()
    )
    assert after.json()["last"] and after.json()["next"] is None  # one filler, then the end
    filler = posted_answer(after.json()["item"], *FAMILIAR)
    done = {"done": True, "item": None, "next": None, "last": False, "previous": None}
    assert client.post("/reader/word-block/answer", json=filler).json() == done
    card = logged(blocks, "card_answer")[-1]
    assert (card["answer"], card["self_grade"], card["grade"]) == ("known", "known", "GOOD")
    correction = {"showing": again["showing"], "field": "answer", "new": "guess"}
    correction |= {"number": 1765962009000, "time": CORRECTED_AT}
    for _ in range(2):
        response = client.post("/reader/word-block/correction", json=correction)
        assert response.status_code == 200 and response.json() == done  # the block is over
    (line,) = logged(blocks, "answer_correction")
    assert (line["old"], line["new"], line["grade"]) == ("known", "guess", "HARD")
    wrong_corrections = [
        {"field": "recalled", "new": "knew"},
        {"new": "know"},
        {"field": "self_grade", "new": "guess"},
    ]
    for wrong in wrong_corrections:
        refused = client.post(
            "/reader/word-block/correction", json=correction | wrong | {"number": 2}
        )
        assert refused.status_code == 422
    assert len(logged(blocks, "answer_correction")) == 1


def test_the_page_posts_a_correction_of_the_item_answered_last(blocks, app):
    client = TestClient(app)
    first = client.get(f"/reader/books/{BOOK}/chapters/0/word-block").json()["item"]
    step = client.post("/reader/word-block/answer", json=posted_answer(first, *GOOD))
    correction = {"showing": first["showing"], "field": "self_grade", "new": "unknown"}
    correction |= {"number": 1765962009000, "time": CORRECTED_AT}
    for _ in range(2):  # sent twice: taken once
        response = client.post("/reader/word-block/correction", json=correction)
        # the reply is the step as it stands: the same items, the corrected taps before them
        assert response.status_code == 200
        assert (response.json()["item"], response.json()["next"]) == (
            step.json()["item"],
            step.json()["next"],
        )
        assert response.json()["previous"]["responses"] == {
            "answer": "known",
            "self_grade": "unknown",
        }
        assert response.headers["cache-control"] == "no-store"
        assert not MARKERS.search(response.text)
    (line,) = logged(blocks, "answer_correction")
    assert (line["old"], line["new"], line["grade"]) == ("known", "unknown", "AGAIN")
    # a reload shows the same item, and the item before it with the corrected taps
    reloaded = client.get(f"/reader/books/{BOOK}/chapters/0/word-block").json()
    assert reloaded["item"] == step.json()["item"]
    assert reloaded["previous"]["responses"] == {"answer": "known", "self_grade": "unknown"}
    refused = {**correction, "number": 2, "new": "match"}
    assert client.post("/reader/word-block/correction", json=refused).status_code == 422
    missing = {**correction, "showing": "0" * 32}
    assert client.post("/reader/word-block/correction", json=missing).status_code == 404
    assert client.post("/reader/word-block/correction", json={}).status_code == 422
    assert len(logged(blocks, "answer_correction")) == 1


def flag_body(item: dict, number: int, **changes) -> dict:
    body = {"showing": item["showing"], "flagged": True, "note": None, "number": number}
    return body | {"time": CORRECTED_AT} | changes


def test_the_page_flags_an_item_on_show_and_the_one_before_and_a_flag_is_a_note_only(blocks, app):
    client = TestClient(app)
    first = client.get(f"/reader/books/{BOOK}/chapters/0/word-block").json()["item"]
    memories = {word: tracked.memory for word, tracked in blocks.state.words.items()}
    observations = app.state.settings.observations
    response = client.post("/reader/word-block/flag", json=flag_body(first, 1))
    assert response.status_code == 200 and response.json() == {"recorded": True}
    assert response.headers["cache-control"] == "no-store"
    client.post("/reader/word-block/flag", json=flag_body(first, 1))  # sent twice: logged once
    (line,) = logged(blocks, "item_flag")
    flagged_word = blocks.state.showings[first["showing"]].word
    assert first["word"] == blocks.spelling(flagged_word)
    assert (line["showing"], line["word"], line["flagged"], line["note"]) == (
        first["showing"],
        flagged_word,
        True,
        None,
    )
    assert (line["number"], line["flagged_at"], line["flag"]) == (
        1,
        CORRECTED_AT,
        f"{first['showing']}-flag-1",
    )
    # a note, then the flag taken back: each is a line of its own
    client.post("/reader/word-block/flag", json=flag_body(first, 2, note="two meanings"))
    client.post("/reader/word-block/flag", json=flag_body(first, 3, flagged=False))
    lines = logged(blocks, "item_flag")
    assert [(e["flagged"], e["note"]) for e in lines] == [
        (True, None),
        (True, "two meanings"),
        (False, None),
    ]
    # nothing but the log changed: no card, no schedule, no evidence from the flags
    assert {w: t.memory for w, t in blocks.state.words.items()} == memories
    assert not observations.exists()
    # the item before the one on show can be flagged too
    second = client.post("/reader/word-block/answer", json=posted_answer(first, *GOOD))
    assert second.json()["previous"]["item"]["showing"] == first["showing"]
    assert client.post("/reader/word-block/flag", json=flag_body(first, 4)).status_code == 200
    assert len(logged(blocks, "item_flag")) == 4


def test_a_flag_is_refused_when_it_cannot_be_taken(blocks, app):
    client = TestClient(app)
    item = client.get(f"/reader/books/{BOOK}/chapters/0/word-block").json()["item"]
    long_note = flag_body(item, 1, note="x" * 201)
    assert client.post("/reader/word-block/flag", json=long_note).status_code == 422
    kept = client.post("/reader/word-block/flag", json=flag_body(item, 1, note="x" * 200))
    assert kept.status_code == 200
    assert (
        client.post("/reader/word-block/flag", json=flag_body(item, 2, time="today")).status_code
        == 422
    )
    unzoned = flag_body(item, 2, time="2026-12-17T18:00:09")
    assert client.post("/reader/word-block/flag", json=unzoned).status_code == 422
    assert (
        client.post("/reader/word-block/flag", json=flag_body(item, 2, flagged="x")).status_code
        == 422
    )
    assert client.post("/reader/word-block/flag", json={}).status_code == 422
    unknown = {**flag_body(item, 3), "showing": "0" * 32}
    assert client.post("/reader/word-block/flag", json=unknown).status_code == 404
    assert len(logged(blocks, "item_flag")) == 1


def test_a_log_with_flags_loads_again_and_flags_change_no_state(blocks, app):
    client = TestClient(app)
    first = client.get(f"/reader/books/{BOOK}/chapters/0/word-block").json()["item"]
    client.post("/reader/word-block/flag", json=flag_body(first, 1, note="odd"))
    reply = client.post("/reader/word-block/answer", json=posted_answer(first, *GOOD)).json()
    client.post("/reader/word-block/flag", json=flag_body(reply["item"], 1))
    client.post("/reader/word-block/flag", json=flag_body(first, 2, flagged=False))
    rebuilt = LaneState.from_log(blocks.log)
    assert comparable(rebuilt) == comparable(blocks.state)
    assert rebuilt.flag_keys == blocks.state.flag_keys and len(rebuilt.flag_keys) == 3
    # a rebuilt server takes a flag sent again as taken
    blocks.loaded = rebuilt
    client.post("/reader/word-block/flag", json=flag_body(first, 2, flagged=False))
    assert len(logged(blocks, "item_flag")) == 3
    # the lead-time look's reader of the log takes the file too
    check_log(read_events(blocks.log))


def test_the_page_keeps_what_it_sends_under_the_keys_of_its_reader(app):
    """The real reader and the dev view keep their own outboxes (`reader_mode.stateKey`), so an
    answer of one is never posted to the other's word blocks. How the outbox is sent is tested
    in tests/js (test_word_block_page.py)."""
    script = TestClient(app).get("/static/word_block.js").text
    for name in ("word-block-outbox", "word-block-flags"):
        assert f'stateKey("{name}")' in script
    assert "localStorage" not in script


def test_a_stopped_block_is_not_asked_for_again(app):
    """After a section the reader asks for one more block only when the one before showed
    items and came to its end; a block stopped by a fault (`ended` false in the flow) is not
    asked for again, or the same block would come back at once."""
    script = TestClient(app).get("/static/reader.js").text
    assert "if (ended && askAgain) wordBlock(false); else go();" in script
    assert "if (shown" not in script


def test_the_flag_is_part_of_the_card_on_every_page_that_shows_it(app):
    client = TestClient(app)
    for page in ("/quiz", "/quiz/validation", "/reader", "/dev/reader"):
        html = client.get(page).text
        stage = html[html.index('<div class="stage">') :]
        assert stage.index('id="flag"') < stage.index('id="answer-row"'), page
        assert stage.index('id="flag-note"') < stage.index('id="answer-row"'), page
        assert "data-flag" not in html and "offers_flag" not in html
    screens = client.get("/static/quiz_screens.js").text
    assert "export function showFlag(entry, changed)" in screens
    assert 'element("flag")' not in client.get("/static/quiz.js").text
    for script in ("word_block.js", "quiz.js"):
        assert "showFlag" in client.get(f"/static/{script}").text


def test_the_dictionary_sections_are_in_the_card_and_nowhere_else(app):
    client = TestClient(app)
    for page in ("/quiz", "/quiz/validation", "/reader", "/dev/reader"):
        html = client.get(page).text
        start = html.index('<div class="stage">')
        end = html.index(">Next</button>", start)
        card = html[start:end]
        assert card.index('id="meaning"') < card.index('id="dictionary"'), page
        assert card.index('id="dictionary"') < card.index('id="answer-row"'), page
        for section, title in (("definitions", "Definitions"), ("examples", "Examples")):
            assert f'<details id="{section}"' in card and f"<summary>{title}</summary>" in card
        assert re.search(r'<div id="dictionary"[^>]* hidden>', card), page  # shut until the meaning
        assert '<details id="definitions" class="dictionary-section" open' not in card
        chrome = html[:start] + html[end:]
        assert 'id="dictionary"' not in chrome and "<details id=" not in chrome, page
    screens = client.get("/static/quiz_screens.js").text
    assert "export function showDictionary(item, opened)" in screens
    for script in ("word_block.js", "quiz.js"):
        assert (
            "showDictionary(item, (action) => timeline.act(action))"
            in client.get(f"/static/{script}").text
        )


def test_the_quiz_page_and_the_reader_share_the_item_screens(app):
    client = TestClient(app)

    def item_screens(page: str) -> str:
        html = client.get(page).text
        start = html.index('<div class="stage">')
        end = html.index(">Next</button>", start) + len(">Next</button>")
        return html[start:end]

    quiz = item_screens("/quiz")
    assert quiz == item_screens("/reader")
    assert quiz == item_screens("/dev/reader")
    # the way out is never next to the answers: the quiz's is at the top of the session, the
    # word block's in the reader's menu
    html = client.get("/quiz").text
    session = html.index('id="session"')
    stage = html.index('<div class="stage">')
    assert session < html.index('id="back"') < html.index('id="finish-early"') < stage
    assert 'id="back"' not in quiz  # nothing under the answers comes and goes
    for page in ("/reader", "/dev/reader"):
        html = client.get(page).text
        menu = html.split('<dialog id="reader-menu"')[1].split("</dialog>")[0]
        assert '<button type="button" id="stop-cards" class="choice study-now" hidden>' in menu
        # the section quiz's way out is in the menu too, not beside its Next button
        assert '<button type="button" id="stop-quiz" class="choice study-now" hidden>' in menu
        assert 'id="quiz-later"' not in html
        # so is the way back to the last answer: shown by the menu while a block can use it
        assert (
            '<button type="button" id="change-last-answer" class="choice study-now" hidden>' in menu
        )
        assert 'id="back"' not in html
    for element_id in (
        "word",
        "prompt",
        "meaning",
        "flag",
        "flag-note",
        "answer-row",
        "second-row",
        "next",
    ):
        assert f'id="{element_id}"' in quiz  # what static/quiz_screens.js drives
    # screen 1: the four answers, left to right; screen 2: the two second taps on the same
    # columns, in the same place (both rows and Next are in the one pinned block, shown one at
    # a time)
    assert re.findall(r'data-answer="(\w+)">([^<]+)<', quiz) == [
        ("unknown", "Unknown"),
        ("familiar", "Familiar"),
        ("guess", "Guess"),
        ("known", "Known"),
    ]
    # the second taps are named by the first answer, by the script, from the table on the row
    assert re.findall(r'data-second="(\w+)">([^<]*)<', quiz) == [("unknown", ""), ("known", "")]
    (labels,) = re.findall(r"id=\"second-row\"[^>]*data-labels='([^']+)'", quiz)
    assert json.loads(unescape(labels)) == {
        "unknown": {"unknown": "New", "known": "Recognise"},
        "familiar": {"unknown": "New", "known": "Recognise"},
        "guess": {"unknown": "Wrong", "known": "Right"},
        "known": {"unknown": "Wrong", "known": "Right"},
    }
    pinned = quiz[quiz.index('<div class="pinned">') :]
    assert (
        pinned.index('id="answer-row"')
        < pinned.index('id="second-row"')
        < pinned.index('id="next"')
    )
    for row in ("answer-row", "second-row", "next"):
        (tag,) = re.findall(rf'<[^>]*id="{row}"[^>]*>', quiz)
        assert " hidden" in tag  # each is shown by the screen that uses it
    # the old formats are gone from the markup and from the script
    gone = ("item-label", "show-answer", "recall-row", "grade-row", "data-recalled", "data-grade")
    assert not [name for name in gone if name in quiz]
    screens = client.get("/static/quiz_screens.js").text
    # a new item's first screen ignores taps for a while; the second screen takes them at once
    assert "export const NEW_ITEM_GUARD_MS = 600;" in screens and "SECOND_TAP_GUARD" not in screens
    assert "pressStartedAt < shownAt" in screens
    assert "SCREENS = { answer, reveal };" in screens
    # Unknown under Unknown, Known under the other three answers
    style = client.get("/static/style.css").text
    assert "#second-row { grid-auto-flow: row; grid-template-columns: repeat(4, " in style
    assert "#second-row .known { grid-column: span 3; }" in style
    for name in ("show_answer", "recall", "selfGrade", "self_grade:", '"know"'):
        assert name not in screens


def test_the_dev_view_has_blocks_and_a_log_of_its_own_and_gives_no_evidence(app, lexicon):
    dev = app.state.dev_word_blocks
    dev.candidates = FakeCandidates(lexicon)
    dev.now = Clock()
    client = TestClient(app)
    first = client.get(f"/dev/reader/books/{BOOK}/chapters/0/word-block").json()
    body = posted_answer(first["item"], *GOOD)
    step = client.post("/dev/reader/word-block/answer", json=body).json()
    assert step["previous"]["item"] == first["item"]
    dev.correct(first["item"]["showing"], "self_grade", "unknown", 1, CORRECTED_AT)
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
        return policy.setdefault(word, (GOOD, AGAIN, HARD, FAMILIAR)[len(policy) % 4])

    without_extra_items(blocks)  # cards and probes only
    run_block(blocks, blocks.start(BOOK, 0), mixed)
    blocks.now.tick(days=7, minutes=1)
    read_page(blocks, 1, [blocks.spelling(words_of(blocks, "C", chapter=0)[0]), "끝"])
    run_block(blocks, blocks.start(BOOK, 1), mixed)
    kinds = Counter(event["kind"] for event in read_events(blocks.log))
    assert kinds["probe_answer"] and kinds["reading_review"] and kinds["assignment"] == 3

    settings = app.state.settings
    log = read_log(settings.observations)  # the observation log still parses, line by line
    every_card = logged(blocks, "card_answer")
    # the first showing of a word's card is evidence; its later showings are not
    cards = [card for card in every_card if card["memory_before"] is None]
    repeats = [card for card in every_card if card["memory_before"] is not None]
    assert repeats and len(cards) + len(repeats) == len(every_card)
    assert {card["observation"] for card in repeats} == {None}
    assert len({card["word"] for card in cards}) == len(cards)
    assert {card["grade"] for card in cards} == {"GOOD", "HARD", "AGAIN"}
    assert [o.id for o in log.observations] == [card["observation"] for card in cards]
    for observation, card in zip(log.observations, cards, strict=True):
        assert observation.kind == "vocabulary_answer" and observation.purpose == "general"
        assert (observation.distinct_word, observation.answer) == (card["word"], card["answer"])
        assert observation.word == blocks.spelling(card["word"])  # the spelling that was shown
        assert observation.answer_scale == FOUR_BUTTONS
        assert observation.follow_up.self_grade == card["self_grade"]
        assert observation.follow_up.path == "self_test" and observation.is_real_word
        assert observation.follow_up.reveal_protocol is None
        screens = [screen.screen for screen in observation.screen_times.screens]
        assert screens == ["answer", "reveal"]
        assert observation.source.startswith("word-block/") and observation.response_ms == 1500
        assert "lane" not in json.dumps(observation.to_dict())
    assert len(read_reading_events(blocks.reading_log.path)) == 2  # the page shown and turned

    # the same evidence as any quiz answer; nothing else of the experiment is an occasion
    learner = app.state.reader.learner()  # the app's fit, on the logs the experiment wrote
    assert learner is not None and learner.quiz_count == len(cards)
    index = learner.source.lexicon.words
    quiz = [o for o in occasions([], log.observations, index) if o.channel == QUIZ]
    assert len(quiz) == len(cards)
    carded = {card["word"] for card in every_card}
    probed_only = {e["word"] for e in logged(blocks, "probe_answer")} - carded
    with_evidence = set(learner.rows)  # the fit books a card under the distinct word it names
    assert carded & with_evidence
    assert probed_only and not probed_only & with_evidence


def test_intervals_in_the_app_are_the_models_own(blocks):
    run_block(blocks, blocks.start(BOOK, 0), lambda word: AGAIN)
    intervals = [a["memory_after"]["interval_days"] for a in logged(blocks, "card_answer")]
    assert max(intervals) * 86400 < 60 and min(intervals) > 0
    assert blocks.settings.desired_retention == 0.80 and STABILITY_MAX == 36500.0


# ---- real candidates ---------------------------------------------------------------------


def test_candidates_come_from_the_section_text_and_from_words_not_in_the_book(
    tmp_path, lexicon_path, lexicon, learner_args
):
    private = current_format_repo(tmp_path / "external")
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
    record = {"level": "at level", "lost_facts": 0, "quiz": []}
    records = [
        {**record, "id": "ch00-s00-x", "title": "장 (1/2)", "paragraphs": [text], "plan": plan},
        {**record, "id": "ch00-s01-x", "title": "장 (2/2)", "paragraphs": ["나무가 학교에 있다."]},
    ]
    run = tmp_path / "run"
    run.mkdir()
    (run / "sections.jsonl").write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    path = write_book(private / "books", "story", run, records)
    dictionary = private / "glosses" / "krdict_glosses.csv"
    dictionary.parent.mkdir()
    rows = ["학교,명사,0,1,초급,school,,1", "친구,명사,0,1,초급,friend,,2"]
    rows += ["가운,명사,0,1,초급,gown,,3", "만나다,동사,0,1,초급,meet,,4"]
    rows += ["읽다,동사,0,1,초급,read,,5", "입다,동사,0,1,초급,wear,,6"]
    header = "lemma,pos,homonym,sense,level,equivalent,definition,krdict_id\n"
    dictionary.write_text(header + "\n".join(rows) + "\n", encoding="utf-8")
    write_headwords(tmp_path)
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
    assert not candidates.has_record(path, 0)
    record_as_code_reads_it(app.state.reader, BOOK)  # a section offers words once it has one
    assert candidates.has_record(path, 0)

    index = app.state.reader.lexicon(revision(settings.lexicon)).words

    def identity(spelling: str) -> str:
        """The distinct word of a spelling the test's dictionary has (one word each)."""
        (word,) = index.words(spelling)
        return word.identity

    school, friend, meet, wear, read = map(identity, ("학교", "친구", "만나다", "입다", "읽다"))
    assert school == "krdict:1"  # named by the dictionary's own id of its entry
    found, excluded = candidates.in_text(path, 0, tracked={read})
    by_word = {candidate.word: candidate for candidate in found}
    spellings = {index.headword(word) for word in by_word}
    assert {school, friend, meet, wear} <= set(by_word)
    assert "민지" not in spellings  # a name
    assert "가운" not in spellings  # shown with an English gloss
    assert "읽다" not in spellings and read not in by_word  # tracked already
    assert "책" not in spellings  # no dictionary meaning in the test's dictionary
    assert excluded["already_tracked"] == 1 and excluded["shown_with_english_gloss"] == 1
    assert excluded["no_dictionary_meaning"] >= 1
    assert by_word[friend].plan_group == "kept" and by_word[school].plan_group is None
    assert by_word[school].gloss == "school"
    assert by_word[school].frequency_rank == candidates.frequency_rank("학교")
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
                first_baseline.setdefault(word["word"], word["baseline"])
        in_chapter, _ = candidates.in_text(path, chapter, tracked=set())
        for candidate in in_chapter:
            assert candidate.tap_chance == pytest.approx(1 - first_baseline[candidate.word])
            compared += 1
    assert compared > len(found)  # more than the first section's

    # a section assigned with a lead leaves out the words of the sections read before it: the
    # next meeting of a word is then in its own section
    next_now, _ = candidates.in_text(path, 1, tracked=set(), sections_before=0)
    next_later, left_out = candidates.in_text(path, 1, tracked=set(), sections_before=1)
    assert school in {candidate.word for candidate in next_now}
    assert school not in {candidate.word for candidate in next_later}
    assert left_out["occurs_in_a_section_read_before"] >= 1
    assert "occurs_in_a_section_read_before" not in candidates.in_text(path, 1, set())[1]

    outside = candidates.out_of_text(path, tracked=set())
    assert [candidate.word for candidate in outside] == [spelled("하늘")]  # in no dictionary
    assert outside[0].gloss == "sky" and 0.0 <= outside[0].tap_chance <= 1.0
    assert {"바다", "나무", "학교"} <= candidates.book_lemmas(path)

    # where a word is first read in a section, in eojeol as the reader pages the section
    wanted = {school, friend, read, identity("가운"), spelled("하늘")}
    positions = candidates.first_occurrences(path, 0, wanted)
    assert set(positions) == {school, friend, read}  # not the glossed word, not an absent one
    assert positions[friend] == positions[school] + 1  # its first use, not the second
    title, body = app.state.reader.chapters(path)[0]
    assert positions[read] == page_group_count(body, title) - 1  # the section's last eojeol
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


class FixedLearner:
    """A learner model that reads every word with the chance `no_tap`."""

    def __init__(self, fingerprint: str, no_tap: float) -> None:
        self.fingerprint, self.no_tap = fingerprint, no_tap

    def words_of_spellings(self, pairs):
        return [spelled(word) for word, _ in pairs]

    def reading(self, words, _context, _book):
        if self.no_tap is None:
            raise OSError("the model could not be read")
        return [self.no_tap] * len(words)


class ReaderOfOneModel:
    """The parts of the reader the candidate list asks: the learner at hand, the sections."""

    def __init__(self, cache_dir: Path, learner: FixedLearner) -> None:
        self.settings = AppSettings(cache_dir=cache_dir)
        self.learner = learner
        self.sections = 2

    def learner_at_hand(self):
        return self.learner

    def chapters(self, book_path):
        return [("title", "body")] * self.sections


def test_the_list_of_words_outside_the_book_is_rebuilt_in_the_background(tmp_path):
    bank = QuizBank([Item("하늘", "NOUN", 700, "sky"), Item("바다", "NOUN", 900, "sea")], [])
    reader = ReaderOfOneModel(tmp_path, FixedLearner("first fit", 0.75))
    candidates = WordCandidates(reader, lambda: bank)
    in_book: set[str] = set()  # the lemmas the book uses
    candidates.book_lemmas = lambda book_path: set(in_book)
    builds = []  # the background builds started, run when the test says
    candidates.in_background = builds.append
    book, other_book = tmp_path / "book" / "book.md", tmp_path / "other" / "book.md"
    sky, sea = spelled("하늘"), spelled("바다")
    # the first list of a book is built at once, and waited for
    first = candidates.out_of_text_at_hand(book, tracked={sea})
    assert [(c.word, c.tap_chance) for c in first] == [(sky, 0.25)] and not builds
    # a new fit: the list made before is served while the new one is built
    reader.learner = FixedLearner("second fit", 0.5)
    served = candidates.out_of_text_at_hand(book, tracked=())
    assert [c.tap_chance for c in served] == [0.25, 0.25] and len(builds) == 1
    assert candidates.out_of_text_at_hand(book, tracked=()) == served  # one build at a time
    assert len(builds) == 1
    builds.pop()()
    assert candidates.rebuilding is None
    assert [c.tap_chance for c in candidates.out_of_text_at_hand(book, ())] == [0.5, 0.5]
    # a new section that uses one of the words: the old list is served without it
    reader.sections = 3
    in_book.add("바다")  # the book's analysis gives lemmas: spellings
    reader.learner = FixedLearner("second fit", 0.4)
    assert [c.word for c in candidates.out_of_text_at_hand(book, ())] == [sky]
    # the list for an assignment is always the current one: it is built now
    assert [c.tap_chance for c in candidates.out_of_text(book, ())] == [pytest.approx(0.6)]
    builds.pop()()  # the background build finds the list current
    # a build that fails is raised at the next draw, and the one after tries again
    reader.learner = FixedLearner("broken fit", None)
    assert len(candidates.out_of_text_at_hand(book, ())) == 1
    builds.pop()()
    with pytest.raises(RuntimeError, match="background build") as raised:
        candidates.out_of_text_at_hand(book, ())
    assert isinstance(raised.value.__cause__, OSError)
    assert len(candidates.out_of_text_at_hand(book, ())) == 1 and len(builds) == 1
    builds.clear()
    # another book has no list to stand in: it is built now
    reader.learner = FixedLearner("second fit", 0.9)
    assert [c.tap_chance for c in candidates.out_of_text_at_hand(other_book, ())] == [
        pytest.approx(0.1)
    ]


# ---- the dictionary sections: opening them is recorded and changes nothing else ------------


def opened_actions() -> tuple[dict, ...]:
    return (
        {"action": "definitions_opened", "at": "2026-12-17T18:00:00.700+09:00"},
        {"action": "examples_opened", "at": "2026-12-17T18:00:01.100+09:00"},
    )


def with_actions(times: ScreenTimes) -> ScreenTimes:
    """The timeline with both sections opened on its last screen."""
    last = replace(times.screens[-1], actions=tuple(ScreenAction(**a) for a in opened_actions()))
    return replace(times, screens=(*times.screens[:-1], last))


def run_one_card(tmp_path, lexicon_path, lexicon, opened: bool):
    """A fresh app; the first card on show answered Known then Known, with or without the
    sections opened. Returns the app's next item, its lane state and the answer's log line."""
    app = build_app(tmp_path, lexicon_path)
    blocks = fake_blocks(app, lexicon)
    step = TestClient(app).get(f"/reader/books/{BOOK}/chapters/0/word-block").json()
    item = step["item"]
    screens = tuple(item["follow_up"]["screens"])
    times = screen_times(screens, "known", "known" if len(screens) > 1 else None)
    body = asdict(with_actions(times) if opened else times)
    answered = TestClient(app).post(
        "/reader/word-block/answer",
        json={"showing": item["showing"], "answer": "known",
              "self_grade": "known" if len(screens) > 1 else None, "screen_times": body},
    )  # fmt: skip
    assert answered.status_code == 200, answered.text
    line = [e for e in read_events(blocks.log) if e["kind"].endswith("_answer")][-1]
    return answered.json()["item"], comparable(blocks.state), line


def test_opening_a_dictionary_section_is_recorded_and_changes_nothing_else(
    tmp_path, lexicon_path, lexicon
):
    plain = run_one_card(tmp_path / "plain", lexicon_path, lexicon, opened=False)
    opened = run_one_card(tmp_path / "opened", lexicon_path, lexicon, opened=True)
    assert plain[0]["word"] == opened[0]["word"]
    # the same schedule and card state (the ids of blocks and showings are drawn at random)
    words, assigned, awaited, _, _, reviews = plain[1]
    assert (words, assigned, awaited, reviews) == (
        opened[1][0],
        opened[1][1],
        opened[1][2],
        opened[1][5],
    )
    for line in (plain[2], opened[2]):
        assert [s["actions"] for s in line["screens"]][:-1] == [[]] * (len(line["screens"]) - 1)
    assert opened[2]["screens"][-1]["actions"] == list(opened_actions())
    assert plain[2]["screens"][-1]["actions"] == []
    # nothing but the recorded actions differs in what is logged of the answer (ids are random)
    random_ids = ("id", "showing", "observation", "block")
    stripped = [
        {
            **{key: value for key, value in line.items() if key not in random_ids},
            "screens": [{**s, "actions": []} for s in line["screens"]],
        }
        for line in (plain[2], opened[2])
    ]
    assert stripped[0] == stripped[1]
