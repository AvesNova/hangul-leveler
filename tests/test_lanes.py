"""The five-lane experiment's pure parts: grades, the scheduler wrapper and its fuzz, the
random assignment, reading reviews with their estimated times, and the block's next item."""

import math
from collections import Counter
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from leveler.lanes.assignment import BUCKETS, Candidate, bucket_quotas, draw_section
from leveler.lanes.block import card_waits, draw_next_item, waiting_items
from leveler.lanes.memory import card_grade, fuzz_delta, fuzzed_interval, review
from leveler.lanes.reading_reviews import (
    page_anchors,
    page_reading_reviews,
    section_reading_seconds,
)
from leveler.lanes.settings import IN_TEXT_LANES, OUT_OF_TEXT_LANES, LaneSettings
from leveler.lanes.state import ITEM_CARD, ITEM_PROBE, LaneState
from leveler.learner.reading_events import ReadingEvent
from leveler.learner.reading_evidence import page_views
from leveler.scheduling.fsrs7 import STABILITY_MAX, Grade, initial_state, interval_for_retention
from reading_snapshots import page_snapshot_fields

START = datetime(2026, 12, 17, 9, 0, tzinfo=UTC)
SETTINGS = LaneSettings()


# ---- grades and the scheduler ------------------------------------------------------------


def test_only_known_then_right_is_good_and_every_other_card_answer_is_again():
    assert card_grade("know", "match") == Grade.GOOD
    others = [
        ("know", "miss"),
        ("familiar", "recognized"),
        ("familiar", "unrecognized"),
        ("new", "recognized"),
        ("new", "unrecognized"),
    ]
    assert {card_grade(answer, grade) for answer, grade in others} == {Grade.AGAIN}


def test_the_first_review_creates_the_state_and_later_ones_use_the_real_elapsed_time():
    memory, elapsed = review(None, Grade.GOOD, START, 0.80, fuzz_draw=0.5)
    assert elapsed is None and memory.state == initial_state(Grade.GOOD)
    assert memory.interval_days == interval_for_retention(memory.state, 0.80)
    assert memory.due == START + timedelta(days=memory.fuzzed_interval_days)
    later = START + timedelta(hours=6)
    again, elapsed = review(memory, Grade.AGAIN, later, 0.80, fuzz_draw=0.5)
    assert elapsed == pytest.approx(0.25) and again.last_review == later


def test_intervals_are_those_of_the_model_with_no_minimum_and_no_maximum_of_our_own():
    failed, _ = review(None, Grade.AGAIN, START, 0.80, fuzz_draw=0.9)
    # After Again the model's interval is well under a minute, and it is used as it is.
    assert failed.interval_days * 86_400 < 60
    assert failed.fuzzed_interval_days == failed.interval_days
    assert failed.due == START + timedelta(days=failed.interval_days)
    memory, at = None, START
    for _ in range(12):  # always Good, each review when it falls due
        memory, _ = review(memory, Grade.GOOD, at, 0.80, fuzz_draw=0.5)
        at = memory.due
    assert 365 < memory.interval_days <= STABILITY_MAX
    assert memory.fuzzed_interval_days <= STABILITY_MAX


def test_fuzz_is_none_under_two_and_a_half_days_and_bounded_by_the_anki_rule_above():
    assert fuzz_delta(2.49) == 0.0
    assert fuzz_delta(2.5) == pytest.approx(1.0)
    assert fuzz_delta(7.0) == pytest.approx(1.0 + 0.15 * 4.5)
    assert fuzz_delta(20.0) == pytest.approx(1.0 + 0.15 * 4.5 + 0.10 * 13)
    assert fuzz_delta(100.0) == pytest.approx(1.0 + 0.15 * 4.5 + 0.10 * 13 + 0.05 * 80)
    for interval in (0.001, 1.0, 3.0, 10.0, 37.6, 400.0):
        delta = fuzz_delta(interval)
        assert fuzzed_interval(interval, 0.0) == pytest.approx(interval - delta)
        assert fuzzed_interval(interval, 0.5) == pytest.approx(interval)
        assert fuzzed_interval(interval, 0.999999) == pytest.approx(interval + delta, rel=1e-4)
    assert fuzzed_interval(STABILITY_MAX, 0.99) == STABILITY_MAX


def test_fuzz_moves_only_the_due_time_and_never_the_memory_state():
    early, _ = review(None, Grade.GOOD, START, 0.80, fuzz_draw=0.0)
    late, _ = review(None, Grade.GOOD, START, 0.80, fuzz_draw=0.99)
    assert early.state == late.state and early.interval_days == late.interval_days
    assert early.due < START + timedelta(days=early.interval_days) < late.due
    delta = fuzz_delta(early.interval_days)
    assert early.fuzzed_interval_days == pytest.approx(early.interval_days - delta)


# ---- assignment --------------------------------------------------------------------------


def candidates(count: int, prefix: str, low: float = 0.10, high: float = 0.70) -> list[Candidate]:
    """`count` candidates with ranks and tap chances spread evenly and independently."""
    return [
        Candidate(
            f"{prefix}{number}",
            "NOUN",
            100 + (2200 * number) // count,
            low + (high - low) * ((number * 7) % count) / (count - 1),
            f"meaning of {prefix}{number}",
        )
        for number in range(count)
    ]


def test_quotas_are_even_and_fall_back_on_the_buckets_that_have_spare_words():
    assert bucket_quotas(dict.fromkeys(BUCKETS, 10), 12) == dict.fromkeys(BUCKETS, 3)
    sizes = dict(zip(BUCKETS, (1, 10, 10, 0), strict=True))
    assert bucket_quotas(sizes, 12) == dict(zip(BUCKETS, (1, 6, 5, 0), strict=True))
    assert sum(bucket_quotas(dict.fromkeys(BUCKETS, 2), 12).values()) == 8


def test_a_section_gets_twenty_words_four_a_lane_balanced_over_the_buckets():
    draw = draw_section(candidates(60, "in"), candidates(400, "out"), SETTINGS, seed=7)
    assert draw.band == (0.10, 0.70) and len(draw.bands_tried) == 1
    assert Counter(word.lane for word in draw.words) == dict.fromkeys("ABCDE", 4)
    assert len({word.candidate.word for word in draw.words}) == 20
    for word in draw.words:
        in_text = word.candidate.word.startswith("in")
        assert word.lane in (IN_TEXT_LANES if in_text else OUT_OF_TEXT_LANES)
        assert word.bucket == draw.thresholds.bucket(word.candidate)
    # every lane holds one word of each bucket
    for lane in "ABCDE":
        assert sorted(w.bucket for w in draw.words if w.lane == lane) == sorted(BUCKETS)


def test_every_draw_is_logged_with_the_probability_it_had_and_can_be_drawn_again():
    draw = draw_section(candidates(60, "in"), candidates(400, "out"), SETTINGS, seed=11)
    for word in draw.words:
        assert word.selection_probability == word.bucket_quota / word.bucket_size
        assert 0 < word.selection_probability <= 1
        lanes = IN_TEXT_LANES if word.pool == "in_text" else OUT_OF_TEXT_LANES
        assert word.lane_probabilities == dict.fromkeys(lanes, 1 / len(lanes))
        assert (word.timing is not None) == (word.lane in "BC")
        assert word.timing_probability == (0.5 if word.lane in "BC" else None)
        assert 1.0 <= word.probe_delay_days <= 7.0
    assert draw.seed == "11"
    assert draw_section(candidates(60, "in"), candidates(400, "out"), SETTINGS, seed=11) == draw
    other = draw_section(candidates(60, "in"), candidates(400, "out"), SETTINGS, seed=12)
    assert [w.candidate.word for w in other.words] != [w.candidate.word for w in draw.words]


def test_draws_follow_their_stated_probabilities_over_many_seeds():
    lanes, timings, verified, delays = Counter(), Counter(), 0, []
    picked = Counter()
    runs = 600
    for seed in range(runs):
        draw = draw_section(candidates(24, "in"), candidates(40, "out"), SETTINGS, seed)
        for word in draw.words:
            if word.candidate.word == "in5":
                picked["in5"] += 1
                lanes[word.lane] += 1
            if word.timing:
                timings[word.timing] += 1
            verified += word.probe_verified
            delays.append(math.log(word.probe_delay_days))
    # the chance of being tracked is the logged one: the bucket's quota over its size
    pool = draw.in_text_pool
    in5 = next(candidate for candidate in pool if candidate.word == "in5")
    bucket_size = sum(draw.thresholds.bucket(c) == draw.thresholds.bucket(in5) for c in pool)
    assert picked["in5"] / runs == pytest.approx(3 / bucket_size, abs=0.07)
    for lane in IN_TEXT_LANES:
        assert lanes[lane] / picked["in5"] == pytest.approx(1 / 3, abs=0.09)
    assert timings["pre_teach"] / sum(timings.values()) == pytest.approx(0.5, abs=0.03)
    assert verified / (20 * runs) == pytest.approx(0.30, abs=0.02)
    # log-uniform between 1 and 7 days: the mean of the logarithm is half of ln 7
    assert sum(delays) / len(delays) == pytest.approx(math.log(7) / 2, abs=0.03)


def test_the_band_is_widened_and_logged_when_it_holds_too_few_words():
    few = candidates(5, "in") + candidates(20, "wide", 0.75, 0.84)
    draw = draw_section(few, candidates(300, "out", 0.0, 1.0), SETTINGS, seed=3)
    assert draw.bands_tried == [
        {"band": [0.10, 0.70], "in_text_candidates": 5},
        {"band": [0.05, 0.85], "in_text_candidates": 25},
    ]
    assert draw.band == (0.05, 0.85) and len(draw.words) == 20
    assert all(0.05 <= word.candidate.tap_chance <= 0.85 for word in draw.words)


def test_with_too_few_candidates_the_lanes_shrink_together():
    draw = draw_section(candidates(6, "in"), candidates(300, "out"), SETTINGS, seed=5)
    assert len(draw.bands_tried) == len(SETTINGS.tap_chance_bands)  # every band was tried
    assert Counter(word.lane for word in draw.words) == dict.fromkeys("ABCDE", 2)
    nothing = draw_section([], candidates(300, "out"), SETTINGS, seed=5)
    assert nothing.words == [] and nothing.thresholds is None


def test_a_section_assigned_late_cannot_be_pre_taught_and_says_so_in_the_probability():
    draw = draw_section(candidates(60, "in"), candidates(400, "out"), SETTINGS, seed=7, late=True)
    timed = [word for word in draw.words if word.lane in "BC"]
    assert {(word.timing, word.timing_probability) for word in timed} == {("after", 1.0)}


def test_the_probe_is_drawn_once_at_assignment():
    draw = draw_section(candidates(60, "in"), candidates(400, "out"), SETTINGS, seed=21)
    assert {type(word.probe_verified) for word in draw.words} == {bool}
    assert len({word.probe_delay_days for word in draw.words}) == 20  # a delay of its own each


# ---- reading reviews ---------------------------------------------------------------------

WORDS = {
    "0:0": "가",
    "0:10": "나",
    "0:20": "다",
    "0:30": "라",
    "0:40": "마마",
}  # at 0, 0.2, 0.4, 0.6, 0.8 of ten characters


def page(marks: list[tuple[float, str, str]], seconds: float = 100.0, words=WORDS):
    """The first completed view of a page of single-letter words (each a tenth of the page
    apart, so `WORDS` lie at 0, 0.2, 0.4, 0.6 and 0.8), shown at START and turned `seconds`
    later, with (seconds, kind, word id) marks."""
    common = dict(visit=uuid4(), page_view=uuid4(), book="story", chapter=0, version="a" * 16)
    common |= dict(start=0, end=5)
    snapshot = page_snapshot_fields(words)

    def event(kind, at, **fields):
        if kind == "gloss":
            fields["meaning_shown"] = True
        return ReadingEvent(
            id=uuid4(),
            kind=kind,
            time=START + timedelta(seconds=at),
            elapsed_ms=1000 * at,
            **common,
            **fields,
        )

    shown = event("shown", 0, baseline=dict.fromkeys(words), **snapshot)
    marked = [event(kind, at, word=word) for at, kind, word in marks]
    view = page_views([shown, *marked, event("advance", seconds)])[0]
    assert view.first_completion
    return view


def seconds_of(reviews) -> list[tuple[str, str, float, bool]]:
    return [
        (r.word, r.outcome, round((r.time - START).total_seconds(), 3), r.estimated)
        for r in reviews
    ]


def test_a_page_without_taps_spreads_its_words_over_the_time_it_was_open():
    reviews = page_reading_reviews(page([]))
    assert seconds_of(reviews) == [
        ("가", "no_tap", 0.0, True),
        ("나", "no_tap", 20.0, True),
        ("다", "no_tap", 40.0, True),
        ("라", "no_tap", 60.0, True),
        ("마마", "no_tap", 80.0, True),
    ]
    assert {review.page_shown for review in reviews} == {START}
    assert {review.page_turned for review in reviews} == {START + timedelta(seconds=100)}


def test_taps_in_reading_order_are_anchors_and_reviews_at_their_real_time():
    view = page([(70.0, "tap", "0:20"), (71.0, "gloss", "0:20"), (90.0, "tap", "0:30")])
    assert [round(position, 1) for position, _ in page_anchors(view)] == [0.0, 0.4, 0.6, 1.0]
    assert seconds_of(page_reading_reviews(view)) == [
        ("가", "no_tap", 0.0, True),
        ("나", "no_tap", 35.0, True),  # halfway to the tap at 0.4, made after 70 seconds
        ("다", "tap", 70.0, False),
        ("라", "tap", 90.0, False),
        ("마마", "no_tap", 95.0, True),  # halfway between the tap at 0.6 and the page turn
    ]


def test_a_tap_out_of_reading_order_is_a_review_but_not_an_anchor():
    view = page([(50.0, "tap", "0:30"), (60.0, "tap", "0:10")])
    assert [round(position, 1) for position, _ in page_anchors(view)] == [0.0, 0.6, 1.0]
    reviews = seconds_of(page_reading_reviews(view))
    assert ("나", "tap", 60.0, False) in reviews  # its own review, at its real time
    assert ("라", "tap", 50.0, False) in reviews
    assert ("마마", "no_tap", 75.0, True) in reviews  # between the kept tap and the page turn
    assert ("다", "no_tap", round(50 * 0.4 / 0.6, 3), True) in reviews


def test_each_tap_on_one_occurrence_is_its_own_review_graded_by_what_it_led_to():
    marks = [(20.0, "tap", "0:10"), (40.0, "tap", "0:10"), (45.0, "check", "0:10")]
    reviews = [r for r in seconds_of(page_reading_reviews(page(marks))) if r[0] == "나"]
    assert reviews == [("나", "tap", 20.0, False), ("나", "check", 40.0, False)]
    times = [r.time for r in page_reading_reviews(page(marks)) if r.word == "나"]
    assert len(set(times)) == len(times) == 2


def test_an_undone_tap_is_no_review_and_a_check_taken_back_is_one_again():
    undone = page([(20.0, "tap", "0:10"), (22.0, "undo", "0:10")])
    assert ("나", "no_tap", 20.0, True) in seconds_of(page_reading_reviews(undone))
    taken_back = page([(20.0, "tap", "0:10"), (25.0, "check", "0:10"), (30.0, "tap", "0:10")])
    reviews = [r for r in seconds_of(page_reading_reviews(taken_back)) if r[0] == "나"]
    assert reviews == [("나", "tap", 20.0, False)]


def test_reading_time_of_a_section_caps_a_page_left_open():
    views = [page([], seconds=100.0), page([], seconds=5000.0)]
    assert section_reading_seconds(views, "story", 0, 600.0) == 700.0
    assert section_reading_seconds(views, "story", 1, 600.0) == 0.0


# ---- the block's next item ---------------------------------------------------------------


def tracked(word: str, lane: str, timing: str | None = None, probe_days: float = 3.0) -> dict:
    return {
        "word": word,
        "part_of_speech": "NOUN",
        "gloss": f"meaning of {word}",
        "lane": lane,
        "pool": "out_of_text" if lane in "AE" else "in_text",
        "timing": timing,
        "probe_due": (START + timedelta(days=probe_days)).isoformat(),
        "probe_verified": False,
    }


def state_with(words: list[dict], chapter: int = 1) -> LaneState:
    state = LaneState()
    state.apply(
        {
            "kind": "assignment",
            "time": START.isoformat(),
            "book": "story",
            "chapter": chapter,
            "words": words,
        }
    )
    state.apply(
        {
            "kind": "block_start",
            "time": START.isoformat(),
            "block": "b1",
            "book": "story",
            "chapter": 0,
            "budget_seconds": 300.0,
            "seed": "99",
        }
    )
    return state


def test_new_cards_start_in_the_block_their_timing_says_and_lanes_d_and_e_have_none():
    words = [
        tracked("a", "A"),
        tracked("pre", "B", "pre_teach"),
        tracked("post", "C", "after"),
        tracked("d", "D"),
        tracked("e", "E"),
    ]
    state = state_with(words, chapter=1)
    block = state.blocks["b1"]  # the block after section 0: section 1 is not read yet
    assert waiting_items(state, block, START, SETTINGS) == [("a", ITEM_CARD), ("pre", ITEM_CARD)]
    block.chapter = 1  # the block after the section that contains the words
    waiting = waiting_items(state, block, START, SETTINGS)
    assert waiting == [("a", ITEM_CARD), ("pre", ITEM_CARD), ("post", ITEM_CARD)]


def test_a_probe_waits_from_its_time_on_and_holds_back_the_card_of_its_word():
    state = state_with([tracked("a", "A", probe_days=2.0), tracked("e", "E", probe_days=5.0)])
    block = state.blocks["b1"]
    at = START + timedelta(days=2)
    assert waiting_items(state, block, at, SETTINGS) == [("a", ITEM_PROBE)]
    state.words["a"].probe_done = True
    assert waiting_items(state, block, at, SETTINGS) == [("a", ITEM_CARD)]
    later = waiting_items(state, block, START + timedelta(days=6), SETTINGS)
    assert ("e", ITEM_PROBE) in later


def test_the_next_item_is_random_but_never_the_word_just_shown_unless_alone():
    state = state_with([tracked("a", "A"), tracked("b", "A"), tracked("c", "A")])
    block = state.blocks["b1"]
    first, waiting = draw_next_item(state, block, START, SETTINGS)
    assert waiting == 3 and first[1] == ITEM_CARD
    assert draw_next_item(state, block, START, SETTINGS)[0] == first  # the same seed and place
    seen = set()
    for seed in range(40):
        block.seed = seed
        seen.add(draw_next_item(state, block, START, SETTINGS)[0][0])
    assert seen == {"a", "b", "c"}
    shown = {"kind": "item_shown", "time": START.isoformat(), "block": "b1", "item": ITEM_CARD}
    state.apply({**shown, "showing": "s1", "word": "a"})
    for seed in range(40):
        block.seed = seed
        assert draw_next_item(state, block, START, SETTINGS)[0][0] != "a"
    state.words["b"].lane = state.words["c"].lane = "E"
    assert draw_next_item(state, block, START, SETTINGS)[0] == ("a", ITEM_CARD)  # all that is left


# ---- the state folded from the log -------------------------------------------------------


def card_review(grade: Grade, memory_before=None, seconds: float = 10.0) -> dict:
    """The review fields of a card answered `seconds` after the start, as the log holds them."""
    at = START + timedelta(seconds=seconds)
    memory, elapsed_days = review(memory_before, grade, at, 0.80, 0.5)
    return {
        "time": at.isoformat(),
        "grade": grade.name,
        "desired_retention": 0.80,
        "elapsed_days": elapsed_days,
        "memory_before": memory_before.to_dict() if memory_before else None,
        "memory_after": memory.to_dict(),
        "fuzz_draw": 0.5,
    }


def test_a_log_in_the_old_shape_replays_and_an_item_with_only_a_first_answer_is_still_on_show():
    """Before the answer and the self-grade came in one request, a `first_answer` line was
    written between an item's showing and its answer line."""
    state = state_with([tracked("a", "A"), tracked("b", "A")])
    shown = {"kind": "item_shown", "time": START.isoformat(), "block": "b1", "item": ITEM_CARD}
    tap = {"shown_at": "2026-12-17T18:00:00.000+09:00", "duration_ms": 900}
    first = {"kind": "first_answer", "time": START.isoformat(), "block": "b1", "tap": tap}
    state.apply({**shown, "showing": "s1", "word": "a"})
    state.apply({**first, "showing": "s1", "word": "a", "answer": "know"})
    answered = {"kind": "card_answer", "block": "b1", "showing": "s1", "word": "a", "screens": []}
    answered |= {"answer": "know", "self_grade": "match"} | card_review(Grade.GOOD)
    state.apply(answered)
    state.apply({**shown, "showing": "s2", "word": "b"})
    state.apply({**first, "showing": "s2", "word": "b", "answer": "new"})
    block = state.blocks["b1"]
    done, pending = block.showings
    assert done.done and (done.answer, done.self_grade, done.grade) == ("know", "match", Grade.GOOD)
    assert done.card_answer == answered
    assert block.pending() is pending and pending.answer is None and not pending.done
    assert state.words["a"].memory.last_review == START + timedelta(seconds=10)
    assert state.words["b"].memory is None


def test_a_correction_line_replaces_the_answers_the_grade_and_the_memory_of_a_card():
    state = state_with([tracked("a", "A"), tracked("e", "E", probe_days=0.0)])
    shown = {"kind": "item_shown", "time": START.isoformat(), "block": "b1"}
    state.apply({**shown, "showing": "s1", "word": "a", "item": ITEM_CARD})
    answered = {"kind": "card_answer", "block": "b1", "showing": "s1", "word": "a", "screens": []}
    state.apply(answered | {"answer": "know", "self_grade": "match"} | card_review(Grade.GOOD))
    good = state.words["a"].memory
    block = state.blocks["b1"]
    assert not card_waits(state.words["a"], block, START + timedelta(seconds=30), SETTINGS)

    corrected = card_review(Grade.AGAIN)  # the same review, graded Again
    correction = {"kind": "answer_correction", "block": "b1", "showing": "s1", "word": "a"}
    correction |= {"item": ITEM_CARD, "correction": "s1-correction-1", "field": "self_grade"}
    correction |= {"old": "match", "new": "miss", "answer": "know", "self_grade": "miss"}
    state.apply(correction | corrected | {"time": (START + timedelta(seconds=20)).isoformat()})
    showing = state.showings["s1"]
    assert (showing.answer, showing.self_grade, showing.grade) == ("know", "miss", Grade.AGAIN)
    assert showing.corrections == {"s1-correction-1"} and showing.done
    memory = state.words["a"].memory
    assert memory.to_dict() == corrected["memory_after"] and memory.due < good.due
    assert memory.last_review == good.last_review  # the review's own time, not the correction's
    # the block goes on from the corrected state: the failed card waits again
    assert card_waits(state.words["a"], block, START + timedelta(seconds=30), SETTINGS)

    # a probe's correction changes its logged answers and nothing else
    state.apply({**shown, "showing": "s2", "word": "e", "item": ITEM_PROBE})
    probe = {"kind": "probe_answer", "showing": "s2", "word": "e", "screens": []}
    state.apply(probe | {"answer": "new", "self_grade": None})
    correction = {"kind": "answer_correction", "showing": "s2", "word": "e", "item": ITEM_PROBE}
    correction |= {"correction": "s2-correction-1", "answer": "know", "self_grade": None}
    state.apply(correction)
    probed = state.showings["s2"]
    assert (probed.answer, probed.self_grade, probed.grade) == ("know", None, None)
    assert state.words["e"].memory is None and state.words["e"].probe_done
