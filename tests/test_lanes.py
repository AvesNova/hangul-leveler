"""The five-lane experiment's pure parts: grades, the scheduler wrapper and its fuzz, the
random assignment, reading reviews with their estimated times, and the block's next item."""

import copy
import math
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import numpy as np
import pytest

from leveler.lanes.assignment import BUCKETS, Candidate, bucket_quotas, draw_section
from leveler.lanes.block import (
    block_items,
    card_item,
    card_timing,
    cards_left,
    draw_after_card_on_show,
    draw_item_after,
    draw_next_item,
    left_over,
    new_card_has_started,
    recall_at,
)
from leveler.lanes.memory import CardMemory, card_grade, fuzz_delta, fuzzed_interval, review
from leveler.lanes.reading_reviews import (
    page_anchors,
    page_reading_reviews,
    section_reading_seconds,
)
from leveler.lanes.settings import IN_TEXT_LANES, OUT_OF_TEXT_LANES, LaneSettings
from leveler.lanes.state import (
    ITEM_CARD,
    ITEM_EXTRA,
    ITEM_PROBE,
    RECALL_SCALE,
    RECORD_ONLY_KINDS,
    LaneState,
)
from leveler.learner.observations import (
    FOUR_BUTTON_ANSWERS,
    FOUR_BUTTON_SCALE,
    SECOND_TAPS,
    THREE_BUTTON_SCALE,
)
from leveler.learner.reading_events import ReadingEvent
from leveler.learner.reading_evidence import (
    ResolvedSpan,
    align_occurrences,
    page_views,
    unit_outcomes,
)
from leveler.scheduling.fsrs7 import STABILITY_MAX, Grade, initial_state, interval_for_retention
from leveler.text.lexicon.words import spelled
from reading_snapshots import alignment_of_page, page_snapshot_fields

START = datetime(2026, 12, 17, 9, 0, tzinfo=UTC)
SETTINGS = LaneSettings()


# ---- grades and the scheduler ------------------------------------------------------------


def test_known_twice_is_good_guess_then_known_is_hard_and_everything_else_is_again():
    grades = {
        (first, second): card_grade(first, second)
        for first in FOUR_BUTTON_ANSWERS
        for second in SECOND_TAPS
    }
    assert grades.pop(("known", "known")) == Grade.GOOD
    assert grades.pop(("guess", "known")) == Grade.HARD
    assert len(grades) == 6 and set(grades.values()) == {Grade.AGAIN}
    # the second tap can lower the grade the first tap claims and never raise it
    assert grades["familiar", "known"] == grades["unknown", "known"] == Grade.AGAIN
    assert grades["known", "unknown"] == grades["guess", "unknown"] == Grade.AGAIN
    # a tap that is not a button is refused, not graded
    for first, second in (("know", "known"), ("known", "match"), ("known", None)):
        with pytest.raises(ValueError, match="not the taps of a card"):
            card_grade(first, second)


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


def test_a_section_gets_thirty_words_six_a_lane_balanced_over_the_buckets():
    draw = draw_section(candidates(60, "in"), candidates(400, "out"), SETTINGS, seed=7)
    assert draw.band == (0.10, 0.70) and len(draw.bands_tried) == 1
    assert Counter(word.lane for word in draw.words) == dict.fromkeys("ABCDE", 6)
    assert len({word.candidate.word for word in draw.words}) == 30
    for word in draw.words:
        in_text = word.candidate.word.startswith("in")
        assert word.lane in (IN_TEXT_LANES if in_text else OUT_OF_TEXT_LANES)
        assert word.bucket == draw.thresholds.bucket(word.candidate)
    # six words do not split evenly over four buckets: every lane holds one or two of each
    for lane in "ABCDE":
        counts = Counter(w.bucket for w in draw.words if w.lane == lane)
        assert set(counts) == set(BUCKETS) and set(counts.values()) <= {1, 2}


def test_every_draw_is_logged_with_the_probability_it_had_and_can_be_drawn_again():
    draw = draw_section(candidates(60, "in"), candidates(400, "out"), SETTINGS, seed=11)
    for word in draw.words:
        assert word.selection_probability == word.bucket_quota / word.bucket_size
        assert 0 < word.selection_probability <= 1
        lanes = IN_TEXT_LANES if word.pool == "in_text" else OUT_OF_TEXT_LANES
        assert word.lane_probabilities == dict.fromkeys(lanes, 1 / len(lanes))
        assert (word.first_card is not None) == (word.lane in "BC")
        assert (word.first_card_probability is not None) == (word.lane in "BC")
        assert (word.lead_sections is not None) == (word.first_card == "lead")
        assert 1.0 <= word.probe_delay_days <= 7.0
    assert draw.seed == "11"
    assert draw_section(candidates(60, "in"), candidates(400, "out"), SETTINGS, seed=11) == draw
    other = draw_section(candidates(60, "in"), candidates(400, "out"), SETTINGS, seed=12)
    assert [w.candidate.word for w in other.words] != [w.candidate.word for w in draw.words]


def test_draws_follow_their_stated_probabilities_over_many_seeds():
    lanes, first_cards, delays = Counter(), Counter(), []
    picked = Counter()
    runs = 600
    for seed in range(runs):
        draw = draw_section(candidates(24, "in"), candidates(40, "out"), SETTINGS, seed, 6)
        for word in draw.words:
            if word.candidate.word == "in5":
                picked["in5"] += 1
                lanes[word.lane] += 1
            if word.first_card:
                first_cards[word.first_card, word.lead_sections] += 1
            delays.append(math.log(word.probe_delay_days))
    # the chance of being tracked is the logged one: the bucket's quota over its size
    pool = draw.in_text_pool
    in5 = next(candidate for candidate in pool if candidate.word == "in5")
    bucket_size = sum(draw.thresholds.bucket(c) == draw.thresholds.bucket(in5) for c in pool)
    quota = next(w.bucket_quota for w in draw.words if w.bucket == draw.thresholds.bucket(in5))
    assert picked["in5"] / runs == pytest.approx(quota / bucket_size, abs=0.07)
    for lane in IN_TEXT_LANES:
        assert lanes[lane] / picked["in5"] == pytest.approx(1 / 3, abs=0.09)
    total = sum(first_cards.values())
    assert first_cards["after", None] / total == pytest.approx(0.2, abs=0.03)
    for lead in SETTINGS.lead_sections:
        assert first_cards["lead", lead] / total == pytest.approx(0.8 / 4, abs=0.03)
    # log-uniform between 1 and 7 days: the mean of the logarithm is half of ln 7
    assert sum(delays) / len(delays) == pytest.approx(math.log(7) / 2, abs=0.03)


def test_the_band_is_widened_and_logged_when_it_holds_too_few_words():
    few = candidates(5, "in") + candidates(20, "wide", 0.75, 0.84)
    draw = draw_section(few, candidates(300, "out", 0.0, 1.0), SETTINGS, seed=3)
    assert draw.bands_tried == [
        {"band": [0.10, 0.70], "in_text_candidates": 5},
        {"band": [0.05, 0.85], "in_text_candidates": 25},
    ]
    assert draw.band == (0.05, 0.85) and len(draw.words) == 30
    assert all(0.05 <= word.candidate.tap_chance <= 0.85 for word in draw.words)


def test_with_too_few_candidates_the_lanes_shrink_together():
    draw = draw_section(candidates(6, "in"), candidates(300, "out"), SETTINGS, seed=5)
    assert len(draw.bands_tried) == len(SETTINGS.tap_chance_bands)  # every band was tried
    assert Counter(word.lane for word in draw.words) == dict.fromkeys("ABCDE", 2)
    nothing = draw_section([], candidates(300, "out"), SETTINGS, seed=5)
    assert nothing.words == [] and nothing.thresholds is None


def timed_words(sections_before: int | None, seed: int = 7) -> list:
    draw = draw_section(
        candidates(60, "in"), candidates(400, "out"), SETTINGS, seed, sections_before
    )
    return [word for word in draw.words if word.lane in "BC"]


def test_a_section_already_opened_or_read_gets_the_after_first_card_with_probability_one():
    timed = timed_words(None)
    assert {(w.first_card, w.lead_sections, w.first_card_probability) for w in timed} == {
        ("after", None, 1.0)
    }


@pytest.mark.parametrize("sections_before", [0, 1, 2, 3, 5, 6, 9])
def test_a_lead_is_drawn_only_among_those_the_distance_allows(sections_before):
    possible = [lead for lead in SETTINGS.lead_sections if lead <= sections_before]
    outcomes = {}
    for seed in range(40):
        for word in timed_words(sections_before, seed):
            assert (word.first_card == "lead") == (word.lead_sections is not None)
            if word.first_card == "lead":
                assert word.lead_sections in possible
                expected = (1 - SETTINGS.first_card_after_probability) / len(possible)
            else:
                expected = SETTINGS.first_card_after_probability
            assert word.first_card_probability == pytest.approx(expected)
            outcomes[word.first_card, word.lead_sections] = word.first_card_probability
    # every possible outcome came up, and their recorded probabilities sum to one
    assert set(outcomes) == {("after", None)} | {("lead", lead) for lead in possible}
    assert sum(outcomes.values()) == pytest.approx(1.0)


def test_the_next_section_can_only_be_taught_right_before_it():
    assert {w.lead_sections for w in timed_words(0) if w.first_card == "lead"} == {0}
    assert {w.first_card_probability for w in timed_words(0)} == {0.8, 0.2}


def test_the_probe_is_drawn_once_at_assignment_and_only_its_time():
    draw = draw_section(candidates(60, "in"), candidates(400, "out"), SETTINGS, seed=21)
    assert len({word.probe_delay_days for word in draw.words}) == 30  # a delay of its own each
    # whether a probe has a reveal is no draw any more: the kind of item decides it
    assert not hasattr(draw.words[0], "probe_verified")
    assert not hasattr(SETTINGS, "probe_verified_share") and SETTINGS.extra_reveal_share == 0.30


# ---- reading reviews ---------------------------------------------------------------------

WORDS = {
    "0:0": "가",
    "0:10": "나",
    "0:20": "다",
    "0:30": "라",
    "0:40": "마마",
}  # at 0, 0.2, 0.4, 0.6, 0.8 of ten characters


def page(marks: list[tuple[float, str, str]], seconds: float = 100.0, words=WORDS):
    """The view that first read a page of single-letter words (each a tenth of the page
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
    assert view.first_reading
    return view


def reviews_of(view) -> list:
    """The reading reviews of a made-up page, each occurrence the word spelled as written."""
    return page_reading_reviews(view, alignment_of_page(view.shown))


def seconds_of(reviews) -> list[tuple[str, str, float, bool]]:
    return [
        (r.word, r.outcome, round((r.time - START).total_seconds(), 3), r.estimated)
        for r in reviews
    ]


def test_a_page_without_taps_spreads_its_words_over_the_time_it_was_open():
    reviews = reviews_of(page([]))
    assert seconds_of(reviews) == [
        (spelled("가"), "no_tap", 0.0, True),
        (spelled("나"), "no_tap", 20.0, True),
        (spelled("다"), "no_tap", 40.0, True),
        (spelled("라"), "no_tap", 60.0, True),
        (spelled("마마"), "no_tap", 80.0, True),
    ]
    assert {review.page_shown for review in reviews} == {START}
    assert {review.page_turned for review in reviews} == {START + timedelta(seconds=100)}


def test_taps_in_reading_order_are_anchors_and_reviews_at_their_real_time():
    view = page([(70.0, "tap", "0:20"), (71.0, "gloss", "0:20"), (90.0, "tap", "0:30")])
    assert [round(position, 1) for position, _ in page_anchors(view)] == [0.0, 0.4, 0.6, 1.0]
    assert seconds_of(reviews_of(view)) == [
        (spelled("가"), "no_tap", 0.0, True),
        (spelled("나"), "no_tap", 35.0, True),  # halfway to the tap at 0.4, made after 70 seconds
        (spelled("다"), "tap", 70.0, False),
        (spelled("라"), "tap", 90.0, False),
        (spelled("마마"), "no_tap", 95.0, True),  # halfway between the tap at 0.6 and the page turn
    ]


def test_a_tap_out_of_reading_order_is_a_review_but_not_an_anchor():
    view = page([(50.0, "tap", "0:30"), (60.0, "tap", "0:10")])
    assert [round(position, 1) for position, _ in page_anchors(view)] == [0.0, 0.6, 1.0]
    reviews = seconds_of(reviews_of(view))
    assert (spelled("나"), "tap", 60.0, False) in reviews  # its own review, at its real time
    assert (spelled("라"), "tap", 50.0, False) in reviews
    assert (
        spelled("마마"),
        "no_tap",
        75.0,
        True,
    ) in reviews  # between the kept tap and the page turn
    assert (spelled("다"), "no_tap", round(50 * 0.4 / 0.6, 3), True) in reviews


@pytest.mark.parametrize(
    ("marks", "outcome", "at"),
    [
        ("tap", "tap", 20.0),
        ("tap check", "check", 20.0),
        ("tap tap", "tap", 20.0),  # opened, closed, opened again
        ("tap tap check", "check", 20.0),
        ("tap check tap", "tap", 20.0),  # the check taken back, or looked up after all
        ("tap check tap check", "check", 20.0),
        ("tap undo", "no_tap", None),
        ("tap tap undo", "no_tap", None),
        ("tap check undo", "no_tap", None),
        ("tap undo tap", "tap", 40.0),  # the misclick is not when the word was looked up
        ("tap undo tap tap check", "check", 40.0),
    ],
)
def test_a_meeting_is_one_review_by_the_last_mark_as_the_learner_model_reads_it(marks, outcome, at):
    """The marks are made on one occurrence, 10 seconds apart from second 20 on."""
    made = [(20.0 + 10 * i, kind, "0:10") for i, kind in enumerate(marks.split())]
    view = page(made)
    (review,) = [r for r in seconds_of(reviews_of(view)) if r[0] == spelled("나")]
    estimated = at is None
    assert (review[1], review[3]) == (outcome, estimated)
    if not estimated:
        assert review[2] == at
    learner = unit_outcomes(view, alignment_of_page(view.shown))
    assert [o.outcome for o in learner if o.word_ids == ("0:10",)] == [outcome]


@pytest.mark.parametrize(
    ("marks", "outcome", "at"),
    [
        ([], "no_tap", None),
        ([(30.0, "tap", "0:10")], "tap", 30.0),
        ([(20.0, "tap", "0:0"), (21.0, "check", "0:0"), (30.0, "tap", "0:10")], "tap", 30.0),
        ([(20.0, "tap", "0:0"), (30.0, "tap", "0:10"), (31.0, "check", "0:10")], "tap", 20.0),
        ([(20.0, "tap", "0:0"), (21.0, "undo", "0:0")], "no_tap", None),
    ],
)
def test_stored_occurrences_that_are_one_unit_now_are_one_meeting(marks, outcome, at):
    """The page stored a word cut in two; its text's units hold it whole."""
    view = page(marks)
    whole = ResolvedSpan(0, view.shown.spans["0:10"][1], "가나", word="krdict:7")
    alignment = align_occurrences(view.shown, [whole])
    (review,) = [r for r in page_reading_reviews(view, alignment) if r.word == "krdict:7"]
    assert (review.outcome, review.occurrence) == (outcome, "0:0")
    assert review.occurrences == ("0:0", "0:10")
    assert review.meetings == {(review.page_view, "0:0"), (review.page_view, "0:10")}
    if at is not None:
        assert review.time == START + timedelta(seconds=at)


def test_a_reading_is_a_review_of_the_distinct_word_its_occurrence_is():
    # a page with one spelling twice, as two words: the first is looked up
    eye, snow = "krdict:101", "krdict:102"
    view = page([(30.0, "tap", "0:0")], words={"0:0": "눈", "0:10": "가", "0:20": "눈"})
    words = {"0:0": eye, "0:10": spelled("가"), "0:20": snow}
    reviews = page_reading_reviews(view, alignment_of_page(view.shown, words))
    assert {(r.word, r.occurrence, r.outcome) for r in reviews} == {
        (eye, "0:0", "tap"),
        (spelled("가"), "0:10", "no_tap"),
        (snow, "0:20", "no_tap"),  # the lookup of the other word is no review of this one
    }
    assert len(reviews) == 3
    # an occurrence that is no content word in the page's units gives no review
    without_the_first = {occurrence: word for occurrence, word in words.items() if word != eye}
    assert [
        (r.word, r.outcome)
        for r in page_reading_reviews(view, alignment_of_page(view.shown, without_the_first))
    ] == [
        (spelled("가"), "no_tap"),
        (snow, "no_tap"),
    ]
    assert page_reading_reviews(view, alignment_of_page(view.shown, {})) == []


def test_reading_time_of_a_section_caps_a_page_left_open():
    views = [page([], seconds=100.0), page([], seconds=5000.0)]
    assert section_reading_seconds(views, "story", 0, 600.0) == 700.0
    assert section_reading_seconds(views, "story", 1, 600.0) == 0.0


# ---- the block's next item ---------------------------------------------------------------


def tracked(
    word: str,
    lane: str,
    first_card: str | None = None,
    probe_days: float = 3.0,
    lead_sections: int | None = None,
) -> dict:
    return {
        "word": word,
        "part_of_speech": "NOUN",
        "gloss": f"meaning of {word}",
        "lane": lane,
        "pool": "out_of_text" if lane in "AE" else "in_text",
        "first_card": first_card,
        "lead_sections": lead_sections,
        "probe_due": (START + timedelta(days=probe_days)).isoformat(),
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
            "expected_return_seconds": 1800.0,
            "seed": "99",
            "trigger": "section_end",
            "reading_review_returns": [],
        }
    )
    return state


def showable(state: LaneState, at: datetime) -> list[tuple[str, str, str]]:
    """(word, item kind, standing) of what the block "b1" could show at `at`: the due probes,
    the showable cards and the cards that are better early and let through by spacing."""
    items = block_items(state, state.blocks["b1"], at, SETTINGS)
    return [
        (i.word, i.item, i.standing) for i in items if i.item == ITEM_PROBE or i.showable or i.early
    ]


def show(state: LaneState, word: str, item: str = ITEM_CARD, probe: bool = False) -> str:
    """Log a showing of `word` in the block "b1" (a card with a reveal, a probe item
    without; `probe`: the card is shown as its word's probe); returns the showing's id."""
    showing = f"s{len(state.showings) + 1}"
    shown = {"kind": "item_shown", "time": START.isoformat(), "block": "b1", "item": item}
    shown |= {"answer_scale": FOUR_BUTTON_SCALE, "with_reveal": item == ITEM_CARD, "probe": probe}
    state.apply({**shown, "showing": showing, "word": word})
    return showing


def show_other(state: LaneState) -> None:
    """Log the showing of some other item in the block "b1": an extra item."""
    show_extra(state, len(state.showings) + 1)


def answer_card(
    state: LaneState, word: str, grade: Grade, seconds: float, probe: bool = False
) -> None:
    """Show the card of `word` in the block "b1" and answer it `seconds` after the start."""
    showing = show(state, word, probe=probe)
    answered = {"kind": "card_answer", "block": "b1", "showing": showing, "word": word}
    answered |= {"answer_scale": FOUR_BUTTON_SCALE, "answer": "known", "self_grade": "known"}
    state.apply(answered | {"screens": []} | card_review(grade, state.words[word].memory, seconds))


def answer_probe(state: LaneState, word: str) -> None:
    """Show the probe item of `word` in the block "b1" and answer it."""
    probe = {"kind": "probe_answer", "showing": show(state, word, ITEM_PROBE), "word": word}
    probe |= {"answer_scale": FOUR_BUTTON_SCALE, "answer": "unknown", "self_grade": None}
    state.apply(probe | {"screens": []})


def test_new_cards_start_in_the_block_their_first_card_says_and_lanes_d_and_e_have_none():
    words = [
        tracked("a", "A"),
        tracked("pre", "B", "lead", lead_sections=0),
        tracked("post", "C", "after"),
        tracked("d", "D"),
        tracked("e", "E"),
    ]
    state = state_with(words, chapter=1)
    block = state.blocks["b1"]  # the block after section 0: section 1 is not read yet
    assert showable(state, START) == [("a", ITEM_CARD, "new"), ("pre", ITEM_CARD, "new")]
    block.chapter = 1  # the block after the section that contains the words
    assert [word for word, _, _ in showable(state, START)] == ["a", "pre", "post"]


def test_a_new_card_starts_in_the_block_before_the_section_its_lead_names():
    """Words of section 6 (chapter 6): lane A and lead 0 start in the block after section 5,
    lead 2 after section 3, lead 6 after section -1 (the experiment's first block, which is
    the block after the section before the first)."""
    words = [
        tracked("a", "A"),
        tracked("lead0", "B", "lead", lead_sections=0),
        tracked("lead2", "C", "lead", lead_sections=2),
        tracked("lead6", "B", "lead", lead_sections=6),
        tracked("after", "C", "after"),
    ]
    state = state_with(words, chapter=6)
    block = state.blocks["b1"]

    def started(last_section_read: int) -> set[str]:
        block.chapter = last_section_read  # a section-end block: the section just read
        return {
            w
            for w, tracked_word in state.words.items()
            if new_card_has_started(tracked_word, block)
        }

    assert started(-1) == {"lead6"}
    assert started(2) == {"lead6"}
    assert started(3) == {"lead6", "lead2"}
    assert started(4) == {"lead6", "lead2"}
    assert started(5) == {"lead6", "lead2", "lead0", "a"}
    assert started(6) == {"lead6", "lead2", "lead0", "a", "after"}
    block.book = "another"  # a block of another book starts nothing
    assert started(6) == set()


def test_a_probe_item_is_due_from_its_time_on_and_only_words_without_cards_have_one():
    state = state_with([tracked("a", "A", probe_days=2.0), tracked("e", "E", probe_days=5.0)])
    at = START + timedelta(days=2)
    # the card-lane word's probe is due: no probe item, its new card is its probe
    assert showable(state, at) == [("a", ITEM_CARD, "new")]
    (card,) = block_items(state, state.blocks["b1"], at, SETTINGS)
    assert card.probe and card.showable
    assert not card_item(state.words["a"], state.blocks["b1"], START, SETTINGS).probe
    assert showable(state, START + timedelta(days=6)) == [("a", ITEM_CARD, "new")] + [
        ("e", ITEM_PROBE, "probe")
    ]
    answer_probe(state, "e")
    assert state.words["e"].probe_done and state.words["e"].memory is None
    assert showable(state, START + timedelta(days=6)) == [("a", ITEM_CARD, "new")]


def test_a_due_probe_makes_a_started_card_showable_whatever_the_schedule_says():
    state = state_with([tracked("a", "A", probe_days=2.0), tracked("late", "B", "after", 2.0)])
    block = state.blocks["b1"]
    answer_card(state, "a", Grade.GOOD, 0.0)  # known: due again in days
    memory = state.words["a"].memory
    block.showings.clear()  # as if it had been answered in an earlier block
    assert not state.words["a"].probe_done  # the probe was not due at that showing
    before = START + timedelta(days=1)
    left = card_item(state.words["a"], block, before, SETTINGS)
    assert (left.standing, left.showable, left.probe) == ("due_after_return", False, False)
    at = START + timedelta(days=2)
    assert memory.due > at + timedelta(days=1)  # the schedule does not want it for a long time
    card = card_item(state.words["a"], block, at, SETTINGS)
    assert (card.standing, card.showable, card.probe) == ("probe", True, True)
    assert card.timing.standing == "due_after_return" and card.left_because is None
    # a card whose first block has not come has no item: its probe waits with it
    assert card_item(state.words["late"], block, at, SETTINGS) is None
    draw = draw_next_item(state, block, at, SETTINGS)
    assert (draw.item.word, draw.item.item, draw.reason, draw.step) == ("a", ITEM_CARD, "probe", 1)
    assert draw.candidates["cards_with_probe_due"] == 1 and draw.candidates["probes_due"] == 0
    # the showing is an ordinary review, and it is the word's probe: nothing more is due
    answer_card(state, "a", Grade.GOOD, 2 * 86_400.0, probe=True)
    assert state.words["a"].probe_done and state.words["a"].memory != memory
    after = card_item(state.words["a"], block, at + timedelta(seconds=60), SETTINGS)
    assert (after.standing, after.showable, after.probe) == ("due_after_return", False, False)
    # once its section is read, the other word's first showing is its first review and its probe
    block.chapter = 1
    late = card_item(state.words["late"], block, at, SETTINGS)
    assert (late.standing, late.showable, late.probe) == ("new", True, True)
    answer_card(state, "late", Grade.AGAIN, 2 * 86_400.0, probe=True)
    assert state.words["late"].probe_done and state.words["late"].memory is not None
    # a card that is due anyway keeps that reason, and is the probe all the same
    state.words["late"].probe_done = False
    block.showings.clear()  # in a later block: spacing holds nothing back
    due = card_item(state.words["late"], block, at + timedelta(days=1), SETTINGS)
    assert (due.standing, due.showable, due.probe) == ("due", True, True)


def test_a_card_shown_as_a_probe_obeys_spacing_and_the_leech_rule():
    state = state_with([tracked("a", "A", probe_days=1.0)])
    block = state.blocks["b1"]
    later = START + timedelta(days=1)
    answer_card(state, "a", Grade.GOOD, 86_400.0 - 5)  # five seconds before the probe is due
    held = card_item(state.words["a"], block, later, SETTINGS)
    assert (held.standing, held.showable, held.waiting) == ("probe", False, True)
    assert held.left_because == "spacing" and held.probe
    assert draw_next_item(state, block, later, SETTINGS).reason == "extra"  # a filler for it
    show_other(state)
    show_other(state)
    assert card_item(state.words["a"], block, later, SETTINGS).showable
    every_card_a_leech = replace(SETTINGS, leech_failures_per_block=0)
    leech = card_item(state.words["a"], block, later, every_card_a_leech)
    assert (leech.left_because, leech.showable, leech.waiting) == ("leech", False, False)


def test_the_next_item_is_drawn_at_random_with_the_seed_of_the_block():
    state = state_with([tracked("a", "A"), tracked("b", "A"), tracked("c", "A")])
    block = state.blocks["b1"]
    first = draw_next_item(state, block, START, SETTINGS)
    assert first.candidates == {"probes_due": 0, "showable": 3, "waiting": 0} | {
        "cards_with_probe_due": 0,
        "better_early": 0,
        "extra_items_shown": 0,
        "set_aside": 0,
    }
    assert (first.item.item, first.reason, first.step) == (ITEM_CARD, "new", 1)
    assert draw_next_item(state, block, START, SETTINGS) == first  # the same seed and place
    seen = Counter()
    for seed in range(300):
        block.seed = seed
        seen[draw_next_item(state, block, START, SETTINGS).item.word] += 1
    assert set(seen) == {"a", "b", "c"} and min(seen.values()) > 70  # uniform over the three


def test_a_card_is_due_better_early_or_left_by_the_models_recall_now_and_at_the_return():
    """A card failed and then known is due about 6.6 hours later (the model's own interval).
    With the return half an hour away, whether it is shown before it is due depends on which
    of now and the return has the recall closer to 0.80."""
    failed, _ = review(None, Grade.AGAIN, START, 0.80, 0.5)
    memory, _ = review(failed, Grade.GOOD, START + timedelta(seconds=40), 0.80, 0.5)
    assert memory.due - memory.last_review == timedelta(days=memory.interval_days)  # no fuzz
    assert timedelta(hours=6) < memory.due - memory.last_review < timedelta(hours=7)
    half_an_hour = timedelta(seconds=1800)
    standings = {}
    for minutes_before_due in (120, 31, 30, 20, 16, 14, 5, 0, -10):
        now = memory.due - timedelta(minutes=minutes_before_due)
        timing = card_timing(memory, now, 1800.0, 0.80)
        standings[minutes_before_due] = timing.standing
        assert timing.due == memory.due
        assert timing.recall_now == recall_at(memory, now)
        assert timing.recall_at_return == recall_at(memory, now + half_an_hour)
        assert timing.recall_now > timing.recall_at_return
        now_is_closer = abs(timing.recall_now - 0.80) < abs(timing.recall_at_return - 0.80)
        if minutes_before_due <= 0:
            assert timing.standing == "due" and timing.recall_now <= 0.80 + 1e-9
        elif minutes_before_due >= 30:
            # still at or above the target at the return: never closer now
            assert timing.standing == "due_after_return" and not now_is_closer
        else:
            assert timing.recall_now > 0.80 > timing.recall_at_return
            expected = "better_early" if now_is_closer else "closer_after_reading"
            assert timing.standing == expected
    # the forgetting curve is close to straight over half an hour: the change is near the
    # middle, a quarter of an hour before the card is due
    assert standings[20] == standings[16] == "closer_after_reading"
    assert standings[14] == standings[5] == "better_early"


def test_a_due_card_comes_before_fillers_and_before_one_that_is_better_early():
    state = state_with([tracked("a", "A"), tracked("b", "A"), tracked("c", "A")])
    block = state.blocks["b1"]
    for word, seconds in (("a", 0.0), ("b", 30.0), ("c", 32.0)):
        answer_card(state, word, Grade.AGAIN, seconds)  # each due 36 seconds later
    show_other(state)  # one more item, so that spacing holds back neither a nor b
    now = START + timedelta(seconds=40)
    assert showable(state, now) == [("a", ITEM_CARD, "due"), ("b", ITEM_CARD, "better_early")]
    for seed in range(20):  # the due card every time, whatever the seed
        block.seed = seed
        draw = draw_next_item(state, block, now, SETTINGS)
        assert (draw.item.word, draw.reason, draw.step) == ("a", "due", 1)
        # both other cards are due within the minute: one not yet, one held back by spacing
        assert draw.candidates == {"probes_due": 0, "showable": 1, "waiting": 2} | {
            "cards_with_probe_due": 0,
            "better_early": 1,
            "extra_items_shown": 1,
            "set_aside": 0,
        }
    state.words["a"].lane = "E"  # without it: a filler for the two that wait
    draw = draw_next_item(state, block, now, SETTINGS)
    assert (draw.item, draw.reason, draw.step) == (None, "extra", 2)
    # and when no filler can be had, the card that is better early
    draw = draw_next_item(state, block, now, SETTINGS, extra_item_can_be_drawn=False)
    assert (draw.item.word, draw.reason, draw.step) == ("b", "better_early", 3)


def test_spacing_holds_a_card_back_until_two_other_items_were_shown():
    state = state_with([tracked("a", "A"), tracked("b", "A"), tracked("c", "A")])
    block = state.blocks["b1"]
    answer_card(state, "a", Grade.AGAIN, 10.0)
    now = START + timedelta(seconds=60)  # the failed card is due
    held = card_item(state.words["a"], block, now, SETTINGS)
    assert (held.standing, held.left_because) == ("due", "spacing")
    assert held.waiting and not held.showable
    assert draw_next_item(state, block, now, SETTINGS).candidates["waiting"] == 1
    answer_card(state, "b", Grade.GOOD, 20.0)
    assert card_item(state.words["a"], block, now, SETTINGS).left_because == "spacing"
    # with only the held-back card left, a filler is asked for; without one the block ends
    state.words["c"].lane = "E"
    assert draw_next_item(state, block, now, SETTINGS).reason == "extra"
    ended = draw_next_item(state, block, now, SETTINGS, extra_item_can_be_drawn=False)
    assert (ended.item, ended.reason, ended.step) == (None, None, 5)
    left = {card["word"]: card for card in cards_left(state, block, now, SETTINGS)}
    assert (left["a"]["reason"], left["a"]["can_be_shown"]) == ("spacing", False)
    assert left["b"]["reason"] == "due_after_return"
    state.words["c"].lane = "A"
    answer_card(state, "c", Grade.GOOD, 30.0)
    assert card_item(state.words["a"], block, now, SETTINGS).showable


def test_a_word_is_never_shown_twice_within_two_other_items_whatever_calls_for_it():
    """A card answered just before its word's probe falls due: the probe calls for the card
    at once, and spacing still holds it back until two other items were shown."""
    state = state_with([tracked("a", "A", probe_days=1.0), tracked("e", "E", probe_days=0.0)])
    block = state.blocks["b1"]
    answer_probe(state, "e")
    answer_card(state, "a", Grade.GOOD, 10.0)
    later = START + timedelta(days=1)
    (card,) = block_items(state, block, later, SETTINGS)
    assert (card.item, card.standing) == (ITEM_CARD, "probe")
    assert card.waiting and not card.showable
    draw = draw_next_item(state, block, later, SETTINGS)
    assert draw.reason == "extra" and draw.candidates["probes_due"] == 0
    ended = draw_next_item(state, block, later, SETTINGS, extra_item_can_be_drawn=False)
    assert ended.reason is None
    (left,) = cards_left(state, block, later, SETTINGS)
    assert (left["word"], left["reason"], left["can_be_shown"]) == ("a", "spacing", False)
    show_other(state)
    assert card_item(state.words["a"], block, later, SETTINGS).waiting
    show_other(state)
    assert card_item(state.words["a"], block, later, SETTINGS).showable  # never lost


def test_due_probes_are_fillers_for_a_card_that_is_waiting():
    words = [tracked("a", "A")] + [tracked(e, "E", probe_days=0.0) for e in ("e1", "e2", "e3")]
    state = state_with(words)
    block = state.blocks["b1"]
    answer_card(state, "a", Grade.AGAIN, 0.0)  # due 36 seconds after the start
    at = START
    for others_shown in range(3):
        # held back by spacing, then not due yet: either way a probe fills the wait
        at += timedelta(seconds=5)
        card = card_item(state.words["a"], block, at, SETTINGS)
        assert card.waiting and not card.showable
        assert card.left_because == ("spacing" if others_shown < 2 else None)
        draw = draw_next_item(state, block, at, SETTINGS)
        assert (draw.item.item, draw.reason, draw.step) == (ITEM_PROBE, "spacer", 2)
        assert draw.candidates["waiting"] == 1
        answer_probe(state, draw.item.word)
    # no probe is left: an extra item; and if there is none, the card is shown early rather
    # than left (now is closer to the target)
    assert draw_next_item(state, block, at, SETTINGS).reason == "extra"
    draw = draw_next_item(state, block, at, SETTINGS, extra_item_can_be_drawn=False)
    assert (draw.item.word, draw.reason, draw.step) == ("a", "better_early", 3)


def show_extra(state: LaneState, number: int) -> None:
    """Log the showing of an extra item in the block "b1"."""
    extra = {"part_of_speech": "NOUN", "gloss": "meaning"}
    extra |= {"with_reveal_probability": 0.7, "pool_size": 50}
    line = {"kind": "item_shown", "time": START.isoformat(), "block": "b1", "item": "extra"}
    line |= {"answer_scale": FOUR_BUTTON_SCALE, "with_reveal": False, "probe": False}
    state.apply(line | {"showing": f"x{number}", "word": f"extra{number}", "extra": extra})


def test_extra_items_have_no_limit_and_only_a_missing_filler_ends_the_wait():
    """With a clock that stands still a failed card never falls due: an extra item is asked
    for however many were shown."""
    state = state_with([tracked("a", "A")])
    block = state.blocks["b1"]
    answer_card(state, "a", Grade.AGAIN, 0.0)
    for shown in range(60):
        draw = draw_next_item(state, block, START, SETTINGS)
        assert (draw.reason, draw.step) == ("extra", 2)
        assert draw.candidates["extra_items_shown"] == shown and draw.candidates["waiting"] == 1
        show_extra(state, shown)
    assert len(state.extra_words) == 60
    # the service found no word for another one: the block ends and the card says why
    draw = draw_next_item(state, block, START, SETTINGS, extra_item_can_be_drawn=False)
    assert (draw.reason, draw.step) == (None, 5)
    (left,) = cards_left(state, block, START, SETTINGS)
    assert left["reason"] == "no_spacer_before_due"
    assert not hasattr(SETTINGS, "extra_items_per_block")


# ---- one item ahead: the item after the one on show is decided before its answer ---------


def answer_showing(state: LaneState, showing: str, taps: tuple[str, str], at: datetime) -> None:
    """Answer the card on show `showing` with `taps` at `at` (its showing was logged)."""
    word = state.showings[showing].word
    answered = {"kind": "card_answer", "block": "b1", "showing": showing, "word": word}
    answered |= {"answer_scale": FOUR_BUTTON_SCALE, "answer": taps[0], "self_grade": taps[1]}
    grade = card_grade(*taps)
    review_fields = card_review(grade, state.words[word].memory, (at - START).total_seconds())
    state.apply(answered | {"screens": []} | review_fields)


def log_draw(state: LaneState, draw, number: int) -> str:
    """Log the showing a draw names in the block "b1" (an extra item for an extra's draw)."""
    if draw.item is None:
        show_extra(state, number)
        return f"x{number}"
    return show(state, draw.item.word, draw.item.item, draw.item.probe)


EVERY_ANSWER = [(first, second) for first in FOUR_BUTTON_ANSWERS for second in SECOND_TAPS]


def random_block_state(generator: np.random.Generator) -> LaneState:
    """A block "b1" with one to five cards of lanes A, B and C (some new, some with a memory
    from reviews days before, some with their word's probe due; lane C words read again in
    the next section at a random time) and up to two probe items of lane E."""
    words, memories = [], {}
    for number in range(int(generator.integers(1, 6))):
        lane = "ABC"[int(generator.integers(3))]
        probe_days = 0.0 if generator.random() < 0.3 else 3.0
        if lane == "A":
            words.append(tracked(f"c{number}", lane, probe_days=probe_days))
        else:
            words.append(tracked(f"c{number}", lane, "lead", probe_days, lead_sections=0))
        if generator.random() < 0.6:  # answered before: due, better early or left
            first_at = START - timedelta(days=float(generator.uniform(0.5, 20.0)))
            memory, _ = review(None, Grade.GOOD, first_at, 0.80, 0.5)
            if generator.random() < 0.5:
                again_at = first_at + timedelta(hours=float(generator.uniform(1.0, 48.0)))
                memory, _ = review(memory, Grade.GOOD, again_at, 0.80, 0.5)
            memories[f"c{number}"] = memory
    for number in range(int(generator.integers(0, 3))):
        words.append(
            tracked(f"p{number}", "E", probe_days=0.0 if generator.random() < 0.6 else 3.0)
        )
    state = state_with(words)
    block = state.blocks["b1"]
    for word, memory in memories.items():
        state.words[word].memory = memory
    for word in state.words.values():
        if word.lane == "C" and generator.random() < 0.7:
            block.reading_review_returns[word.word] = float(generator.uniform(30.0, 1800.0))
    return state


def test_the_item_after_a_card_on_show_is_the_same_for_every_answer_to_it():
    """Random blocks (`random_block_state`) answered with random taps on a clock that moves by
    seconds, and now and then by hours or days. At every decision made while a card is on
    show, unanswered, the item decided is compared with what the ordinary rule gives at that
    moment once the card is answered, for each of the eight answers: the draw of step 1 is
    the same card; a card sent ahead as better early is better early (and not waiting)
    whatever the answer; and a filler or such a card is decided only when no answer would
    leave another card showable."""
    seen = Counter()
    for seed in range(300):
        generator = np.random.default_rng(seed)
        state = random_block_state(generator)
        block = state.blocks["b1"]
        at = START
        for number in range(60):
            on_show = block.on_show()
            if on_show is None:  # the block's start, or after a card with nothing ahead
                draw = draw_next_item(state, block, at, SETTINGS)
                if draw.reason is None:
                    break
                log_draw(state, draw, number)
                continue
            if block.ahead() is None:
                draw = draw_item_after(state, block, at, SETTINGS, generator.random() < 0.9)
                if on_show.item == ITEM_CARD:
                    for taps in EVERY_ANSWER:
                        answered = copy.deepcopy(state)
                        answer_showing(answered, on_show.id, taps, at)
                        answered_block = answered.blocks["b1"]
                        ordinary = draw_next_item(answered, answered_block, at, SETTINGS)
                        if draw is not None and draw.step == 1:
                            assert (ordinary.item.word, ordinary.reason, ordinary.step) == (
                                draw.item.word,
                                draw.reason,
                                1,
                            )
                        else:
                            assert ordinary.step != 1
                        if draw is not None and draw.reason == "better_early_ahead":
                            items = block_items(answered, answered_block, at, SETTINGS)
                            (card,) = [item for item in items if item.word == draw.item.word]
                            assert card.early and not card.waiting
                    case = "step 1" if draw and draw.step == 1 else draw and draw.reason
                    seen[case] += 1
                if draw is not None and draw.reason is not None:
                    log_draw(state, draw, number)
                elif on_show.item != ITEM_CARD:  # nothing more for now: the block ends here
                    break
            step = float(generator.integers(1, 40))
            if generator.random() < 0.05:
                step += float(generator.choice([3600.0, 6 * 3600.0, 3 * 86400.0]))
            at += timedelta(seconds=step)
            if on_show.item == ITEM_CARD:
                answer_showing(state, on_show.id, EVERY_ANSWER[generator.integers(8)], at)
            elif on_show.item == ITEM_PROBE:
                probe = {"kind": "probe_answer", "showing": on_show.id, "word": on_show.word}
                probe |= {"answer_scale": FOUR_BUTTON_SCALE, "answer": "known"}
                state.apply(probe | {"self_grade": None, "screens": []})
            else:
                extra = {"kind": "extra_answer", "showing": on_show.id, "observation": None}
                extra |= {"answer_scale": FOUR_BUTTON_SCALE, "answer": "known"}
                state.apply(extra | {"self_grade": None, "screens": []})
    # every case was met, many times
    cases = ("step 1", "better_early_ahead", "spacer_ahead", "extra_ahead", None)
    assert min(seen[case] for case in cases) > 20


def test_a_card_on_show_is_held_back_whatever_its_answer_and_a_filler_follows_it():
    state = state_with([tracked("a", "A"), tracked("e", "E", probe_days=3.0)])
    block = state.blocks["b1"]
    show(state, "a")  # a new card on show: not answered, no memory yet
    (card,) = [item for item in block_items(state, block, START, SETTINGS) if item.word == "a"]
    assert (card.showable, card.waiting, card.left_because) == (False, False, "spacing")
    # no other card: an extra item, since the probe is not due (probe times are measured)
    draw = draw_item_after(state, block, START, SETTINGS)
    assert (draw.item, draw.reason, draw.step) == (None, "extra_ahead", 2)
    assert draw.candidates["probes_due"] == 0
    # its probe due: the probe item, before any extra item
    state.words["e"].probe_due = START
    draw = draw_item_after(state, block, START, SETTINGS)
    assert (draw.item.word, draw.reason, draw.step) == ("e", "spacer_ahead", 2)
    # no probe due and no extra item: nothing is decided before the card's answer
    state.words["e"].probe_due = START + timedelta(days=3)
    assert draw_item_after(state, block, START, SETTINGS, extra_item_can_be_drawn=False) is None
    # deciding ahead of an answer needs the card to be held back by spacing
    with pytest.raises(ValueError, match="spacing"):
        draw_after_card_on_show(state, block, START, replace(SETTINGS, items_between_showings=0))


def test_a_card_better_early_is_sent_ahead_before_any_filler_unless_it_is_due_soon():
    state = state_with([tracked("a", "A"), tracked("b", "A"), tracked("e", "E", probe_days=0.0)])
    block = state.blocks["b1"]
    failed, _ = review(None, Grade.AGAIN, START, 0.80, 0.5)
    memory, _ = review(failed, Grade.GOOD, START + timedelta(seconds=40), 0.80, 0.5)
    state.words["b"].memory = memory
    show(state, "a")  # a new card on show, not answered yet
    now = memory.due - timedelta(minutes=8)  # "b" is better early, not due within the minute
    draw = draw_item_after(state, block, now, SETTINGS)
    assert (draw.item.word, draw.reason, draw.step) == ("b", "better_early_ahead", 3)
    assert draw.candidates["better_early"] == 1 and draw.candidates["probes_due"] == 1
    # due within the minute, it waits for its time as by the ordinary rule: a filler first
    draw = draw_item_after(state, block, memory.due - timedelta(seconds=30), SETTINGS)
    assert (draw.item.word, draw.reason, draw.step) == ("e", "spacer_ahead", 2)


def test_after_a_filler_on_show_the_ordinary_rule_decides_and_skips_the_probe_on_show():
    state = state_with([tracked("a", "A")] + [tracked(e, "E", probe_days=0.0) for e in "ef"])
    block = state.blocks["b1"]
    answer_card(state, "a", Grade.AGAIN, 0.0)
    shown = show(state, "e", ITEM_PROBE)  # a probe item on show, not answered yet
    draw = draw_item_after(state, block, START, SETTINGS)
    assert draw == draw_next_item(state, block, START, SETTINGS)
    # the card waits (spacing): the other due probe fills it, never the one on show again
    assert (draw.item.word, draw.reason, draw.step) == ("f", "spacer", 2)
    assert draw.candidates["probes_due"] == 1
    assert block.on_show().id == shown and block.ahead() is None
    show(state, "f", ITEM_PROBE)
    assert (block.on_show().word, block.ahead().word) == ("e", "f")


def test_a_block_end_drops_the_item_held_ahead_from_the_block():
    state = state_with([tracked("a", "A"), tracked("b", "A")])
    block = state.blocks["b1"]
    answer_card(state, "a", Grade.GOOD, 0.0)
    on_show, ahead = show(state, "b"), show(state, "a")  # the second never reached the screen
    end = {"kind": "block_end", "time": START.isoformat(), "block": "b1", "showings": 2}
    state.apply(end | {"reason": "left_by_reader", "cards_left": []})
    assert [showing.id for showing in block.showings] == ["s1", on_show]
    assert state.showings[ahead].withdrawn and not state.showings[on_show].withdrawn
    assert block.on_show().id == on_show and block.ahead() is None
    # a count that is not the items' is an error: more than were logged, or a finished one
    for showings in (4, 0):
        other = state_with([tracked("a", "A")])
        answer_card(other, "a", Grade.GOOD, 0.0)
        with pytest.raises(ValueError, match="on screen"):
            other.apply(end | {"reason": "left_by_reader", "showings": showings})


def test_a_word_whose_readings_are_reviews_is_judged_at_its_next_reading():
    """The same memory state in two words; one is read 600 seconds into the next section."""
    state = state_with(
        [tracked("b", "B", "lead", lead_sections=0), tracked("c", "C", "lead", lead_sections=0)]
    )
    start = {"kind": "block_start", "time": START.isoformat(), "block": "b2", "book": "story"}
    start |= {"chapter": 1, "seed": "5", "expected_return_seconds": 1800.0}
    start |= {"trigger": "section_end"}
    returns = [{"word": "c", "first_occurrence_eojeol": 250, "seconds": 600.0}]
    state.apply(start | {"reading_review_returns": returns})
    block = state.blocks["b2"]
    assert (block.return_seconds("b"), block.return_seconds("c")) == (1800.0, 600.0)
    failed, _ = review(None, Grade.AGAIN, START, 0.80, 0.5)
    memory, _ = review(failed, Grade.GOOD, START + timedelta(seconds=40), 0.80, 0.5)
    state.words["b"].memory = state.words["c"].memory = memory
    now = memory.due - timedelta(minutes=8)
    told, untold = (card_item(state.words[word], block, now, SETTINGS) for word in "cb")
    assert untold.timing.return_seconds == 1800.0 and untold.early
    assert untold.timing.recall_at_return == recall_at(memory, now + timedelta(seconds=1800))
    assert told.timing.return_seconds == 600.0 and not told.early
    assert told.left_because == "closer_after_reading"
    assert told.timing.recall_at_return == recall_at(memory, now + timedelta(seconds=600))
    assert told.timing.recall_now == untold.timing.recall_now > 0.80
    assert abs(told.timing.recall_now - 0.80) >= abs(told.timing.recall_at_return - 0.80)
    assert abs(untold.timing.recall_now - 0.80) < abs(untold.timing.recall_at_return - 0.80)
    # read late enough in the section, now is closer for that word too
    block.reading_review_returns["c"] = 1200.0
    assert card_item(state.words["c"], block, now, SETTINGS).early
    # read before it is due: due after its next opportunity
    block.reading_review_returns["c"] = 60.0
    assert card_item(state.words["c"], block, now, SETTINGS).left_because == "due_after_return"


def test_a_card_due_within_the_minute_that_nothing_can_space_is_left_with_its_own_reason():
    """A card that is not due yet, due within the waiting window and not better early: with
    no probe to fill the wait the block ends, and the card says so."""
    state = state_with([tracked("a", "A"), tracked("e", "E", probe_days=0.0)])
    block = state.blocks["b1"]
    block.expected_return_seconds = 45.0  # a return so soon that it is closer to the target
    answer_card(state, "a", Grade.AGAIN, 0.0)
    block.showings.clear()  # as if the card had been failed in an earlier block
    now = START + timedelta(seconds=1)
    card = card_item(state.words["a"], block, now, SETTINGS)
    assert card.timing.standing == "closer_after_reading"
    assert (card.waiting, card.early, card.left_because) == (True, False, "no_spacer_before_due")
    assert draw_next_item(state, block, now, SETTINGS).reason == "spacer"  # the probe fills it
    state.words["e"].probe_done = True
    assert draw_next_item(state, block, now, SETTINGS).reason == "extra"
    assert draw_next_item(state, block, now, SETTINGS, False).reason is None
    not_waited_for = replace(SETTINGS, seconds_worth_waiting=10.0)
    card = card_item(state.words["a"], block, now, not_waited_for)
    assert (card.waiting, card.left_because) == (False, "closer_after_reading")


def test_no_cap_a_failed_card_stays_in_the_block_until_the_eighth_failure_sets_it_aside():
    state = state_with([tracked("a", "A"), tracked("b", "A"), tracked("c", "A")])
    block = state.blocks["b1"]
    assert SETTINGS.leech_failures_per_block == 8
    assert not hasattr(SETTINGS, "showings_per_card_per_block")
    seconds = 0.0
    for failures in range(1, 8):
        answer_card(state, "a", Grade.AGAIN, seconds)
        answer_card(state, "b", Grade.GOOD, seconds + 1)
        answer_card(state, "c", Grade.GOOD, seconds + 2)
        seconds += 40.0
        now = START + timedelta(seconds=seconds)
        card = card_item(state.words["a"], block, now, SETTINGS)
        # failed up to seven times, shown up to seven times: due, and showable all the same
        assert block.card_failures("a") == failures == len(block.finished_cards("a"))
        assert (card.standing, card.showable, card.left_because) == ("due", True, None)
        draw = draw_next_item(state, block, now, SETTINGS)
        assert (draw.item.word, draw.reason, draw.candidates["set_aside"]) == ("a", "due", 0)
    # a card that is passed is left by its schedule, however often it was shown
    assert block.card_failures("b") == 0 and len(block.finished_cards("b")) == 7
    assert card_item(state.words["b"], block, now, SETTINGS).left_because == "due_after_return"

    memory_before = state.words["a"].memory
    answer_card(state, "a", Grade.AGAIN, seconds)  # the eighth failure
    failed = state.words["a"].memory
    assert failed != memory_before
    for at in (seconds, seconds + 30.0, seconds + 600.0):  # not due yet, due soon, long due
        now = START + timedelta(seconds=at)
        leech = card_item(state.words["a"], block, now, SETTINGS)
        assert leech.left_because == "leech" and leech.timing.due == failed.due
        assert not (leech.showable or leech.waiting or leech.early)  # it calls no fillers
        draw = draw_next_item(state, block, now, SETTINGS)
        assert (draw.item, draw.reason, draw.step) == (None, None, 5)
        assert draw.candidates["waiting"] == 0 and draw.candidates["set_aside"] == 1
    left = {card["word"]: card for card in cards_left(state, block, now, SETTINGS)}
    assert (left["a"]["reason"], left["a"]["can_be_shown"]) == ("leech", False)
    assert (left["a"]["showings_in_block"], left["a"]["failures_in_block"]) == (8, 8)
    assert left["a"]["due"] == failed.due.isoformat()
    assert (left["b"]["reason"], left["b"]["failures_in_block"]) == ("due_after_return", 0)
    # a higher threshold lets it in again: the rule is the count, nothing else
    patient = replace(SETTINGS, leech_failures_per_block=9)
    waited_for = card_item(state.words["a"], block, now, patient)
    assert (waited_for.waiting, waited_for.left_because) == (True, "spacing")

    # the next block: the memory and the due time are as the last failure left them, the
    # count starts afresh, and the card is due and shown
    start = {"kind": "block_start", "time": now.isoformat(), "block": "b2", "book": "story"}
    start |= {"chapter": 1, "seed": "5", "expected_return_seconds": 1800.0}
    state.apply(start | {"trigger": "section_end", "reading_review_returns": []})
    following = state.blocks["b2"]
    assert state.words["a"].memory == failed and following.card_failures("a") == 0
    card = card_item(state.words["a"], following, now, SETTINGS)
    assert (card.standing, card.showable, card.left_because) == ("due", True, None)
    assert draw_next_item(state, following, now, SETTINGS).item.word == "a"


def test_the_leech_count_is_of_failures_after_corrections_and_good_answers_do_not_count():
    state = state_with([tracked("a", "A"), tracked("b", "A"), tracked("c", "A")])
    block = state.blocks["b1"]
    seconds = 0.0
    for grade in [Grade.AGAIN, Grade.GOOD] * 7 + [Grade.AGAIN]:  # fifteen showings, 8 failed
        assert card_item(state.words["a"], block, START, SETTINGS).left_because != "leech"
        answer_card(state, "a", grade, seconds)
        seconds += 40.0
    assert len(block.finished_cards("a")) == 15 and block.card_failures("a") == 8
    now = START + timedelta(seconds=seconds)
    assert card_item(state.words["a"], block, now, SETTINGS).left_because == "leech"
    # the last failure is corrected to Good: seven failures stand, and the card is no leech
    last = block.finished_cards("a")[-1]
    before = last.card_answer["memory_before"]
    at = datetime.fromisoformat(last.card_answer["time"])
    corrected, _ = review(CardMemory.from_dict(before), Grade.GOOD, at, 0.80, 0.5)
    correction = {"kind": "answer_correction", "block": "b1", "showing": last.id, "word": "a"}
    correction |= {"item": ITEM_CARD, "correction": "c1", "answer_scale": FOUR_BUTTON_SCALE}
    correction |= {"answer": "known", "self_grade": "known"}
    state.apply(correction | {"grade": "GOOD", "memory_after": corrected.to_dict()})
    assert block.card_failures("a") == 7
    passed = card_item(state.words["a"], block, now, SETTINGS)
    assert passed.left_because == passed.standing == "closer_after_reading"  # the schedule's
    # the line that set it aside is a record: it names the card in the block, nothing more
    set_aside = {"kind": "card_set_aside", "time": now.isoformat(), "block": "b1", "word": "a"}
    state.apply(set_aside | {"failures": 8})
    assert block.set_aside == {"a"} and block.card_failures("a") == 7


def test_lines_of_a_retired_scale_give_their_grade_memory_and_times_and_nothing_else():
    """The log as a conversion leaves the lines of the old formats: what was pressed stays
    in them under the keys of their time, the scale is named, and the state reads from them
    that the item was shown and finished, a card's grade and memory, and the screen times."""
    state = state_with([tracked("a", "A"), tracked("e", "E", probe_days=0.0)])
    block = state.blocks["b1"]
    shown = {"kind": "item_shown", "time": START.isoformat(), "block": "b1", "item": "card"}
    old = {"answer_scale": THREE_BUTTON_SCALE}
    recall = {"answer_scale": RECALL_SCALE}
    screens = {"screens": [{"duration_ms": 1500}, {"duration_ms": 2500}]}
    state.apply(shown | old | {"showing": "s1", "word": "a", "format": "first_meeting"})
    answered = {"kind": "card_answer", "block": "b1", "showing": "s1", "word": "a"} | screens
    answered |= {"format": "first_meeting", "answer": "know", "self_grade": "match"}
    state.apply(answered | old | {"recalled": None} | card_review(Grade.GOOD))
    state.apply(shown | recall | {"showing": "s2", "word": "a", "format": "recall"})
    answered = {"kind": "card_answer", "block": "b1", "showing": "s2", "word": "a"} | screens
    answered |= {"format": "recall", "answer": None, "self_grade": None, "recalled": "knew"}
    state.apply(answered | recall | card_review(Grade.GOOD, state.words["a"].memory, 50.0))
    first, second = block.showings
    assert (first.answer_scale, second.answer_scale) == (THREE_BUTTON_SCALE, RECALL_SCALE)
    for showing in (first, second):
        assert showing.done and showing.grade == Grade.GOOD and showing.seconds_on_screen == 4.0
        assert (showing.answer, showing.self_grade) == (None, None)  # not read, not mapped
        assert not hasattr(showing, "format") and not hasattr(showing, "recalled")
    assert state.words["a"].memory.last_review == START + timedelta(seconds=50)
    # a correction of then: the grade and the memory are taken, the taps are not
    correction = {"kind": "answer_correction", "block": "b1", "showing": "s2", "word": "a"}
    correction |= {"item": ITEM_CARD, "correction": "s2-correction-1", "field": "recalled"}
    correction |= {"old": "knew", "new": "did_not_know", "format": "recall"} | recall
    correction |= {"answer": None, "self_grade": None, "recalled": "did_not_know"}
    state.apply(correction | card_review(Grade.AGAIN))
    assert (second.answer, second.grade) == (None, Grade.AGAIN)
    assert block.card_failures("a") == 1
    assert state.words["a"].memory.to_dict() == card_review(Grade.AGAIN)["memory_after"]
    # a probe and an extra item of then: the probe is done, the extra word is never drawn again
    probe = {"kind": "item_shown", "time": START.isoformat(), "block": "b1", "item": ITEM_PROBE}
    state.apply(probe | old | {"showing": "s3", "word": "e", "format": "quick_check"})
    probed = {"kind": "probe_answer", "showing": "s3", "word": "e"} | screens | old
    state.apply(probed | {"answer": "new", "verified": False, "self_grade": None})
    assert state.words["e"].probe_done and state.showings["s3"].answer is None
    extra = {"kind": "item_shown", "time": START.isoformat(), "block": "b1", "item": ITEM_EXTRA}
    extra |= {"extra": {"part_of_speech": "NOUN", "gloss": "meaning", "verified": True}}
    state.apply(extra | old | {"showing": "s4", "word": "x", "format": "quick_check"})
    assert state.extra_words == {"x"} and state.extra_items == {}
    answered = {"kind": "extra_answer", "showing": "s4", "word": "x"} | screens | old
    state.apply(answered | {"answer": "know", "self_grade": "match", "observation": "o1"})
    assert state.showings["s4"].done and state.showings["s4"].observation == "o1"
    # a line that names no scale, or one this code does not know, is an error
    with pytest.raises(KeyError, match="answer_scale"):
        state.apply(shown | {"showing": "s5", "word": "a", "format": "first_meeting"})
    with pytest.raises(ValueError, match="unknown answer scale 'thumbs'"):
        state.apply(shown | {"showing": "s5", "word": "a", "answer_scale": "thumbs"})


def test_lines_from_the_time_of_the_cap_replay_and_their_settings_are_read_by_nothing():
    """The log as it was written while a block had a cap on showings and on extra items:
    the two settings in `block_start` and `assignment`, and "cap" as a reason at the end."""
    old_settings = {"showings_per_card_per_block": 3, "extra_items_per_block": 20}
    old_settings |= {"probe_verified_share": 0.3}
    state = LaneState()
    assignment = {"kind": "assignment", "time": START.isoformat(), "book": "story", "chapter": 1}
    word = tracked("a", "A") | {"probe_verified": True}  # a draw of then, read by nothing
    state.apply(assignment | {"words": [word], "settings": old_settings})
    start = {"kind": "block_start", "time": START.isoformat(), "block": "b1", "book": "story"}
    start |= {"chapter": 0, "seed": "99", "expected_return_seconds": 1800.0}
    start |= {"trigger": "section_end", "reading_review_returns": []}
    state.apply(start | {"settings": old_settings})
    assert not hasattr(state.words["a"], "probe_verified")
    for seconds in (0.0, 40.0, 80.0):
        answer_card(state, "a", Grade.AGAIN, seconds)
    block = state.blocks["b1"]
    now = START + timedelta(seconds=200)
    capped = {"word": "a", "reason": "cap", "can_be_shown": False, "showings_in_block": 3}
    end = {"kind": "block_end", "time": now.isoformat(), "block": "b1", "showings": 3}
    state.apply(end | {"reason": "cards_left_for_after_the_reading", "cards_left": [capped]})
    assert block.ended and block.card_failures("a") == 3
    # under the rule of today the same card would be waited for: only spacing holds it back
    card = card_item(state.words["a"], block, now, SETTINGS)
    assert (card.waiting, card.left_because) == (True, "spacing")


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


def test_a_line_of_an_unknown_kind_is_an_error_and_record_only_kinds_change_nothing():
    state = state_with([tracked("a", "A")])
    before = (dict(state.blocks), dict(state.showings), set(state.assigned_sections))
    for kind in sorted(RECORD_ONLY_KINDS):
        state.apply({"id": kind, "kind": kind, "time": START.isoformat()})
    assert (dict(state.blocks), dict(state.showings), set(state.assigned_sections)) == before
    with pytest.raises(ValueError, match="unknown kind 'first_answer'"):
        state.apply({"id": "x", "kind": "first_answer", "time": START.isoformat()})


def test_an_item_flag_line_is_taken_and_changes_nothing_but_its_own_key():
    state = state_with([tracked("a", "A")])
    showing = show(state, "a")
    before = (dict(state.blocks), dict(state.showings), dict(state.words))
    line = {"id": "f", "kind": "item_flag", "time": START.isoformat(), "showing": showing}
    state.apply(line | {"flag": f"{showing}-flag-1", "flagged": True, "note": "odd"})
    assert (dict(state.blocks), dict(state.showings), dict(state.words)) == before
    assert state.flag_keys == {f"{showing}-flag-1"}


def card_repair(state: LaneState, word: str, **changes) -> dict:
    """A `card_repair` line of `word` that changes nothing but `changes`."""
    tracked_word = state.words[word]
    line = {"id": "r", "kind": "card_repair", "time": (START + timedelta(days=1)).isoformat()}
    line |= {"word": word, "word_after": word, "gloss": tracked_word.gloss, "closed": False}
    line |= {"memory_after": tracked_word.memory.to_dict() if tracked_word.memory else None}
    return line | changes


def test_a_repair_replaces_the_memory_and_the_meaning_and_can_start_the_card_again():
    state = state_with([tracked("a", "A"), tracked("b", "A")])
    answer_card(state, "a", Grade.GOOD, 0.0)
    first = state.words["a"].memory
    answer_card(state, "a", Grade.AGAIN, 40.0)
    untouched = state.words["b"]
    state.apply(card_repair(state, "a", memory_after=first.to_dict(), gloss="its own"))
    assert (state.words["a"].memory, state.words["a"].gloss) == (first, "its own")
    state.apply(card_repair(state, "a", memory_after=None))
    assert state.words["a"].memory is None and state.words["b"] == untouched
    for _ in range(SETTINGS.items_between_showings):  # it was shown in this block already
        show_other(state)
    assert ("a", ITEM_CARD, "new") in showable(state, START + timedelta(days=1))


def test_a_repair_can_give_the_card_another_word_in_its_place():
    state = state_with([tracked(word, "A") for word in "abc"])
    answer_card(state, "b", Grade.GOOD, 0.0)
    memory = state.words["b"].memory
    state.apply(card_repair(state, "b", word_after="b2"))
    assert list(state.words) == ["a", "b2", "c"]
    assert (state.words["b2"].word, state.words["b2"].memory) == ("b2", memory)
    assert [showing.word for showing in state.showings.values()] == ["b2"]
    answer_card(state, "b2", Grade.GOOD, 5000.0)  # and it goes on under its new name
    assert state.blocks["b1"].finished_cards("b2") == list(state.showings.values())
    with pytest.raises(ValueError, match="used word"):
        state.apply(card_repair(state, "a", word_after="c"))


def test_a_repair_that_renames_a_word_renames_it_in_its_blocks_too():
    state = state_with([tracked("a", "C", "lead", lead_sections=0), tracked("b", "A")])
    block = state.blocks["b1"]
    block.reading_review_returns.update({"a": 60.0, "b": 90.0})
    state.apply({"kind": "card_set_aside", "block": "b1", "word": "a"})
    state.apply(card_repair(state, "a", word_after="a2"))
    assert block.set_aside == {"a2"}
    assert block.reading_review_returns == {"a2": 60.0, "b": 90.0}
    assert block.return_seconds("a2") == 60.0


def test_a_repair_cannot_give_a_card_a_word_that_was_an_extra_item():
    state = state_with([tracked("a", "A")])
    show_other(state)
    (extra,) = state.extra_words
    with pytest.raises(ValueError, match="used word"):
        state.apply(card_repair(state, "a", word_after=extra))
    assert "a" in state.words


def test_a_closed_card_is_never_shown_again_nor_counted_as_left():
    state = state_with([tracked("a", "A", probe_days=0.0), tracked("b", "A", probe_days=0.0)])
    answer_card(state, "a", Grade.AGAIN, 0.0)
    state.apply(card_repair(state, "a", closed=True, memory_after=None))
    later = START + timedelta(days=1)
    assert [word for word, _, _ in showable(state, later)] == ["b"]
    left = left_over(state, state.blocks["b1"], later)
    assert left == {"probes": 1, "due_cards": 0, "new_cards": 1}


def test_a_card_waiting_for_its_answer_cannot_be_repaired():
    state = state_with([tracked("a", "A")])
    show(state, "a")
    with pytest.raises(ValueError, match="on show"):
        state.apply(card_repair(state, "a"))


def test_a_correction_line_replaces_the_taps_the_grade_and_the_memory_of_a_card():
    state = state_with([tracked("a", "A"), tracked("e", "E", probe_days=0.0)])
    four = {"answer_scale": FOUR_BUTTON_SCALE}
    answered = {"kind": "card_answer", "block": "b1", "showing": show(state, "a"), "word": "a"}
    answered |= four | {"answer": "known", "self_grade": "known", "screens": []}
    state.apply(answered | card_review(Grade.GOOD))
    good = state.words["a"].memory
    block = state.blocks["b1"]
    later = START + timedelta(seconds=30)
    assert card_item(state.words["a"], block, later, SETTINGS).standing == "due_after_return"

    corrected = card_review(Grade.AGAIN)  # the same review, graded Again
    correction = {"kind": "answer_correction", "block": "b1", "showing": "s1", "word": "a"}
    correction |= {"item": ITEM_CARD, "correction": "s1-correction-1", "field": "self_grade"}
    correction |= {"old": "known", "new": "unknown", "answer": "known", "self_grade": "unknown"}
    correction |= four
    state.apply(correction | corrected | {"time": (START + timedelta(seconds=20)).isoformat()})
    showing = state.showings["s1"]
    assert (showing.answer, showing.self_grade) == ("known", "unknown")
    assert showing.grade == Grade.AGAIN and showing.with_reveal
    assert showing.corrections == {"s1-correction-1"} and showing.done
    memory = state.words["a"].memory
    assert memory.to_dict() == corrected["memory_after"] and memory.due < good.due
    assert memory.last_review == good.last_review  # the review's own time, not the correction's
    # the block goes on from the corrected state: the failed card is to be shown again
    assert card_item(state.words["a"], block, later, SETTINGS).standing == "better_early"

    # a probe item's correction changes its logged first tap and nothing else
    answer_probe(state, "e")
    correction = {"kind": "answer_correction", "showing": "s2", "word": "e", "item": ITEM_PROBE}
    correction |= {"correction": "s2-correction-1", "answer": "guess", "self_grade": None} | four
    state.apply(correction)
    probed = state.showings["s2"]
    assert (probed.answer, probed.self_grade, probed.grade) == ("guess", None, None)
    assert not probed.with_reveal
    assert state.words["e"].memory is None and state.words["e"].probe_done
