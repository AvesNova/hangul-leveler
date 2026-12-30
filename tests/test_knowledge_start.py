"""A card's first memory from what the learner model knew, and readings as part of a review."""

import json
import math
from datetime import UTC, datetime, timedelta

import pytest

from leveler.scheduling.fsrs7 import Grade, MemoryState, initial_state, next_state, retrievability
from leveler.scheduling.knowledge_start import KnowledgeStart, after_untapped_reading

START = KnowledgeStart(0.4, 1.5, 0.9, 2.0)  # made-up numbers
NOW = datetime(2026, 12, 20, 9, 0, tzinfo=UTC)


def test_the_first_stability_by_hand():
    # read without a lookup 3 times in 4: logit = ln 3
    state = START.first_state(Grade.GOOD, 0.75)
    plain = initial_state(Grade.GOOD)
    assert state.stability == pytest.approx(plain.stability * math.exp(0.4) * 3**1.5)
    assert state.stability_fast == pytest.approx(0.8 * state.stability)
    assert state.difficulty == plain.difficulty
    failed = START.first_state(Grade.AGAIN, 0.75)
    assert failed.stability == pytest.approx(
        initial_state(Grade.AGAIN).stability * math.exp(0.9) * 3**2.0
    )


def test_a_word_that_looked_easier_starts_stronger_and_sure_forecasts_are_held_back():
    stabilities = [START.first_state(Grade.HARD, q).stability for q in (0.05, 0.4, 0.9)]
    assert stabilities == sorted(stabilities)
    assert START.first_state(Grade.GOOD, 1.0) == START.first_state(Grade.GOOD, 0.99)
    with pytest.raises(ValueError, match="chance"):
        START.first_state(Grade.GOOD, 1.1)


def test_the_four_numbers_are_read_from_a_file_with_exactly_them(tmp_path):
    path = tmp_path / "card_start.json"
    path.write_text(json.dumps(vars(START)))
    assert KnowledgeStart.load(path) == START
    for wrong in ({"passed_shift": 1.0}, {**vars(START), "failed_slope": "0.5"}):
        path.write_text(json.dumps(wrong))
        with pytest.raises(ValueError):
            KnowledgeStart.load(path)


def test_a_reading_applied_to_a_card():
    state = MemoryState(5.0, 6.0, 4.0)
    read_at = NOW + timedelta(days=4)
    recall = retrievability(state, 4.0)
    share = 0.8 * recall / (0.2 + 0.8 * recall)
    reviewed = next_state(state, 4.0, Grade.GOOD)
    after, clock = after_untapped_reading(state, NOW, read_at)
    # on a log scale the stability goes `share` of the way
    assert math.log(after.stability / 5.0) == pytest.approx(
        share * math.log(reviewed.stability / 5.0)
    )
    assert after.difficulty == pytest.approx(6.0 + share * (reviewed.difficulty - 6.0))
    assert (clock - NOW) / timedelta(days=4) == pytest.approx(share)
    assert 5.0 < after.stability < reviewed.stability
    # it helps, less than a whole review does
    day_ten = NOW + timedelta(days=10)
    without = retrievability(state, 10.0)
    with_reading = retrievability(after, (day_ten - clock) / timedelta(days=1))
    assert without < with_reading < retrievability(reviewed, 6.0)


def test_a_reading_counts_0_8_of_a_review_when_the_word_was_surely_recalled():
    # right after a review the recall is 1: the share is a itself
    state = initial_state(Grade.GOOD)
    _, clock = after_untapped_reading(state, NOW, NOW + timedelta(seconds=10))
    assert (clock - NOW).total_seconds() == pytest.approx(8.0, abs=0.01)
    with pytest.raises(ValueError, match="before"):
        after_untapped_reading(state, NOW, NOW - timedelta(seconds=1))
