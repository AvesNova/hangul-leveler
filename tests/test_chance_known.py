"""When the memory of a word says what the reader knows, and when the learner model does."""

from datetime import timedelta

import pytest

from leveler.scheduling.fsrs7 import Grade
from leveler.study.chance_known import counted_from, recall_now, with_memories
from leveler.study.word_memory import WordEvent, WordMemory, word_memory
from study_lines import NOW, PLAIN_START, ZONE

HOUR = timedelta(hours=1)
DAY = 24 * HOUR
FOUR_IN_THE_MORNING = NOW + 18 * HOUR  # in Seoul; NOW is 10:00 there
AGAIN, HARD, GOOD, UNTAPPED = Grade.AGAIN, Grade.HARD, Grade.GOOD, None


def memory_of(*events) -> WordMemory:
    """The memory after events (time after NOW, grade)."""
    events = [
        WordEvent("word", f"event-{number}", NOW + after, grade, "card")
        for number, (after, grade) in enumerate(events)
    ]
    return word_memory(events, {("word", "event-0"): 0.4}, PLAIN_START)


@pytest.mark.parametrize(
    ("events", "counted"),
    [
        ([(0 * DAY, GOOD)], 0),
        ([(0 * DAY, HARD)], 0),  # guess then known, or a lookup that was just checking
        ([(0 * DAY, GOOD), (3 * DAY, AGAIN)], 0),  # a later failure lowers the recall, no more
        ([(0 * DAY, AGAIN)], None),
        ([(0 * DAY, AGAIN), (2 * DAY, AGAIN), (5 * DAY, AGAIN)], None),
        ([(0 * DAY, AGAIN), (HOUR, GOOD)], None),  # the meaning was just shown
        ([(0 * DAY, AGAIN), (HOUR, GOOD), (2 * DAY, AGAIN)], None),
        ([(0 * DAY, AGAIN), (HOUR, GOOD), (2 * DAY, HARD), (3 * DAY, GOOD)], 2),
        ([(0 * DAY, AGAIN), (2 * DAY, AGAIN), (2 * DAY + HOUR, GOOD)], 2),
        ([(0 * DAY, AGAIN), (2 * DAY, UNTAPPED)], None),
        ([(0 * DAY, AGAIN), (2 * DAY, UNTAPPED), (4 * DAY, GOOD)], 2),
    ],
)
def test_a_memory_counts_from_its_first_pass_on_another_day_than_a_failed_first_sight(
    events, counted
):
    memory = memory_of(*events)
    expected = None if counted is None else memory.steps[counted].event
    assert counted_from(memory, ZONE) is expected


def test_the_study_day_begins_at_four_in_the_readers_time_zone():
    until_four = FOUR_IN_THE_MORNING - NOW
    second = timedelta(seconds=1)
    just_before = memory_of((0 * DAY, AGAIN), (until_four - second, GOOD))  # past midnight
    at_four = memory_of((0 * DAY, AGAIN), (until_four, GOOD))
    assert counted_from(just_before, ZONE) is None
    assert counted_from(at_four, ZONE) is at_four.steps[1].event
    # a few seconds apart, and two study days
    around = memory_of((until_four - second, AGAIN), (until_four + second, GOOD))
    assert counted_from(around, ZONE) is around.steps[1].event
    # the same moments in London: 19:00, the evening of one day
    assert counted_from(around, "Europe/London") is None


def test_the_chance_known_is_the_recall_of_a_memory_that_counts_and_else_the_models():
    memories = {
        "passed": memory_of((0 * DAY, GOOD)),
        "failed": memory_of((0 * DAY, AGAIN)),
        "passed the same day": memory_of((0 * DAY, AGAIN), (HOUR, GOOD)),
        "passed later": memory_of((0 * DAY, AGAIN), (2 * DAY, GOOD)),
    }
    words, now = ("never seen", *memories), NOW + 4 * DAY
    model = [0.11, 0.12, 0.13, 0.14, 0.15]
    chances = with_memories(model, words, memories, now, ZONE)
    recall = {word: recall_now(memory, now) for word, memory in memories.items()}
    assert chances.tolist() == [0.11, recall["passed"], 0.13, 0.14, recall["passed later"]]
    assert recall["failed"] > 0.13 and recall["passed the same day"] > 0.14  # the memories claim it
