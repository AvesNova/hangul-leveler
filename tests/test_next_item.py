"""What a block shows next and when it ends, on made-up words: the pure half of the study blocks."""

import random
from collections import Counter
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from leveler.scheduling.card_memory import scheduled
from leveler.scheduling.fsrs7 import Grade, initial_state, next_state
from leveler.study.answer_times import FIRST_GUESS
from leveler.study.new_work import Candidates, pick_new_work
from leveler.study.next_item import (
    END,
    ITEM,
    LONGEST_OVERRUN_SECONDS,
    WAIT,
    cards_today,
    next_item,
    pool_capacity,
    starts_in_time,
    taught_soon,
)
from leveler.study.settings import StudySettings
from study_lines import FAIL, NOW, PASS, ZONE, StudyLog, due_card, numbers_of

DAY = timedelta(days=1)
WORDS = [f"word {number}" for number in range(40)]


def decide(log, block, numbers=None, asked=None, at=NOW, words=WORDS, **kinds):
    numbers = numbers or numbers_of(words, log, at, **kinds)
    asked = np.ones(len(numbers.words), dtype=bool) if asked is None else asked
    return next_item(log.state, block, numbers, asked, at, block.settings)


def over_seeds(log, count=300, **kinds):
    """The decisions of the same block under `count` seeds."""
    block = log.state.blocks["b"]
    decisions = []
    for seed in range(count):
        block.start["seed"] = str(seed)
        decisions.append(decide(log, block, **kinds))
    return decisions


# ---- the rule for new work --------------------------------------------------------------------


def candidates(teaching, gain, frequency, ranked=None, seconds=10.0):
    count = len(gain)
    return Candidates(
        np.array(teaching, dtype=bool), np.full(count, 0.5), np.array(gain, dtype=float),
        np.full(count, seconds), np.ones(count, dtype=bool) if ranked is None else ranked,
        np.array(frequency, dtype=float),
    )  # fmt: skip


def test_the_rule_picks_the_best_and_logs_the_chance_of_its_random_part():
    generator = np.random.default_rng(1)
    rule = candidates([False] * 3, [1, 3, 2], [6, 1, 3])
    picks = [pick_new_work(rule, 0.05, generator) for _ in range(20_000)]
    chances = {pick.index: pick.chance for pick in picks}
    assert chances == pytest.approx({0: 0.05 * 0.6, 1: 0.95 + 0.05 * 0.1, 2: 0.05 * 0.3})
    shares = Counter(pick.index for pick in picks)
    for index, chance in chances.items():
        assert shares[index] / len(picks) == pytest.approx(chance, abs=0.006)
    assert np.mean([pick.by_random_part for pick in picks]) == pytest.approx(0.05, abs=0.006)


def test_random_tests_are_a_share_of_the_new_work_and_never_all_of_it():
    generator = np.random.default_rng(1)
    rule = candidates([True, False], [3, 1], [0, 1])
    picks = [pick_new_work(rule, 0.05, generator) for _ in range(5000)]
    assert {(pick.index, pick.chance, pick.by_random_part) for pick in picks} == {
        (0, 0.95, False), (1, 0.05, True),
    }  # fmt: skip
    assert pick_new_work(candidates([], [], []), 0.05, generator) is None
    only_random = candidates([False], [3], [1], ranked=np.array([False]))
    assert pick_new_work(only_random, 0.05, generator) is None
    assert pick_new_work(only_random, 1.0, generator).by_random_part  # to stand between showings


# ---- length -----------------------------------------------------------------------------------


def test_an_item_starts_only_if_it_brings_the_end_closer():
    assert starts_in_time(10, 5) and not starts_in_time(10, 4.9)
    # nothing may be expected to run over by more than half a minute
    assert starts_in_time(100, 70) and not starts_in_time(100, 69)


def play(log, block, words, take, answers, clock=NOW):
    """The whole block with one item decided ahead, as the page plays it."""
    state = log.state

    def decide_ahead():
        while block.ahead() is None:
            decision = decide(log, block, at=clock, words=words)
            if decision.kind == WAIT:
                return True
            if decision.kind == END:
                return block.on_show() is not None
            log.show(
                decision.word, decision.action, clock, reason=decision.reason,
                held=decision.hold_back["held"] if decision.hold_back else None,
                forecast={"chance_known": 0.4, "read_without_lookup": 0.5},
            )  # fmt: skip
        return True

    while decide_ahead():
        item = block.on_show()
        clock += timedelta(seconds=take(item))
        card = state.cards.get(item.word)
        passed = answers(item)
        memory = None
        if card is not None:
            before = log.schedule[item.word]
            elapsed = (clock - before.last_review).total_seconds() / 86400
            after = next_state(before.state, elapsed, Grade.GOOD if passed else Grade.AGAIN)
            memory = scheduled(after, clock, 0.8, 0.5)
        log.answer(item.id, PASS if passed else FAIL, clock, take(item), memory)
    return clock


@pytest.mark.parametrize("due", [0, 20, 200])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_block_ends_close_to_the_length_that_was_chosen(due, seed):
    draws = random.Random(seed)
    log = StudyLog()
    for number in range(due):
        log.card(f"card {number}", due_card(NOW))
    block = log.start(minutes=10, seed=seed)
    lengths = {}

    def take(item):
        return lengths.setdefault(item.id, draws.uniform(2, 10))

    words = [*(f"new {n}" for n in range(300)), *(f"card {n}" for n in range(due))]
    play(log, block, words, take, lambda _: draws.random() < 0.7)
    over = block.seconds_spent() - 600
    # near the end it may be too late for a new word: then it ends a little earlier
    assert (-10 if due else -40) <= over <= LONGEST_OVERRUN_SECONDS
    actions = Counter(item.action for item in block.items)
    if due == 200:  # more than fits: nothing new
        assert actions["review"] == len(block.items)
    if due == 20:
        assert {f"card {n}" for n in range(20)} <= {item.word for item in block.items}
        assert actions["test"] > 0
    if due == 0:
        assert actions["teach"] > 0


def test_near_the_end_the_next_item_is_decided_from_the_expected_answer():
    log = StudyLog()
    block = log.start(minutes=1)
    log.show("word 0")
    # a test is expected to take 4 s, and another one may start with 2 s left
    block.start["chosen_seconds"] = 6
    held = decide(log, block)
    assert (held.kind, held.action, held.seen["left_seconds"]) == (ITEM, "test", 2)
    block.start["chosen_seconds"] = 5.9
    assert (decide(log, block).kind, decide(log, block).reason) == (END, "time_up")
    # that was by the expected seconds: the answer decides
    log.answer(block.on_show().id, PASS, seconds=1)
    assert decide(log, block).kind == ITEM
    block.start["chosen_seconds"] = 2.9
    assert (decide(log, block).kind, decide(log, block).reason) == (END, "time_up")


@pytest.mark.parametrize("due", [0, 100])
@pytest.mark.parametrize("seed", range(5))
def test_with_slow_answers_one_item_at_most_starts_after_the_time_is_up(due, seed):
    draws = random.Random(seed)
    log = StudyLog()
    for number in range(due):
        log.card(f"card {number}", due_card(NOW))
    block = log.start(minutes=5, seed=seed)
    lengths = {}

    def take(item):  # one answer in three is left open for longer than is counted
        return lengths.setdefault(item.id, draws.choice([3, 6, 90]))

    words = [*(f"new {n}" for n in range(100)), *(f"card {n}" for n in range(due))]
    play(log, block, words, take, lambda _: draws.random() < 0.7)
    spent, starts = 0.0, []
    for item in block.items:
        starts.append(spent)
        spent += item.counted_seconds
    assert all(item.done for item in block.items)
    assert sum(start >= 300 for start in starts) <= 1
    # two answers of 60 s, less what was left at the least when the last item was decided
    before, last = (
        FIRST_GUESS.test if item.action == "test" else FIRST_GUESS.card_showing
        for item in block.items[-2:]
    )
    assert spent - 300 <= 120 - before - last / 2


def test_a_slow_answer_to_the_last_but_one_item_is_followed_by_the_item_held():
    log = StudyLog()
    block = log.start(minutes=1)
    block.start["chosen_seconds"] = 6
    on_show = log.show("word 0")
    held = decide(log, block)
    item = log.show(held.word, held.action)
    log.answer(on_show, PASS, seconds=60)
    assert block.on_show().id == item  # it starts after the time is up, and nothing after it
    assert (decide(log, block).kind, decide(log, block).reason) == (END, "time_up")
    log.answer(item, PASS, seconds=60)
    assert (decide(log, block).kind, decide(log, block).reason) == (END, "time_up")
    assert block.seconds_spent() - 6 == 120 - FIRST_GUESS.test - FIRST_GUESS.test / 2


# ---- cards that were started --------------------------------------------------------------------


def test_reviews_come_on_the_day_they_are_due_and_no_other():
    log = StudyLog()
    log.card("word 0", due_card(NOW - DAY))
    log.card("word 1", due_card(NOW + timedelta(hours=8)))  # later today
    log.card("word 2", due_card(NOW + DAY))
    block = log.start()
    today = cards_today(log.state, numbers_of(WORDS, log), NOW, ZONE, block.settings)
    assert {card.word for card in today.due} == {"word 0", "word 1"} and not today.repeats
    assert all(card.seconds >= FIRST_GUESS.card_showing for card in today.due)


def test_a_backlog_is_ordered_by_value_per_second_and_leaves_no_room_for_new_work():
    log = StudyLog()
    for number in range(30):
        log.card(f"word {number}", due_card(NOW))
    log.start(minutes=2)
    value = np.zeros(40)
    value[:30] = np.random.default_rng(1).permutation(30)
    decisions = over_seeds(log, 50, value=value)
    assert {d.reason for d in decisions} == {"due_by_value"}
    assert {d.word for d in decisions} == {f"word {int(np.argmax(value))}"}
    # with time for all of them value plays no part
    log.state.blocks["b"].start["chosen_seconds"] = 3600
    decisions = over_seeds(log, 300, value=value)
    reviews = [d for d in decisions if d.action == "review"]
    assert {d.reason for d in reviews} == {"due"} and len({d.word for d in reviews}) > 5
    assert any(d.action == "test" for d in decisions)


def failed_card(log, word, minutes_ago, others, memory=None):
    """The word failed in the block so long ago, with `others` items after it."""
    at = NOW - timedelta(minutes=minutes_ago)
    log.answer(log.show(word, "review", at), FAIL, at, memory=memory)
    for number in range(others):
        log.test(f"filler {number}", PASS, at)


@pytest.mark.parametrize(("others", "back"), [(0, False), (1, False), (2, True)])
def test_a_failed_card_comes_back_after_two_other_items(others, back):
    log = StudyLog()
    log.card("word 0", due_card(NOW - DAY))
    log.start()
    failed_card(log, "word 0", 3, others)
    words = [*WORDS, "filler 0", "filler 1"]
    decisions = over_seeds(log, words=words)
    assert any(d.word == "word 0" for d in decisions) == back
    if back:
        repeats = [d for d in decisions if d.word == "word 0"]
        assert {d.reason for d in repeats} == {"repeat"}
        assert len(repeats) / len(decisions) == pytest.approx(0.75, abs=0.08)
        assert repeats[0].chance == 0.75


def learning(minutes_until_due, fails=3):
    """A memory in its first day that FSRS wants back in about so many minutes."""
    state = initial_state(Grade.AGAIN)
    for grade in (*[Grade.AGAIN] * (fails - 1), Grade.GOOD):
        state = next_state(state, 1 / 1440, grade)
    memory = scheduled(state, NOW, 0.8, 0.5)
    return scheduled(
        state, NOW + timedelta(minutes=minutes_until_due) - (memory.due - NOW), 0.8, 0.5
    )


def test_a_card_that_fsrs_wants_in_four_minutes_waits_four_minutes():
    log = StudyLog()
    log.card("word 0", due_card(NOW - DAY))
    log.start()
    failed_card(log, "word 0", 3, 2, learning(4))
    words = [*WORDS, "filler 0", "filler 1"]
    assert all(d.word != "word 0" for d in over_seeds(log, words=words))
    later = NOW + timedelta(minutes=4, seconds=1)
    assert any(d.word == "word 0" for d in over_seeds(log, words=words, at=later))


def test_a_card_wanted_after_the_end_closes_the_block_once():
    log = StudyLog()
    log.card("word 0", due_card(NOW - DAY))
    block = log.start(minutes=5)
    failed_card(log, "word 0", 1, 2, learning(7))
    words = [*WORDS, "filler 0", "filler 1"]
    assert all(d.word != "word 0" for d in over_seeds(log, words=words))  # the end is far
    block.start["chosen_seconds"] = block.seconds_spent() + 14
    decisions = over_seeds(log, words=words)
    closing = [d for d in decisions if d.word == "word 0"]
    assert closing and {d.reason for d in closing} == {"end_of_block"}
    # shown for that reason and passed: not a second time in this block
    item = log.show("word 0", "review", reason="end_of_block")
    log.answer(item, PASS, seconds=1, memory=learning(7))
    for number in range(2):
        log.test(f"filler {number}", PASS)
    block.start["chosen_seconds"] = block.seconds_spent() + 14
    assert all(d.word != "word 0" for d in over_seeds(log, words=words))


def test_a_waiting_card_is_shown_early_only_when_nothing_else_is_left():
    log = StudyLog()
    log.card("word 0", due_card(NOW - DAY))
    log.start()
    failed_card(log, "word 0", 3, 2, learning(4))
    words = ["word 0", "filler 0", "filler 1"]
    nothing_new = np.zeros(3, dtype=bool)
    decision = decide(log, log.state.blocks["b"], asked=nothing_new, words=words)
    assert (decision.word, decision.reason) == ("word 0", "early")


# ---- new work -----------------------------------------------------------------------------------


def teaches(log, words=WORDS, **kinds):
    gain = np.ones(len(words))
    gain[:3] = [30, 20, 10]  # of the pool, worth more than any test
    decisions = over_seeds(log, 60, words=words, gain=gain, **kinds)
    return {d.word for d in decisions if d.action == "teach"}


def ends(log, **kinds):
    """The reasons the block ends for, now, over seeds that do not go on."""
    return {(d.kind, d.reason) for d in over_seeds(log, 30, **kinds) if d.kind != ITEM}


def pool_block(minutes=15.0, **settings):
    log = StudyLog()
    log.start("before", NOW - DAY)
    for number in range(3):
        log.test(f"word {number}", FAIL, NOW - DAY, block="before", held=False)
    log.end("before", NOW - DAY)
    log.start(minutes=minutes, **settings)
    return log


def test_words_of_the_pool_are_taught_best_first_and_others_are_tested():
    decisions = over_seeds(pool_block(), 200)
    best = [d for d in decisions if not d.by_random_part]
    assert {(d.action, d.word) for d in best} == {("teach", "word 0")} and len(best) > 175
    gain = np.linspace(2, 1, 40)
    gain[:3] = 0.001
    decisions = over_seeds(pool_block(), 400, gain=gain)
    best = Counter((d.action, d.word) for d in decisions).most_common(1)[0][0]
    assert best == ("test", "word 3")
    random_part = [d for d in decisions if d.by_random_part]
    assert 5 <= len(random_part) <= 40 and {d.action for d in random_part} == {"test"}


def test_a_word_with_a_memory_is_taught_without_a_test():
    log = StudyLog()
    log.start()
    rates = np.ones(40)
    rates[0] = 1000  # the random part draws it if it may
    decisions = over_seeds(log, 300, remembered=["word 0"], rates=rates)
    assert {d.action for d in decisions if d.word == "word 0"} == {"teach"}
    seen = decisions[0].seen
    assert (seen["remembered"], seen["pool"]) == (1, 0)
    # by the same value per second as the pool, and only when it fits
    gain = np.linspace(2, 1, 40)
    gain[0] = 1e-6
    best = [d for d in over_seeds(pool_block(), 100, remembered=["word 0"], gain=gain)]
    assert "word 0" not in {d.word for d in best if not d.by_random_part}


def test_only_a_word_that_could_be_taught_soon_is_tested():
    numbers = SimpleNamespace(
        teaching=SimpleNamespace(per_second=np.array([5.0, 3.0, 1.0, 9.0, 9.0])),
        value_once_failed=np.array([0.0, 0.0, 0.0, 4.0, 2.0]),
    )
    waiting = np.array([True, True, True, False, False])

    def tested(capacity):
        return taught_soon(numbers, waiting, capacity)[3:].tolist()

    assert tested(0.9) == [False, False]
    assert tested(1) == [False, False]  # the one place is worth 5 to another word
    assert tested(2) == [True, False]  # the second place is worth 3
    assert tested(3) == [True, True]
    assert tested(4) == [True, True]  # a place is free


def test_a_new_card_must_fit_into_the_block():
    assert teaches(pool_block()) == {"word 0"}
    assert teaches(pool_block(minutes=0.5)) == set()  # no time for its repeats
    assert {d.action for d in over_seeds(pool_block(minutes=0.5), 60)} == {"test"}


def test_a_new_card_must_fit_on_every_coming_day():
    def with_a_full_day(day, cards):
        log = pool_block(daily_commitment_minutes=15)
        for number in range(cards):
            log.card(f"card {number}", due_card(NOW + timedelta(days=day)))
        return log

    words = [*WORDS, *(f"card {n}" for n in range(200))]
    assert teaches(with_a_full_day(10, 60), words=words) == {"word 0"}
    assert teaches(with_a_full_day(10, 155), words=words) == set()  # 155 reviews of 6 s: over 900 s
    assert teaches(with_a_full_day(25, 155), words=words) == {"word 0"}  # beyond the look-ahead


def test_a_word_with_a_memory_must_fit_on_every_coming_day():
    def decisions(cards):
        log = StudyLog()
        log.start("before", NOW - DAY)
        log.end("before", NOW - DAY)
        for number in range(cards):
            log.card(f"card {number}", due_card(NOW + timedelta(days=10)))
        log.start(daily_commitment_minutes=15)
        words = [*WORDS, *(f"card {n}" for n in range(200))]
        gain = np.ones(len(words))
        gain[0] = 30  # worth more than any test
        return over_seeds(log, 60, words=words, gain=gain, remembered=["word 0"])

    assert "word 0" in {d.word for d in decisions(60) if d.action == "teach"}
    full = decisions(155)  # 155 reviews of 6 s on one day: over 900 s
    assert not [d for d in full if d.action == "teach"]
    assert full[0].seen["remembered"] == 1 and full[0].seen["pool_that_fits_coming_days"] == 0


def test_cards_started_in_the_block_count_for_the_next_one():
    log = pool_block(daily_commitment_minutes=0.2)
    log.state.blocks["b"].start["chosen_seconds"] = 900
    # twelve seconds a day: a card's own second day fits, but not on top of others
    assert teaches(log) == {"word 0"}
    for number in range(8):
        log.answer(log.show(f"taught {number}", "teach"), FAIL)
    assert teaches(log, words=[*WORDS, *(f"taught {n}" for n in range(8))]) == set()


@pytest.mark.parametrize("known", ["resting", "held back", "card", "closed", "not askable"])
def test_who_is_never_picked_as_the_best(known):
    log = StudyLog()
    log.start("before", NOW - DAY)
    asked = np.ones(40, dtype=bool)
    if known == "resting":
        log.test("word 0", PASS, NOW - DAY, block="before", held=False)
    elif known == "held back":
        log.test("word 0", FAIL, NOW - DAY, block="before", held=True)
    elif known in ("card", "closed"):
        log.card("word 0", due_card(NOW + 5 * DAY))
        if known == "closed":
            log.write(
                "card_repair", NOW, word="word 0", word_after="word 0", gloss="g",
                answers_left_out=[], closed=True,
            )  # fmt: skip
    else:
        asked[0] = False
    log.end("before", NOW - DAY)
    log.start()
    rates = np.ones(40)
    rates[0] = 1000  # the random part draws it if it may
    decisions = over_seeds(log, 300, asked=asked, rates=rates)
    drawn = [d for d in decisions if d.word == "word 0"]
    assert all(d.by_random_part for d in drawn)
    assert bool(drawn) == (known in ("resting", "held back"))
    assert Counter(d.word for d in decisions).most_common(1)[0][0] == "word 1"


def test_a_held_back_word_is_tested_first_when_its_time_is_over():
    log = StudyLog()
    log.start("before", NOW - 22 * DAY)
    log.test("word 9", FAIL, NOW - 22 * DAY, block="before", held=True)
    log.end("before", NOW - 22 * DAY)
    log.start()
    decisions = over_seeds(log, 20)
    assert {(d.word, d.action, d.reason) for d in decisions} == {
        ("word 9", "test", "held_back_over")
    }
    assert decisions[0].hold_back is None  # the coin was tossed once


def test_a_word_is_not_asked_again_before_its_answer_is_in_the_numbers():
    log = StudyLog()
    log.start("before", NOW - 30 * DAY)
    log.test("word 0", PASS, NOW - 30 * DAY, block="before")
    log.end("before", NOW - 30 * DAY)
    log.start()
    stale = numbers_of(WORDS, log, NOW - 31 * DAY)
    assert decide(log, log.state.blocks["b"], stale).word != "word 0"
    fresh = numbers_of(WORDS, log, NOW)
    assert over_seeds(log, 1, numbers=fresh)[0].word == "word 0"


def test_one_failed_test_in_ten_is_held_back_and_the_coin_is_logged():
    log = StudyLog()
    log.start()
    decisions = over_seeds(log, 3000)
    coins = [d.hold_back for d in decisions]
    assert all(c["held"] == (c["draw"] < 0.1) and c["days"] == 21 for c in coins)
    assert np.mean([c["held"] for c in coins]) == pytest.approx(0.1, abs=0.02)


def test_the_same_seed_makes_the_same_choice_and_items_differ():
    log = pool_block()
    block = log.state.blocks["b"]
    assert decide(log, block) == decide(log, block)
    assert decide(log, block).kind == ITEM
    assert len({d.hold_back["draw"] for d in over_seeds(pool_block(), 200, gain=np.r_[
        np.full(3, 1e-6), np.ones(37)]) if d.hold_back}) > 150  # fmt: skip


def test_due_cards_are_shown_when_there_is_no_new_work_to_mix_them_with():
    log = StudyLog()
    log.card("word 0", due_card(NOW))
    log.start()
    decisions = over_seeds(log, 50, asked=np.zeros(40, dtype=bool))
    assert {(d.word, d.reason, d.chance) for d in decisions} == {("word 0", "due", 1.0)}


def test_the_logged_chance_is_how_often_the_item_comes():
    log = StudyLog()
    for number in range(3):
        log.card(f"word {number}", due_card(NOW - DAY))
    log.start(minutes=4)
    failed_card(log, "word 0", 3, 2)
    decisions = over_seeds(log, 4000, words=[*WORDS, "filler 0", "filler 1"])
    came = Counter((d.word, d.chance) for d in decisions)
    for (word, chance), times in came.items():
        assert times / 4000 == pytest.approx(chance, abs=0.025), word
    assert {d.reason for d in decisions} >= {"repeat", "due", "best_first"}


# ---- what the pool has room for, and why a block ends ---------------------------------------


def test_the_capacity_of_the_pool_by_hand():
    settings = StudySettings(daily_commitment_minutes=10, days_until_taught=2, days_ahead=4)
    new_card = np.array([40.0, 20.0, 10.0, 5.0, 5.0])
    # one new card on each of the days 1 and 2 costs 40, 60, 30, 15 seconds on days 1 to 4
    free = np.zeros(4)
    assert pool_capacity(free, new_card, settings) == pytest.approx(2 * 600 / 60)
    busy = np.array([0.0, 0.0, 570.0, 0.0])
    assert pool_capacity(busy, new_card, settings) == pytest.approx(2 * 30 / 30)
    assert pool_capacity(np.full(4, 700.0), new_card, settings) == 0


def test_words_are_not_tested_for_a_pool_that_cannot_be_taught():
    def with_reviews(cards):
        log = pool_block(daily_commitment_minutes=15)
        for number in range(cards):
            log.card(f"card {number}", due_card(NOW + timedelta(days=10)))
        return log

    words = [*WORDS, *(f"card {n}" for n in range(200))]
    assert any(d.word == "word 3" for d in over_seeds(with_reviews(0), 60, words=words, gain=np.r_[
        np.full(3, 1e-6), np.ones(237)]))  # fmt: skip
    full = with_reviews(155)
    assert ends(full, words=words) == {("end", "coming_days_full")}
    assert not [d for d in over_seeds(full, 200, words=words) if d.kind == ITEM]
    seen = over_seeds(full, 1, words=words)[0].seen
    assert seen["pool"] == 3 and seen["pool_capacity"] == 0


def test_a_block_with_nothing_to_show_says_so():
    log = StudyLog()
    log.start()
    assert ends(log, asked=np.zeros(40, dtype=bool)) == {("end", "nothing_to_show")}


def test_a_wanted_card_that_was_just_shown_is_parted_from_itself_by_tests():
    log = StudyLog()
    log.card("word 0", due_card(NOW - DAY))
    for number in range(155):  # no room for new work on a coming day
        log.card(f"card {number}", due_card(NOW + timedelta(days=10)))
    log.start(daily_commitment_minutes=15)
    failed_card(log, "word 0", 3, 0)
    words = [*WORDS, *(f"card {n}" for n in range(155)), "filler 0", "filler 1"]
    decisions = over_seeds(log, words=words)
    assert {(d.action, d.reason, d.by_random_part) for d in decisions} == {
        ("test", "between_repeats", True)
    }
    for number in range(2):
        log.test(f"filler {number}", PASS)
    assert {(d.word, d.reason) for d in over_seeds(log, words=words)} == {("word 0", "repeat")}


def test_the_distance_holds_over_two_blocks_of_one_sitting():
    log = StudyLog()
    log.card("word 0", due_card(NOW - DAY))
    log.start("before", NOW - timedelta(minutes=5))
    log.answer(log.show("word 0", "review", block="before"), FAIL)
    log.end("before")
    log.start()
    assert all(d.word != "word 0" for d in over_seeds(log, 50))
    long_ago = StudyLog()
    long_ago.card("word 0", due_card(NOW - DAY))
    long_ago.start("before", NOW - timedelta(minutes=40))
    at = NOW - timedelta(minutes=30)
    long_ago.answer(long_ago.show("word 0", "review", at, "before"), FAIL, at)
    long_ago.end("before", at)
    long_ago.start()
    assert any(d.word == "word 0" for d in over_seeds(long_ago, 50))


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_reviews_are_spread_over_the_block_among_the_new_work(seed):
    draws = random.Random(seed)
    log = StudyLog()
    for number in range(35):
        log.card(f"card {number}", due_card(NOW))
    block = log.start(minutes=15, seed=seed)
    words = [*(f"new {n}" for n in range(300)), *(f"card {n}" for n in range(35))]
    play(log, block, words, lambda _: draws.uniform(4, 8), lambda _: draws.random() < 0.75)
    quarter = np.array_split([item.shown["reason"] for item in block.items], 4)
    due = [np.sum(np.isin(part, ["due", "due_by_value"])) for part in quarter]
    new = [np.sum(np.isin(part, ["best_first", "random_test"])) for part in quarter]
    assert sum(due) == 35 and min(due) >= 3 and max(due) <= 20
    assert min(new[:3]) >= 3


def test_cards_for_the_end_and_the_last_due_cards_come_mixed():
    log = StudyLog()
    for number in range(20):
        log.card(f"closing {number}", due_card(NOW - DAY))
    for number in range(8):
        log.card(f"card {number}", due_card(NOW))
    block = log.start(minutes=6)
    at = NOW - timedelta(minutes=1)
    for number in range(20):
        log.answer(log.show(f"closing {number}", "review", at), PASS, at, 6, learning(15, 2))
    block.start["chosen_seconds"] = block.seconds_spent() + 260
    words = [f"{kind} {n}" for kind, count in (("closing", 20), ("card", 8)) for n in range(count)]
    decisions = over_seeds(log, 1000, words=words)
    came = Counter(d.reason for d in decisions)
    seen = decisions[0].seen
    share = seen["repeat_seconds"] / (seen["repeat_seconds"] + seen["due_seconds"])
    assert came["end_of_block"] / 1000 == pytest.approx(share, abs=0.05)
    assert came["due"] + came["due_by_value"] == 1000 - came["end_of_block"]
