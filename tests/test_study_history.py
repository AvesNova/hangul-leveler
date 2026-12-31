"""The state of the study blocks, folded line by line from the log as it grows, against the state
folded from the whole log at once (`app/study_logs.py: StudyHistory`)."""

import random
from datetime import timedelta

import pytest

from leveler.app.study_logs import StudyHistory
from leveler.stored import FoldedLog, append_jsonl
from leveler.study import state as study_state
from leveler.study.state import StudyState
from study_lines import FAIL, NOW, PASS, StudyLog

BLOCKS = 30
ITEMS_A_BLOCK = 12
KINDS = {value for name, value in vars(study_state).items() if name.startswith("KIND_")}


def invented_log() -> StudyLog:
    """A month of blocks with every kind of line: words tested, held back, taught, reviewed and
    dropped; answers corrected, cards repaired in every way, items flagged or never shown."""
    draw = random.Random(5)
    log, words = StudyLog(), [f"word{number}" for number in range(60)]
    log.write("carried_over", NOW, earlier_log="earlier.jsonl")
    repaired = 0
    for number in range(BLOCKS):
        at, block = NOW + timedelta(days=number), f"block{number}"
        log.start(block, at, seed=number)
        for place in range(ITEMS_A_BLOCK):
            at += timedelta(seconds=10)
            state = log.state
            word = draw.choice([word for word in words if word not in state.closed])
            action = "review" if word in state.cards else "test"
            if action == "test" and word in state.tests and not state.tests[word][-1].passed:
                action = "teach"
            held = draw.random() < 0.2 if action == "test" else None
            item = log.show(word, action, at, block, held=held)
            answer = draw.choice([PASS, FAIL])
            dropped = action == "review" and draw.random() < 0.15
            log.answer(item, answer, at, dropped=dropped)
            shown = state.items[item]
            if shown.with_reveal and draw.random() < 0.5:
                log.write("first_sight", at, word=word, event=shown.event_id,
                          read_without_lookup=draw.random())  # fmt: skip
            if draw.random() < 0.2:
                taps = {"answer": FAIL, "self_grade": FAIL if shown.with_reveal else None}
                graded = {"grade": "AGAIN", "dropped": False} if shown.with_reveal else {}
                log.write("answer_correction", at, item=item, word=word,
                          correction=f"{item}-1", **taps, **graded)  # fmt: skip
            if draw.random() < 0.1:
                log.write("item_flag", at, item=item, word=word, flag=f"{item}-flag-{place}")
        shown_only = len(log.state.blocks[block].items)
        if number % 2:
            log.show(draw.choice(words), "test", at, block)  # held by the page, never on screen
        log.write("block_end", at, block=block, reason="time_up", items=shown_only)
        if number % 3 == 0 and log.state.cards:
            word, card = draw.choice(sorted(log.state.cards.items()))
            way = ("renamed", "answer left out", "closed")[repaired % 3]
            repaired += 1
            log.write(
                "card_repair", at, word=word,
                word_after=f"{word}-renamed" if way == "renamed" else word, gloss="another",
                answers_left_out=[card.answers[0].id] if way == "answer left out" else [],
                closed=way == "closed",
            )  # fmt: skip
    return log


@pytest.fixture(scope="module")
def log() -> StudyLog:
    return invented_log()


def folded(path) -> FoldedLog[StudyHistory]:
    return FoldedLog(path, StudyHistory, StudyHistory.take)


def test_the_invented_log_holds_every_kind_of_line_and_every_kind_of_word(log):
    assert {line["kind"] for line in log.lines} == KINDS
    state = log.state
    assert all((state.cards, state.dropped, state.closed, state.tests, state.first_sights))
    assert any(item.left_out for item in state.items.values()) and state.flag_keys


def test_the_state_built_step_by_step_is_that_of_the_whole_log(log, tmp_path):
    path = tmp_path / "study_blocks.jsonl"
    growing, history = folded(path), None
    draw, waiting = random.Random(1), list(log.lines)
    while waiting:
        # some lines come through the process itself, others from elsewhere, one or a few at once
        if draw.random() < 0.5:
            growing.append(waiting.pop(0))
        else:
            for _ in range(min(draw.randint(1, 4), len(waiting))):
                append_jsonl(path, waiting.pop(0))
        now = growing.current()
        assert history in (None, now)  # the same one goes on
        history = now
        if draw.random() < 0.1:
            assert vars(history.state) == vars(StudyState.from_log(path))
    assert vars(history.state) == vars(StudyState.from_log(path)) == vars(log.state)
    assert history.lines == log.lines


def test_the_state_at_a_moment_stands_still_while_the_log_grows(log, tmp_path):
    growing = folded(tmp_path / "study_blocks.jsonl")
    kept = []
    for count, line in enumerate(log.lines, start=1):
        growing.append(line)
        if count % 40 == 0:
            kept.append((count, growing.current().state_after(count)))
    history = growing.current()
    for count, snapshot in kept:
        assert vars(snapshot) == vars(StudyState.from_lines(log.lines[:count]))
        assert vars(history.state_after(count)) == vars(snapshot)  # asked for afterwards


def test_a_snapshot_shares_nothing_that_a_later_line_changes(log):
    state = StudyState.from_lines(log.lines)
    copied = state.snapshot()
    assert vars(copied) == vars(state)
    ours, theirs = (
        {id(item) for item in one.items.values()}
        | {id(part) for name in ("cards", "blocks") for part in getattr(one, name).values()}
        | {id(card) for card, _ in one.dropped.values()}
        | {id(item.corrections) for item in one.items.values()}
        | {id(value) for value in vars(one).values()}
        for one in (state, copied)
    )
    assert not ours & theirs
    # and is one state in itself: an item is the same object wherever it is held
    for item in [i for block in copied.blocks.values() for i in block.items]:
        assert item is copied.items[item.id]
    for card in [*copied.cards.values(), *(card for card, _ in copied.dropped.values())]:
        assert all(answer is copied.items[answer.id] for answer in card.answers)
    assert all(test is copied.items[test.id] for tests in copied.tests.values() for test in tests)


def test_lines_are_counted_by_their_time_also_when_the_clock_was_set_back():
    history = StudyHistory()
    for minutes in (0, 5, 3):
        at = NOW + timedelta(minutes=minutes)
        history.take({"id": "x", "kind": "carried_over", "time": at.isoformat()})
    counts = [history.lines_until(NOW + timedelta(minutes=m)) for m in (-1, 0, 4, 5)]
    assert counts == [0, 1, 2, 3]
