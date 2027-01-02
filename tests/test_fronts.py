"""The fronts and backs of the study blocks: the draw and its chances, and what a block shows and
logs. Made-up entries only."""

from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pytest

import test_study_numbers
from leveler.app.reader import Reader
from leveler.app.study_blocks import StudyBlocks
from leveler.app.study_replay import replay_block
from leveler.app.study_report import fronts_report, print_replay
from leveler.app.word_fronts import WordFronts
from leveler.study.front_checks import (
    LEAST_WORDS,
    both_kinds_could_come,
    compare_fronts,
    items_with_drawn_front,
    one_over_chance,
)
from leveler.study.fronts import (
    BARE,
    PHRASE,
    Phrase,
    Sense,
    draw_front,
    first_card_front,
    front_of_study_day,
    last_fronts,
)
from leveler.study.settings import StudySettings
from study_lines import FAIL, PASS, ZONE, StudyLog
from test_study_blocks import lines, session  # noqa: F401
from test_study_numbers import LAUGH, reader  # noqa: F401
from test_word_record import EYE, REWRITE, SNOW

FIRST, SECOND = Sense("1", 1, "eat"), Sense("1", 2, "drink")
CHANCES = {"known": 0.8, "unsure": 0.79}


def phrase(text: str, *others: str, sense: Sense = SECOND) -> Phrase:
    return Phrase(text, 0, 2, others, sense)


def drawn(phrases, homonyms=False, shown_last=(), times=4000, first_showing=False, **settings):
    """How often each front came, by its text, and the last front of each text."""
    draws = np.random.default_rng(1)
    fronts = [
        draw_front(
            "먹다", FIRST, phrases, homonyms, shown_last, first_showing,
            lambda word: CHANCES.get(word, 0.0), StudySettings(**settings), draws,
        )
        for _ in range(times)
    ]  # fmt: skip
    return Counter(front.text for front in fronts), {front.text: front for front in fronts}


def test_the_bare_word_is_as_likely_as_each_phrase():
    count, fronts = drawn([phrase("a", "known"), phrase("b", "known"), phrase("c")])
    assert set(count) == {"먹다", "a", "b", "c"}
    for text, front in fronts.items():
        assert front.chance == front.chance_bare == 1 / 4
        assert count[text] / 4000 == pytest.approx(front.chance, abs=0.03)
        assert (front.why, front.qualifying, front.drawn_from) == ("both_kinds", 3, 3)
        assert front.span == "study_day" and front.first_in_span and not front.changed_in_span
    bare, of_phrase = fronts["먹다"], fronts["a"]
    assert (bare.kind, bare.marked, bare.sense) == (BARE, None, FIRST.key())
    assert (of_phrase.kind, of_phrase.marked, of_phrase.sense) == (PHRASE, [0, 2], SECOND.key())
    assert of_phrase.other_words == [{"word": "known", "chance_known": 0.8}]


def test_a_phrase_qualifies_when_each_other_word_is_probably_known():
    phrases = [phrase("a", "known", "unsure"), phrase("b", "nowhere"), phrase("c", "known")]
    assert set(drawn(phrases)[0]) == {"먹다", "c"}
    assert set(drawn(phrases, phrase_words_known=0.7)[0]) == {"먹다", "a", "c"}


def test_without_a_phrase_that_qualifies_the_front_is_bare_and_says_why():
    for homonyms, why in ((False, "no_phrase"), (True, "homonyms_without_phrase")):
        count, fronts = drawn([phrase("a", "unsure")], homonyms, times=50)
        assert set(count) == {"먹다"}
        front = fronts["먹다"]
        assert (front.why, front.chance, front.chance_bare, front.qualifying) == (why, 1.0, 1.0, 0)


def test_a_word_with_homonyms_always_gets_a_phrase():
    count, fronts = drawn([phrase("a"), phrase("b")], homonyms=True, times=500)
    assert set(count) == {"a", "b"}
    for front in fronts.values():
        assert (front.why, front.chance, front.chance_bare) == ("homonyms", 0.5, 0.0)
        assert front.homonyms


def test_the_phrases_shown_last_wait_while_others_are_left():
    phrases = [phrase(text) for text in "abcd"]
    count, fronts = drawn(phrases, True, ["a", "b", "c"], times=50)
    assert set(count) == {"d"} and fronts["d"].chance == 1.0
    assert (fronts["d"].qualifying, fronts["d"].drawn_from) == (4, 1)
    # with too few phrases the one shown longest ago comes back first
    assert set(drawn(phrases[:2], True, ["a", "b", "c"], times=50)[0]) == {"b"}
    assert set(drawn(phrases[:1], True, ["a"], times=50)[0]) == {"a"}


def test_the_bare_word_takes_its_turn_with_the_phrases():
    phrases = [phrase(text) for text in "abcd"]
    count, fronts = drawn(phrases, shown_last=["먹다", "a", "b"], times=400)
    assert set(count) == {"c", "d"}
    for front in fronts.values():
        assert (front.chance, front.chance_bare) == (0.5, 0.0)
        assert (front.why, front.qualifying, front.drawn_from) == ("both_kinds", 4, 2)
    count, fronts = drawn(phrases, shown_last=["a", "b", "c"], times=400)
    assert set(count) == {"먹다", "d"}
    assert all((f.chance, f.chance_bare, f.drawn_from) == (0.5, 0.5, 1) for f in fronts.values())
    # with two fronts they alternate
    count, fronts = drawn(phrases[:1], shown_last=["a", "먹다"], times=50)
    assert set(count) == {"먹다"}
    assert (fronts["먹다"].chance_bare, fronts["먹다"].drawn_from) == (1.0, 0)
    assert set(drawn(phrases[:1], shown_last=["먹다", "a"], times=50)[0]) == {"a"}


def test_a_card_starts_with_a_phrase_of_the_first_listed_sense():
    phrases = [
        phrase("a", sense=FIRST), phrase("b", sense=FIRST), phrase("c"), phrase("d", "unsure"),
    ]  # fmt: skip
    count, fronts = drawn(phrases, first_showing=True)
    assert set(count) == {"먹다", "a", "b"}
    for text, front in fronts.items():
        assert front.chance == front.chance_bare == 1 / 3
        assert count[text] / 4000 == pytest.approx(front.chance, abs=0.03)
        assert (front.why, front.qualifying, front.drawn_from) == ("both_kinds", 3, 2)
    assert {text: front.first_sense_rule for text, front in fronts.items()} == {
        "먹다": "bare", "a": "applied", "b": "applied",
    }  # fmt: skip
    # with homonyms too; and the first sense goes before a phrase not shown lately
    assert set(drawn(phrases, True, times=50, first_showing=True)[0]) == {"a", "b"}
    assert set(drawn(phrases, True, ["a", "b"], times=50, first_showing=True)[0]) == {"b"}


def test_without_a_fitting_phrase_of_the_first_sense_a_card_starts_as_any_showing():
    phrases = [phrase("a", "unsure", sense=FIRST), phrase("b"), phrase("c")]
    count, fronts = drawn(phrases, True, times=100, first_showing=True)
    assert set(count) == {"b", "c"}
    assert all(front.chance == 0.5 for front in fronts.values())
    assert {f.first_sense_rule for f in fronts.values()} == {"no_phrase_of_first_sense"}


def first_card(
    earlier: Phrase | None, phrases, shown_last=(), times=200
) -> tuple[dict, list[dict]]:
    """The front of a test, the phrase `earlier` or the bare word, and fronts of the card that
    starts after it."""
    earlier_phrases = [earlier] if earlier else []
    test = draw_front(
        "먹다", FIRST, earlier_phrases, False, ["먹다"], False, lambda word: 1.0,
        StudySettings(), np.random.default_rng(1),
    ).to_dict()  # fmt: skip
    draws = np.random.default_rng(1)
    how = (lambda word: CHANCES.get(word, 0.0), StudySettings(), draws)
    return test, [first_card_front(test, FIRST, phrases, shown_last, *how) for _ in range(times)]


def test_a_tests_phrase_of_another_sense_gives_way_when_the_card_starts():
    first = [phrase("a", "known", sense=FIRST), phrase("b", sense=FIRST)]
    phrases = [*first, phrase("c"), phrase("d", "unsure", sense=FIRST)]
    test, fronts = first_card(phrases[2], phrases)
    assert test["text"] == "c"
    assert {front["text"] for front in fronts} == {
        "a",
        "b",
    }  # never bare: the kind is not drawn again
    for front in fronts:
        assert front["sense"] == FIRST.key() and front["chance"] == 0.5
        assert (front["qualifying"], front["drawn_from"], front["why"]) == (3, 2, "both_kinds")
        assert front["chance_bare"] == test["chance_bare"]
        assert front["first_sense_rule"] == "applied"
        assert front["changed_in_span"] and not front["first_in_span"]
    assert {front["text"] for front in first_card(phrases[2], phrases, ["c", "a"])[1]} == {"b"}


@pytest.mark.parametrize(
    ("earlier", "others", "rule"),
    [
        (phrase("a", sense=FIRST), [phrase("b", sense=FIRST)], "applied"),
        (None, [phrase("b", sense=FIRST)], "bare"),
        (phrase("c"), [phrase("b", "unsure", sense=FIRST)], "no_phrase_of_first_sense"),
    ],
)
def test_any_other_front_of_a_test_is_kept_when_the_card_starts(earlier, others, rule):
    test, fronts = first_card(earlier, [*([earlier] if earlier else []), *others])
    kept = {"first_in_span": False, "changed_in_span": False, "first_sense_rule": rule}
    assert all(front == {**test, **kept} for front in fronts)


def test_every_other_showing_draws_over_all_senses():
    count, fronts = drawn([phrase("a", sense=FIRST), phrase("b")], times=200)
    assert set(count) == {"먹다", "a", "b"}
    assert {front.first_sense_rule for front in fronts.values()} == {"not_first_showing"}


def test_the_last_fronts_of_a_word_are_read_from_the_log():
    log = StudyLog()
    log.start()
    for word, kind, text in (
        ("w", PHRASE, "a"), ("w", PHRASE, "b"), ("w", BARE, "w"), ("v", PHRASE, "x"),
        ("w", PHRASE, "a"), ("w", PHRASE, "c"),
    ):  # fmt: skip
        log.state.items[log.show(word)].shown["front"] = {"kind": kind, "text": text}
    log.state.items[log.show("w")].shown["front"] = None  # carried over from the earlier log
    assert last_fronts(log.state, "w", 3) == ["c", "a", "w"]
    assert last_fronts(log.state, "w", 1) == ["c"]


def test_a_word_keeps_its_front_in_the_blocks_of_one_study_day():
    log = StudyLog()
    four = datetime(2026, 12, 2, 4, 0, tzinfo=ZoneInfo(ZONE))  # when a study day ends

    def block(name: str, start: datetime, front: dict | None = None, shown=None) -> dict | None:
        """The front the word has in the day of a new block, before `front` is shown in it."""
        opened = log.start(name, start)
        found = front_of_study_day(log.state, opened, "w")
        if front:
            item = log.show("w", at=shown or start, block=name)
            log.state.items[item].shown["front"] = front
            assert front_of_study_day(log.state, opened, "w") == front
        other = log.show("v", at=shown or start, block=name)
        log.state.items[other].shown["front"] = {"text": "another word's"}
        return found

    minutes = lambda count: timedelta(minutes=count)  # noqa: E731
    assert block("morning", four - timedelta(hours=18), {"text": "a"}) is None
    assert block("evening", four - timedelta(hours=5)) == {"text": "a"}
    # past midnight, and shown after 4: its items are of the day it started in
    assert block("night", four - minutes(1), {"text": "b"}, four + minutes(1)) == {"text": "a"}
    assert block("new day", four + minutes(2), {"text": "c"}) is None
    assert block("same day", four + minutes(20)) == {"text": "c"}


# ---- in a block --------------------------------------------------------------------------------


@pytest.fixture
def easy(no_recall_correction, session):  # noqa: F811
    """The made-up reader, for whom every phrase qualifies."""
    session.blocks.settings.change({"phrase_words_known": 0.0, "held_back_share": 0.0})
    return session


@pytest.fixture
def only_phrases(monkeypatch):
    """Every word goes as one with homonyms: a front is bare only without a phrase."""
    monkeypatch.setattr(WordFronts, "has_homonyms", lambda self, word: True)


def test_a_block_shows_both_kinds_logs_them_and_replays_the_same(easy):
    blocks = [easy.play(4)]
    for _ in range(4):
        easy.now += timedelta(days=1)
        blocks.append(easy.play(2))
    shown = {line["item"]: line for line in lines(easy, "item_shown")}
    assert {line["front"]["kind"] for line in shown.values()} == {BARE, PHRASE}
    for block in blocks:
        fronts = {}
        for item in block.items:
            front = item.shown["front"]
            if (
                item.word in fronts
            ):  # the same front all through the block, which is the day's only one
                rule = "not_first_showing"
                if item.action == "teach":  # no word here has a second sense
                    rule = "applied" if front["kind"] == PHRASE else "bare"
                kept = {"first_in_span": False, "first_sense_rule": rule}
                assert front == {**fronts[item.word], **kept}
            else:
                assert front["first_in_span"] and 0 < front["chance"] <= 1
                fronts[item.word] = front
            assert item.answer_line["front"] == front
            if item.word in (EYE, SNOW):
                assert front["kind"] == PHRASE and front["why"] == "homonyms"
        choices = replay_block(easy.reader, block.id)
        assert choices and all(choice.same for choice in choices)
    # a word gets another front on another day
    of_laugh = {
        item.shown["front"]["text"]
        for block in blocks
        for item in block.items
        if item.word == LAUGH
    }
    assert len(of_laugh) > 1 and of_laugh <= {"웃다", "아이가 웃다.", "웃는 아이."}


@pytest.fixture
def two_senses(monkeypatch):
    """Requested before the reader: its dictionary gives the word for laughing a second sense, with
    more phrases than the first."""
    second = "웃다,동사,0,2,sneer,To make fun of somebody.,초급,105,test\n"
    monkeypatch.setattr(test_study_numbers, "KRDICT_ROWS", test_study_numbers.KRDICT_ROWS + second)
    others = [row for row in test_study_numbers.PHRASES if row[0] != "105"]
    of_laugh = [("105", 1, "웃는 아이."), ("105", 2, "아이가 웃다."), ("105", 2, "웃는 눈이다.")]
    monkeypatch.setattr(test_study_numbers, "PHRASES", others + of_laugh)


def test_in_blocks_only_the_first_showing_of_a_card_keeps_to_the_first_sense(
    two_senses, easy, only_phrases
):
    # the word fails a test and the reader stops there, so its card starts on the next day
    step = easy.blocks.start(4, ZONE)
    tested = easy.blocks.state.open_block()
    word = None
    while word != LAUGH:
        word = easy.blocks.state.items[step.item.id].word
        step = easy.answer(step, FAIL)
    easy.blocks.leave(step.item.id, answered=False)
    blocks = [tested]
    for _ in range(8):
        easy.now += timedelta(days=1)
        blocks.append(easy.play(2))
    shown = [item for block in blocks for item in block.items if item.word == LAUGH and item.done]
    test, first, *later = shown
    assert (test.action, first.action) == ("test", "teach")
    assert test.shown["front"]["first_sense_rule"] == "not_first_showing"
    front = first.shown["front"]
    assert front["first_sense_rule"] == "applied" and front["first_in_span"]
    assert front["sense"] == {"entry": "105", "number": 1}
    assert (front["qualifying"], front["drawn_from"], front["chance"]) == (3, 1, 1.0)
    # the front stays for the block in which the card starts, and then comes from all senses
    same_block = [item for item in later if item.block == first.block]
    assert same_block and {i.shown["front"]["text"] for i in same_block} == {front["text"]}
    assert {item.shown["front"]["first_sense_rule"] for item in later} == {"not_first_showing"}
    other_blocks = [item for item in later if item.block != first.block]
    assert {item.shown["front"]["sense"]["number"] for item in other_blocks} == {1, 2}
    for block in blocks:
        choices = replay_block(easy.reader, block.id)
        assert choices and all(choice.same for choice in choices)


@pytest.mark.parametrize("tested_sense", [1, 2])
def test_a_front_changes_once_in_a_day_from_a_test_of_another_sense_to_the_card(
    two_senses, easy, only_phrases, monkeypatch, tested_sense
):

    def draw_of_the_sense(spelling, first_sense, phrases, *others):
        if spelling == "웃다":
            phrases = [phrase for phrase in phrases if phrase.sense.number == tested_sense]
        return draw_front(spelling, first_sense, phrases, *others)

    monkeypatch.setattr("leveler.app.word_fronts.draw_front", draw_of_the_sense)
    block = easy.play(4)
    shown = [item for item in block.items if item.word == LAUGH]
    test, first, *later = [item.shown["front"] for item in shown]
    assert [item.action for item in shown[:3]] == ["test", "teach", "review"]
    assert test["sense"]["number"] == tested_sense and not test["changed_in_span"]
    assert first["sense"]["number"] == 1 and first["first_sense_rule"] == "applied"
    assert first["changed_in_span"] == (first["text"] != test["text"]) == (tested_sense == 2)
    # the card's own front holds from there on
    assert {front["text"] for front in later} == {first["text"]}
    assert not any(front["changed_in_span"] for front in later)
    assert shown[1].shown["back"]["first_sense"] is None  # the back is of the new front
    assert all(choice.same for choice in replay_block(easy.reader, block.id))


def fronts_of_laugh(block) -> list[dict]:
    return [item.shown["front"] for item in block.items if item.word == LAUGH]


def test_a_front_stays_for_the_study_day_and_is_drawn_anew_on_the_next(easy):
    """Three days of two blocks each; LAUGH has three fronts, so each day shows another one."""
    days, blocks = [], []
    for _ in range(3):
        first = easy.play(4)
        easy.now += timedelta(hours=1)
        second = easy.play(4)
        easy.now = max(easy.now + timedelta(hours=23), easy.due(LAUGH))
        blocks += [first, second]
        (drawn_first, *kept) = fronts_of_laugh(first) + fronts_of_laugh(second)
        assert fronts_of_laugh(second)
        assert drawn_first["first_in_span"] and not any(f["first_in_span"] for f in kept)
        assert {front["text"] for front in kept} == {drawn_first["text"]}
        days.append(drawn_first["text"])
    assert sorted(days) == sorted(["웃다", "아이가 웃다.", "웃는 아이."])
    for block in blocks:
        assert all(choice.same for choice in replay_block(easy.reader, block.id))


def test_a_block_that_runs_past_the_end_of_the_day_changes_no_front(easy):
    local = easy.now.astimezone(ZoneInfo(ZONE))
    four = (local + timedelta(days=1)).replace(hour=4, minute=0, second=0, microsecond=0)
    easy.now = four - timedelta(seconds=30)
    block = easy.play(4)
    days = {item.study_day for item in block.items if item.word == LAUGH and item.done}
    assert len(days) == 2  # answered on both sides of 4 o'clock
    first, *later = fronts_of_laugh(block)
    assert later and {front["text"] for front in later} == {first["text"]}
    assert not any(front["first_in_span"] for front in later)
    # the next block is of the new day
    easy.now += timedelta(hours=1)
    assert fronts_of_laugh(easy.play(4))[0]["first_in_span"]


@pytest.mark.parametrize("tested_sense", [1, 2])
def test_a_card_that_starts_in_a_later_block_of_the_day_goes_by_the_front_of_the_test(
    two_senses, easy, only_phrases, monkeypatch, tested_sense
):
    def draw_of_the_sense(spelling, first_sense, phrases, *others):
        if spelling == "웃다":
            phrases = [phrase for phrase in phrases if phrase.sense.number == tested_sense]
        return draw_front(spelling, first_sense, phrases, *others)

    monkeypatch.setattr("leveler.app.word_fronts.draw_front", draw_of_the_sense)
    step, word = easy.blocks.start(4, ZONE), None
    tested = easy.blocks.state.open_block()
    while word != LAUGH:
        word = easy.blocks.state.items[step.item.id].word
        step = easy.answer(step, FAIL)
    easy.blocks.leave(step.item.id, answered=False)
    easy.now += timedelta(minutes=10)
    block = easy.play(4)
    (test,), (first, *later) = fronts_of_laugh(tested), fronts_of_laugh(block)
    assert test["first_in_span"] and test["sense"]["number"] == tested_sense
    assert first["sense"]["number"] == 1 and first["first_sense_rule"] == "applied"
    assert not first["first_in_span"] and first["changed_in_span"] == (tested_sense == 2)
    assert {front["text"] for front in later} <= {first["text"]}
    assert all(choice.same for choice in replay_block(easy.reader, block.id))


def test_a_front_the_dictionary_no_longer_has_is_drawn_anew(easy, only_phrases):
    easy.play(4)
    table = easy.reader.dictionary.phrases_path
    rows = table.read_text(encoding="utf-8").splitlines(keepends=True)
    table.write_text(rows[0], encoding="utf-8")  # no phrases any more
    easy.now += timedelta(hours=1)
    fronts = WordFronts(Reader(easy.reader.settings))
    state, settings = easy.blocks.state, StudySettings()
    block = replace(next(reversed(state.blocks.values())), items=[])
    numbers = easy.blocks.numbers.at(REWRITE, easy.now, ZONE)
    front = fronts.front(LAUGH, "review", state, block, numbers, settings)
    assert front["first_in_span"] and (front["kind"], front["text"]) == (BARE, "웃다")


def test_a_block_with_fronts_of_the_earlier_rule_is_not_replayed(easy):
    block = easy.play(3)
    log = easy.reader.study_log
    text = log.read_text(encoding="utf-8")
    assert '"span": "study_day"' in text
    log.write_text(text.replace('"span": "study_day"', '"span": "block"'), encoding="utf-8")
    with pytest.raises(ValueError, match="older than the rule that the bare word"):
        replay_block(easy.reader, block.id)


def test_the_replay_notices_a_front_that_would_be_drawn_otherwise(easy, monkeypatch):
    block = easy.play(3)
    monkeypatch.setattr("leveler.app.word_fronts.FRONT_STREAM", 77)
    choices = replay_block(easy.reader, block.id)
    assert any(not choice.same for choice in choices)


def test_the_replay_names_a_changed_dictionary(easy, capsys, monkeypatch):
    block = easy.play(3)
    assert all(choice.same_tables for choice in replay_block(easy.reader, block.id))
    table = easy.reader.dictionary.phrases_path
    rows = table.read_text(encoding="utf-8").splitlines(keepends=True)
    table.write_text(rows[0], encoding="utf-8")  # no phrases any more
    changed = Reader(easy.reader.settings)
    choices = replay_block(changed, block.id)
    assert any(not choice.same for choice in choices)
    assert not any(choice.same_tables for choice in choices)
    monkeypatch.setattr("leveler.app.study_report.Reader", lambda settings: changed)
    print_replay(block.id)
    assert "the dictionary tables or the lexicon have changed" in capsys.readouterr().out


def test_the_page_gets_the_phrase_the_mark_and_the_dictionary_form(easy, only_phrases):
    marked = {"아이가 웃다.": [4, 6], "웃는 아이.": [0, 2]}
    phrases = easy.blocks.fronts.phrases(LAUGH)
    assert {phrase.text: [phrase.start, phrase.end] for phrase in phrases} == marked
    item = next(item for item in easy.play(4).items if item.word == LAUGH)
    sent = easy.blocks.shown_item(item).to_dict()
    text = sent["front"]["text"]
    assert sent["word"] == "웃다" and sent["front"] == {"text": text, "marked": marked[text]}


def test_the_back_is_the_sense_of_the_phrase_and_the_first_sense_when_it_is_another(
    easy, monkeypatch
):
    fronts = StudyBlocks(easy.reader).fronts
    smile, laugh = Sense("105", 1, "laugh"), Sense("105", 2, "smile")
    monkeypatch.setattr(fronts, "senses", lambda word: [smile, laugh])
    of_second = fronts.back(LAUGH, {"kind": BARE, "sense": laugh.key()}, "gloss")
    assert of_second["meaning"] == "smile" and of_second["sense"] == {"entry": "105", "number": 2}
    assert of_second["first_sense"] == {"entry": "105", "number": 1, "meaning": "laugh"}
    of_first = fronts.back(LAUGH, {"kind": BARE, "sense": smile.key()}, "gloss")
    assert (of_first["meaning"], of_first["first_sense"]) == ("laugh", None)
    monkeypatch.undo()
    of_no_entry = fronts.back("spelled:없는말", {"sense": None}, "its own gloss")
    assert (of_no_entry["meaning"], of_no_entry["sense"]) == ("its own gloss", None)


# ---- the report --------------------------------------------------------------------------------


def test_the_report_compares_the_kinds_with_ranges_over_words():
    log = StudyLog()
    log.start()
    for number in range(2 * LEAST_WORDS):
        kind = (BARE, PHRASE)[number % 2]
        item = log.show(f"w{number}")
        log.state.items[item].shown["front"] = {
            "kind": kind, "chance": 0.5, "chance_bare": 0.5, "first_in_span": True,
            "sense": FIRST.key(),
        }  # fmt: skip
        passed = kind == PHRASE or number % 4 == 0
        log.answer(item, PASS if passed else FAIL, seconds=4.0 if kind == BARE else 6.0)
    log.test("before")  # an item without a drawn front
    items = items_with_drawn_front(log.state)
    assert len(items) == 2 * LEAST_WORDS
    result = compare_fronts(items)
    assert (result.bare.items, result.phrase.words) == (LEAST_WORDS, LEAST_WORDS)
    assert (result.bare.seconds.mean, result.phrase.seconds.mean) == (4.0, 6.0)
    assert (result.bare.passed.mean, result.phrase.passed.mean) == (0.5, 1.0)
    assert result.more_seconds.mean == result.more_seconds.low == 2.0
    assert 0 < result.more_passed.low < 0.5 < result.more_passed.high < 1
    few = compare_fronts(items[:4])
    assert few.bare.seconds.low is None and few.more_seconds.high is None
    assert compare_fronts([]).bare is None and compare_fronts(items[:1]).more_seconds is None
    report = fronts_report(log.state, lambda word: FIRST)
    assert "20 answers with a drawn front; 1 older ones" in report
    assert "phrase - bare: 2.0 [2.0, 2.0] s" in report and "none yet" in report


def test_the_fair_comparison_weights_each_answer_by_the_chance_of_its_kind():
    """Words with one phrase take 2 s, those with nine phrases 10 s, whatever the front: unweighted,
    the phrases would look slower."""
    log = StudyLog()
    log.start()
    for number in range(200):
        few = number < 100
        chance_bare = 0.5 if few else 0.1
        bare = number % (2 if few else 10) == 0
        item = log.show(f"w{number}")
        log.state.items[item].shown["front"] = {
            "kind": BARE if bare else PHRASE, "chance": chance_bare, "chance_bare": chance_bare,
            "first_in_span": True, "sense": FIRST.key(),
        }  # fmt: skip
        log.answer(item, PASS if few else FAIL, seconds=2.0 if few else 10.0)
    items = items_with_drawn_front(log.state)
    fair = compare_fronts(items, one_over_chance)
    assert (fair.bare.items, fair.phrase.items) == (60, 140)
    for result in (fair.bare, fair.phrase):
        assert result.seconds.mean == pytest.approx(6.0)
        assert result.passed.mean == pytest.approx(0.5)
    assert fair.more_seconds.mean == pytest.approx(0.0)
    assert fair.more_seconds.low < 0 < fair.more_seconds.high
    plain = compare_fronts(items)
    assert plain.more_seconds.mean == pytest.approx(
        (50 * 2 + 90 * 10) / 140 - (50 * 2 + 10 * 10) / 60
    )


def test_the_fair_comparison_leaves_out_a_front_kept_from_a_failed_test():
    log = StudyLog()
    log.start()

    def show(word: str, action: str, chance_bare: float = 0.5, first: bool = True) -> None:
        item = log.show(word, action)
        log.state.items[item].shown["front"] = {
            "kind": PHRASE, "chance": 0.5, "chance_bare": chance_bare, "first_in_span": first,
            "sense": FIRST.key(),
        }  # fmt: skip
        log.answer(item, FAIL)

    show("tested and taught", "test")
    show("tested and taught", "teach", first=False)
    show("tested and taught", "review", first=False)
    show("only taught", "teach")
    show("homonym", "teach", chance_bare=0.0)
    fair = [i for i in items_with_drawn_front(log.state) if both_kinds_could_come(i)]
    assert [(item.word, item.action) for item in fair] == [
        ("tested and taught", "test"),
        ("only taught", "teach"),
    ]
    top, kept, one_kind = fronts_report(log.state, lambda word: FIRST).split("Not comparable: ")
    assert "A fair comparison" in top
    assert [part.count("phrase  1 items of 1 words") for part in (top, kept, one_kind)] == [2, 2, 1]


def test_the_report_splits_the_tests_with_a_phrase_by_its_sense():
    log = StudyLog()
    log.start()

    def show(word: str, sense: Sense, answer: str, action="test", kind=PHRASE) -> None:
        item = log.show(word, action)
        log.state.items[item].shown["front"] = {
            "kind": kind, "chance": 0.5, "chance_bare": 0.5, "first_in_span": True,
            "sense": sense.key(),
        }  # fmt: skip
        log.answer(item, answer)

    def by_sense() -> str:
        report = fronts_report(log.state, {"v": FIRST, "w": FIRST, "x": SECOND}.get)
        return report[report.index("Front-only tests with a phrase") :]

    show("v", FIRST, FAIL, action="teach")  # a card, and a bare word: neither counts
    show("v", FIRST, FAIL, kind=BARE)
    assert by_sense().count("none yet") == 2
    show("v", FIRST, FAIL)
    show("v", FIRST, PASS)
    show("w", FIRST, PASS)
    show("x", SECOND, PASS)  # the first-listed one of this word
    show("w", SECOND, FAIL)
    show("v", SECOND, FAIL)
    show("v", SECOND, PASS)
    title, of_first, of_another = by_sense().splitlines()
    assert "Observational: no coin decided the sense" in title
    assert (
        of_first.split() == "first-listed sense 1 of 4 tests failed, share 0.25 (3 words)".split()
    )
    assert of_another.split() == "another sense 2 of 3 tests failed, share 0.67 (2 words)".split()
