"""The fronts and backs of the study blocks: the draw and its chances, and what a block shows and
logs. Made-up entries only."""

from collections import Counter
from datetime import timedelta

import numpy as np
import pytest

import test_study_numbers
from leveler.app.reader import Reader
from leveler.app.study_blocks import StudyBlocks
from leveler.app.study_replay import replay_block
from leveler.app.study_report import fronts_report, print_replay
from leveler.study.front_checks import (
    LEAST_WORDS,
    compare_fronts,
    decided_by_the_coin,
    items_with_drawn_front,
)
from leveler.study.fronts import (
    BARE,
    PHRASE,
    Phrase,
    Sense,
    draw_front,
    first_card_front,
    last_phrases,
)
from leveler.study.settings import StudySettings
from study_lines import FAIL, PASS, ZONE, StudyLog
from test_study_blocks import lines, session  # noqa: F401
from test_study_numbers import LAUGH, reader  # noqa: F401
from test_word_record import EYE, SNOW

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


def test_half_the_fronts_are_bare_and_the_phrases_share_the_other_half():
    count, fronts = drawn([phrase("a", "known"), phrase("b", "known"), phrase("c")])
    assert set(count) == {"먹다", "a", "b", "c"}
    for text, front in fronts.items():
        assert front.chance == pytest.approx(0.5 if text == "먹다" else 1 / 6)
        assert count[text] / 4000 == pytest.approx(front.chance, abs=0.03)
        assert (front.why, front.qualifying, front.drawn_from) == ("coin", 3, 3)
    bare, of_phrase = fronts["먹다"], fronts["a"]
    assert (bare.kind, bare.marked, bare.sense) == (BARE, None, FIRST.key())
    assert (of_phrase.kind, of_phrase.marked, of_phrase.sense) == (PHRASE, [0, 2], SECOND.key())
    assert of_phrase.other_words == [{"word": "known", "chance_known": 0.8}]
    assert set(drawn([phrase("a")], phrase_front_share=1.0)[0]) == {"a"}


def test_a_phrase_qualifies_when_each_other_word_is_probably_known():
    phrases = [phrase("a", "known", "unsure"), phrase("b", "nowhere"), phrase("c", "known")]
    assert set(drawn(phrases)[0]) == {"먹다", "c"}
    assert set(drawn(phrases, phrase_words_known=0.7)[0]) == {"먹다", "a", "c"}


def test_without_a_phrase_that_qualifies_the_front_is_bare_and_says_why():
    for homonyms, why in ((False, "no_phrase"), (True, "homonyms_without_phrase")):
        count, fronts = drawn([phrase("a", "unsure")], homonyms, times=50)
        assert set(count) == {"먹다"}
        front = fronts["먹다"]
        assert (front.why, front.chance, front.qualifying) == (why, 1.0, 0)


def test_a_word_with_homonyms_always_gets_a_phrase():
    count, fronts = drawn([phrase("a"), phrase("b")], homonyms=True, times=500)
    assert set(count) == {"a", "b"}
    assert all(f.why == "homonyms" and f.chance == 0.5 and f.homonyms for f in fronts.values())


def test_the_phrases_shown_last_wait_while_others_are_left():
    phrases = [phrase(text) for text in "abcd"]
    count, fronts = drawn(phrases, True, ["a", "b", "c"], times=50)
    assert set(count) == {"d"} and fronts["d"].chance == 1.0
    assert (fronts["d"].qualifying, fronts["d"].drawn_from) == (4, 1)
    # with too few phrases the one shown longest ago comes back first
    assert set(drawn(phrases[:2], True, ["a", "b", "c"], times=50)[0]) == {"b"}
    assert set(drawn(phrases[:1], True, ["a"], times=50)[0]) == {"a"}


def test_a_card_starts_with_a_phrase_of_the_first_listed_sense():
    phrases = [
        phrase("a", sense=FIRST), phrase("b", sense=FIRST), phrase("c"), phrase("d", "unsure"),
    ]  # fmt: skip
    count, fronts = drawn(phrases, first_showing=True)
    assert set(count) == {"먹다", "a", "b"}
    for text, front in fronts.items():
        assert front.chance == pytest.approx(0.5 if text == "먹다" else 1 / 4)
        assert count[text] / 4000 == pytest.approx(front.chance, abs=0.03)
        assert (front.why, front.qualifying, front.drawn_from) == ("coin", 3, 2)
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
    """The front of a test, with the phrase `earlier` or the bare word, and fronts of the card that
    starts after it."""
    earlier_phrases = [earlier] if earlier else []
    test = draw_front(
        "먹다", FIRST, earlier_phrases, False, (), False, lambda word: 1.0,
        StudySettings(phrase_front_share=1.0), np.random.default_rng(1),
    ).to_dict()  # fmt: skip
    draws = np.random.default_rng(1)
    how = (lambda word: CHANCES.get(word, 0.0), StudySettings(), draws)
    return test, [first_card_front(test, FIRST, phrases, shown_last, *how) for _ in range(times)]


def test_a_tests_phrase_of_another_sense_gives_way_when_the_card_starts():
    first = [phrase("a", "known", sense=FIRST), phrase("b", sense=FIRST)]
    phrases = [*first, phrase("c"), phrase("d", "unsure", sense=FIRST)]
    test, fronts = first_card(phrases[2], phrases)
    assert test["text"] == "c"
    assert {front["text"] for front in fronts} == {"a", "b"}  # never bare: no coin again
    for front in fronts:
        assert front["sense"] == FIRST.key() and front["chance"] == 0.5
        assert (front["qualifying"], front["drawn_from"], front["why"]) == (3, 2, "coin")
        assert front["first_sense_rule"] == "applied"
        assert front["changed_in_block"] and not front["first_in_block"]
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
    kept = {"first_in_block": False, "changed_in_block": False, "first_sense_rule": rule}
    assert all(front == {**test, **kept} for front in fronts)


def test_every_other_showing_draws_over_all_senses():
    count, fronts = drawn([phrase("a", sense=FIRST), phrase("b")], times=200)
    assert set(count) == {"먹다", "a", "b"}
    assert {front.first_sense_rule for front in fronts.values()} == {"not_first_showing"}


def test_the_last_phrases_of_a_word_are_read_from_the_log():
    log = StudyLog()
    log.start()
    for word, kind, text in (
        ("w", PHRASE, "a"), ("w", PHRASE, "b"), ("w", BARE, "w"), ("v", PHRASE, "x"),
        ("w", PHRASE, "a"), ("w", PHRASE, "c"),
    ):  # fmt: skip
        log.state.items[log.show(word)].shown["front"] = {"kind": kind, "text": text}
    log.state.items[log.show("w")].shown["front"] = None  # carried over from the earlier log
    assert last_phrases(log.state, "w", 3) == ["c", "a", "b"]
    assert last_phrases(log.state, "w", 1) == ["c"]


# ---- in a block --------------------------------------------------------------------------------


@pytest.fixture
def easy(no_recall_correction, session):  # noqa: F811
    """The made-up reader, for whom every phrase qualifies."""
    session.blocks.settings.change({"phrase_words_known": 0.0, "held_back_share": 0.0})
    return session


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
            if item.word in fronts:  # the same front all through the block
                rule = "not_first_showing"
                if item.action == "teach":  # no word here has a second sense
                    rule = "applied" if front["kind"] == PHRASE else "bare"
                kept = {"first_in_block": False, "first_sense_rule": rule}
                assert front == {**fronts[item.word], **kept}
            else:
                assert front["first_in_block"] and 0 < front["chance"] <= 1
                fronts[item.word] = front
            assert item.answer_line["front"] == front
            if item.word in (EYE, SNOW):
                assert front["kind"] == PHRASE and front["why"] == "homonyms"
        choices = replay_block(easy.reader, block.id)
        assert choices and all(choice.same for choice in choices)
    # a word gets another front in another block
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


def test_in_blocks_only_the_first_showing_of_a_card_keeps_to_the_first_sense(two_senses, easy):
    easy.blocks.settings.change({"phrase_front_share": 1.0})
    # the word fails a test and the reader stops there, so its card starts in the next block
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
    assert front["first_sense_rule"] == "applied" and front["first_in_block"]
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
def test_a_front_changes_once_in_a_block_from_a_test_of_another_sense_to_the_card(
    two_senses, easy, monkeypatch, tested_sense
):
    easy.blocks.settings.change({"phrase_front_share": 1.0})

    def draw_of_the_sense(spelling, first_sense, phrases, *others):
        if spelling == "웃다":
            phrases = [phrase for phrase in phrases if phrase.sense.number == tested_sense]
        return draw_front(spelling, first_sense, phrases, *others)

    monkeypatch.setattr("leveler.app.word_fronts.draw_front", draw_of_the_sense)
    block = easy.play(4)
    shown = [item for item in block.items if item.word == LAUGH]
    test, first, *later = [item.shown["front"] for item in shown]
    assert [item.action for item in shown[:3]] == ["test", "teach", "review"]
    assert test["sense"]["number"] == tested_sense and not test["changed_in_block"]
    assert first["sense"]["number"] == 1 and first["first_sense_rule"] == "applied"
    assert first["changed_in_block"] == (first["text"] != test["text"]) == (tested_sense == 2)
    # the card's own front holds from there on
    assert {front["text"] for front in later} == {first["text"]}
    assert not any(front["changed_in_block"] for front in later)
    assert shown[1].shown["back"]["first_sense"] is None  # the back is of the new front
    assert all(choice.same for choice in replay_block(easy.reader, block.id))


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


def test_the_page_gets_the_phrase_the_mark_and_the_dictionary_form(easy):
    marked = {"아이가 웃다.": [4, 6], "웃는 아이.": [0, 2]}
    phrases = easy.blocks.fronts.phrases(LAUGH)
    assert {phrase.text: [phrase.start, phrase.end] for phrase in phrases} == marked
    easy.blocks.settings.change({"phrase_front_share": 1.0})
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
            "kind": kind, "why": "coin", "chance": 0.5, "first_in_block": True,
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


def test_the_fair_comparison_leaves_out_a_front_kept_from_a_failed_test():
    log = StudyLog()
    log.start()

    def show(word: str, action: str, why: str = "coin", first: bool = True) -> None:
        item = log.show(word, action)
        log.state.items[item].shown["front"] = {
            "kind": PHRASE, "why": why, "chance": 0.5, "first_in_block": first,
            "sense": FIRST.key(),
        }  # fmt: skip
        log.answer(item, FAIL)

    show("tested and taught", "test")
    show("tested and taught", "teach", first=False)
    show("tested and taught", "review", first=False)
    show("only taught", "teach")
    show("homonym", "teach", why="homonyms")
    fair = [i for i in items_with_drawn_front(log.state) if decided_by_the_coin(i)]
    assert [(item.word, item.action) for item in fair] == [
        ("tested and taught", "test"),
        ("only taught", "teach"),
    ]
    top, kept, no_coin = fronts_report(log.state, lambda word: FIRST).split("Not comparable: ")
    assert "A fair comparison" in top
    assert [part.count("phrase  1 items of 1 words") for part in (top, kept, no_coin)] == [2, 2, 1]


def test_the_report_splits_the_tests_with_a_phrase_by_its_sense():
    log = StudyLog()
    log.start()

    def show(word: str, sense: Sense, answer: str, action="test", kind=PHRASE) -> None:
        item = log.show(word, action)
        log.state.items[item].shown["front"] = {
            "kind": kind, "why": "coin", "chance": 0.5, "first_in_block": True,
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
