"""The back of a card: the meaning in context of the word's next coming use, read from the
text's per-word record as the reader's popup reads it; that of its last use when none is ahead;
the dictionary meaning when the text gives none; and what the log and the page are told. On a
made-up rewritten book of three sections."""

import json
from collections import Counter
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from leveler.app.card_back import (
    FALLBACK_NO_COMING_USE,
    FALLBACK_NO_STORED_MEANING,
    SOURCE_DICTIONARY,
    SOURCE_MEANING_IN_CONTEXT,
    SOURCE_MEANING_OF_LAST_USE,
    WordUse,
    clearly_different,
    meanings_to_show,
)
from leveler.app.reader import revision
from leveler.app.word_block import WordBlocks
from leveler.books.word_record import SectionRecord, record_file, save_record
from leveler.lanes.assignment import Candidate
from leveler.lanes.state import LaneState, read_events
from leveler.learner.quiz_session import QuizBank
from leveler.rewrite.meanings import DEFAULT_LANGUAGES, WordAnswer, recorded_units
from leveler.rewrite.run import write_book
from leveler.text.lexicon.words import spelled
from test_word_block import BOOK, GOOD, FakeCandidates, build_app, fake_blocks, give, logged

# The retold book: the reader finishes section 0, sections 1 and 2 lie ahead.
SECTIONS = [
    ["민지가 학교에 갔다."],
    ["민지가 학교에 갔다. 친구가 책을 읽었다."],
    ["친구가 학교에서 책을 샀다.", "민지가 학교를 보았다."],
]
# What the model stored for the content words ahead, per section and lemma, one entry per use
# in reading order (None: the model skipped the unit). 읽다 has no stored meaning anywhere.
STORED = [
    {},
    {"학교": ["school (the building)"], "친구": ["friend"], "책": [None]},
    {"친구": ["friends"], "학교": ["school", "academy"], "책": ["book"]},
]
DICTIONARY = {"학교": "school; campus", "친구": "friend; pal", "책": "book; volume"}
# The distinct words the cards are keyed by: the app of these tests has no dictionary, so each
# is the word spelled so.
SCHOOL, FRIEND, VOLUME, READ, TREE = map(spelled, ("학교", "친구", "책", "읽다", "나무"))


def write_story(private) -> None:
    question = {"question": "Where?", "options": list("vwxyz"), "answer": "C", "paragraphs": [1]}
    records = [
        {
            "id": f"ch00-s{number:02d}-x",
            "title": f"장 ({number + 1}/{len(SECTIONS)})",
            "level": "at level",
            "lost_facts": 0,
            "quiz": [question],
            "paragraphs": paragraphs,
        }
        for number, paragraphs in enumerate(SECTIONS)
    ]
    write_book(private / "books", "story", private / "run", records)


def content_units(app, chapter: int) -> dict[str, list[str]]:
    """lemma -> the word ids of its content units in the section, in reading order."""
    analysed = app.state.reader.rendered_chapter(BOOK, chapter)
    found: dict[str, list[str]] = {}
    for word_id, unit in analysed["units"].items():
        if unit.kind == "content":
            found.setdefault(unit.resolved.lemma, []).append(word_id)
    return found


def store(
    app, chapter: int, meanings: dict[str, list[str | None]], text_version: str | None = None
) -> None:
    """Write the section's per-word record as the meanings step does, from the code's analysis
    and the meanings a model gave (a section written again replaces its record).
    `text_version`: the text the record says it is of, when not the section's text."""
    reader = app.state.reader
    analysed = reader.rendered_chapter(BOOK, chapter, from_record=False)
    units = content_units(app, chapter)
    words = {
        word_id: WordAnswer(meaning, None, None, None)
        for lemma, of_uses in meanings.items()
        for word_id, meaning in zip(units[lemma], of_uses, strict=True)
    }
    entries = recorded_units(
        analysed["layout"].paragraph_texts,
        analysed["units"],
        reader.lexicon(revision(reader.settings.lexicon)),
        words,
        {},
        Counter(),
    )
    record = SectionRecord(
        text_version or analysed["version"], DEFAULT_LANGUAGES, "a-model", None, entries
    )
    save_record(book_path(app), chapter, record, remake=True)


@pytest.fixture
def story(tmp_path, lexicon_path):
    """The app with the three-section book and the record of each section."""
    app = build_app(tmp_path, lexicon_path)
    write_story(app.state.reader.settings.private_repo)
    for chapter, meanings in enumerate(STORED):
        store(app, chapter, meanings)
    return app


def book_path(app):
    return app.state.reader.books()[BOOK]


# ---- which meanings a back shows -----------------------------------------------------------


def test_two_stored_meanings_are_clearly_different_when_they_share_no_word():
    for meaning, other in [
        ("berry", "berries"),
        ("walk", "walked"),
        ("quick", "quickly"),
        ("taste", "taste (like)"),
        ("open (one's eyes)", "open up"),
        ("put away", "store, put away"),
        ("be tall", "tall"),
        ("School", "school (the building)"),
        ("rule", "ruler"),  # a limit: the same first letters are taken as one word
    ]:
        assert not clearly_different(meaning, other), (meaning, other)
        assert not clearly_different(other, meaning), (meaning, other)
    for meaning, other in [
        ("ride", "burn"),
        ("rule", "habit (of doing)"),
        ("be tall", "be wet"),  # the small words do not make them alike
        ("to draw", "to count on"),
        ("on", "only"),  # too short to be the beginning of another word
        ("big", "large"),  # a synonym is not told from another sense
        ("wolf", "wolves"),  # a limit: a plural that changes the fourth letter
        ("(emphasis)", "(a sigh)"),  # nothing outside the brackets: the notes are compared
    ]:
        assert clearly_different(meaning, other), (meaning, other)
        assert clearly_different(other, meaning), (meaning, other)


def use(number: int, meaning: str | None) -> WordUse:
    return WordUse(number, "0:0", 0, "말", meaning)


def test_a_back_shows_the_next_use_with_a_meaning_and_one_clearly_different_after_it():
    uses = [
        use(1, None),  # the next use has no stored meaning: the one after it leads
        use(2, "pick up"),
        use(3, "pick up (a coin)"),  # the same again
        use(4, "choose"),
        use(5, "hire"),  # a third meaning is not shown: the card stays short
    ]
    assert [shown.chapter for shown in meanings_to_show(uses)] == [2, 4]
    assert [shown.chapter for shown in meanings_to_show(uses[:3])] == [2]
    assert meanings_to_show([use(1, None)]) == () == meanings_to_show([])


# ---- the back, from the stored meanings of the sections ahead ------------------------------


def test_the_back_is_the_stored_meaning_of_the_next_coming_use_as_the_popup_reads_it(story):
    backs = story.state.word_blocks.card_backs
    path = book_path(story)
    ahead = {chapter: content_units(story, chapter) for chapter in (1, 2)}

    friend = backs.back(path, FRIEND, DICTIONARY["친구"], first_section=1)
    assert (friend.meaning, friend.source, friend.fallback) == (
        "friend",  # as written; "friends" in the section after is not another meaning
        SOURCE_MEANING_IN_CONTEXT,
        None,
    )
    assert [(shown.chapter, shown.word_id) for shown in friend.uses] == [(1, ahead[1]["친구"][0])]
    assert (friend.coming_uses, friend.coming_uses_without_stored_meaning) == (2, 0)
    assert (friend.first_section, friend.first_eojeol, friend.sections_written) == (1, 0, 3)
    # the popup of that use shows the same text, from the same stored entry
    client = TestClient(story)
    popup = client.get(f"/reader/books/{BOOK}/chapters/1").json()["context"]
    assert popup[friend.uses[0].word_id] == friend.meaning

    # clearly different meanings ahead: the next use's first, then the first different one
    school = backs.back(path, SCHOOL, DICTIONARY["학교"], first_section=1)
    assert school.meaning == "school (the building); academy"
    assert [(shown.chapter, shown.word_id) for shown in school.uses] == [
        (1, ahead[1]["학교"][0]),
        (2, ahead[2]["학교"][1]),
    ]
    assert school.coming_uses == 3
    # once section 1 is read, the next use is the one in section 2
    assert backs.back(path, SCHOOL, DICTIONARY["학교"], 2).meaning == "school; academy"
    # in the middle of a section (a block from the menu), a use on a page before the one on
    # show is behind the reader
    second_use = backs.coming_uses(path, SCHOOL, 2)[1]
    assert second_use.eojeol > backs.coming_uses(path, SCHOOL, 2)[0].eojeol
    from_the_menu = backs.back(path, SCHOOL, DICTIONARY["학교"], 2, second_use.eojeol)
    assert (from_the_menu.meaning, from_the_menu.coming_uses) == ("academy", 1)
    assert from_the_menu.first_eojeol == second_use.eojeol

    # the next use has no stored meaning (the model skipped it): the use after it has
    book = backs.back(path, VOLUME, DICTIONARY["책"], first_section=1)
    assert (book.meaning, book.source) == ("book", SOURCE_MEANING_IN_CONTEXT)
    assert [shown.chapter for shown in book.uses] == [2]
    assert (book.coming_uses, book.coming_uses_without_stored_meaning) == (2, 1)
    assert json.loads(json.dumps(book.to_dict())) == book.to_dict()  # as the log line holds it
    assert set(book.to_dict()["uses"][0]) == {"chapter", "word_id", "eojeol", "surface", "meaning"}


def test_with_no_coming_meaning_the_back_is_the_meaning_the_book_used_last(story):
    backs = story.state.word_blocks.card_backs
    path = book_path(story)
    units = {chapter: content_units(story, chapter) for chapter in (1, 2)}

    # every use is behind the reader (the next section is not written yet): the latest use's
    # meaning, and that one alone, though the uses before it had other meanings
    school = backs.back(path, SCHOOL, DICTIONARY["학교"], first_section=3)
    assert (school.meaning, school.source) == ("academy", SOURCE_MEANING_OF_LAST_USE)
    assert school.fallback == FALLBACK_NO_COMING_USE
    assert [(shown.chapter, shown.word_id) for shown in school.uses] == [(2, units[2]["학교"][1])]
    assert (school.coming_uses, school.coming_uses_without_stored_meaning) == (0, 0)
    assert (school.first_section, school.sections_written) == (3, 3)
    assert backs.back(path, FRIEND, DICTIONARY["친구"], 3).meaning == "friends"
    # in the middle of a section: a use on a page before the one on show is the last use
    first, second = backs.coming_uses(path, SCHOOL, 2)
    past_the_first = backs.back(path, SCHOOL, DICTIONARY["학교"], 2, second.eojeol + 1)
    assert (past_the_first.meaning, past_the_first.uses) == ("academy", (second,))
    assert backs.last_use_behind(path, SCHOOL, 2, second.eojeol) == first
    assert backs.last_use_behind(path, SCHOOL, 2, first.eojeol).chapter == 1
    assert backs.last_use_behind(path, SCHOOL, 1) is None  # section 0 has no stored meanings

    # the latest use has no stored meaning: the latest use that has one
    store(story, 2, {"친구": ["friends"], "책": ["book"]})  # the model skipped 학교 there
    earlier = backs.back(path, SCHOOL, DICTIONARY["학교"], first_section=3)
    assert (earlier.meaning, earlier.source) == (
        "school (the building)",
        SOURCE_MEANING_OF_LAST_USE,
    )
    assert [(shown.chapter, shown.word_id) for shown in earlier.uses] == [(1, units[1]["학교"][0])]
    # coming uses without a stored meaning: the last use's meaning too, and the record says why
    waiting = backs.back(path, SCHOOL, DICTIONARY["학교"], first_section=2)
    assert (waiting.meaning, waiting.source) == (
        "school (the building)",
        SOURCE_MEANING_OF_LAST_USE,
    )
    assert waiting.fallback == FALLBACK_NO_STORED_MEANING
    assert (waiting.coming_uses, waiting.coming_uses_without_stored_meaning) == (2, 2)
    assert json.loads(json.dumps(waiting.to_dict())) == waiting.to_dict()


def test_with_no_stored_meaning_in_the_written_text_the_back_is_the_dictionary_meaning(story):
    backs = story.state.word_blocks.card_backs
    path = book_path(story)

    read = backs.back(path, READ, "read; recite", first_section=1)  # ahead, never explained
    assert (read.meaning, read.source) == ("read; recite", SOURCE_DICTIONARY)
    assert (read.fallback, read.uses) == (FALLBACK_NO_STORED_MEANING, ())
    assert (read.coming_uses, read.coming_uses_without_stored_meaning) == (1, 1)
    behind = backs.back(path, READ, "read; recite", first_section=2)  # behind, the same
    assert (behind.source, behind.fallback) == (SOURCE_DICTIONARY, FALLBACK_NO_COMING_USE)

    tree = backs.back(path, TREE, "tree; wood", first_section=1)  # nowhere in the book
    assert (tree.meaning, tree.source) == ("tree; wood", SOURCE_DICTIONARY)
    assert (tree.fallback, tree.coming_uses, tree.uses) == (FALLBACK_NO_COMING_USE, 0, ())
    # a word that is in no stored meaning costs no analysis of the sections behind
    backs.sections.clear()
    assert backs.back(path, TREE, "tree; wood", first_section=3).source == SOURCE_DICTIONARY
    assert backs.sections == {}


def test_a_meaning_is_used_only_from_the_record_of_the_text_the_section_has(story):
    backs = story.state.word_blocks.card_backs
    path = book_path(story)
    client = TestClient(story)
    url = f"/reader/books/{BOOK}/chapters/2"
    unit = content_units(story, 2)["친구"][0]
    assert backs.back(path, FRIEND, "friend; pal", 2).meaning == "friends"
    assert client.get(url).json()["context"][unit] == "friends"

    # the section has no record: it is analysed by code and has no meanings in context; the
    # back is then the meaning of the last use that has one
    record_file(path, 2).unlink()
    assert client.get(url).json()["context"] == {}
    no_record = backs.back(path, FRIEND, "friend; pal", 2)
    assert (no_record.meaning, no_record.source, no_record.fallback) == (
        "friend",
        SOURCE_MEANING_OF_LAST_USE,
        FALLBACK_NO_STORED_MEANING,
    )
    assert no_record.uses[0].chapter == 1
    assert backs.back(path, FRIEND, "friend; pal", 3).meaning == "friend"  # nor as a last use
    # the stored record is of another text of the section: the same
    store(story, 2, {"친구": ["companion"]}, text_version="0" * 16)
    assert client.get(url).json()["context"] == {}
    assert backs.back(path, FRIEND, "friend; pal", 2) == no_record
    assert backs.back(path, FRIEND, "friend; pal", 3).meaning == "friend"
    assert backs.back(path, FRIEND, "friend; pal", 1).source == SOURCE_MEANING_IN_CONTEXT
    # no record in the book holds the word: the dictionary meaning
    kept = record_file(path, 1).with_name("kept.json")
    record_file(path, 1).rename(kept)
    nowhere = backs.back(path, FRIEND, "friend; pal", 1)  # no stored meaning in the book now
    assert (nowhere.meaning, nowhere.source) == ("friend; pal", SOURCE_DICTIONARY)
    kept.rename(record_file(path, 1))
    # a record of the section's text, written later, is read
    store(story, 2, {"친구": ["companion"]})
    assert client.get(url).json()["context"] == {unit: "companion"}
    assert backs.back(path, FRIEND, "friend; pal", 2).meaning == "companion"
    # a section of the first block is still read from its own record
    assert backs.back(path, FRIEND, "friend; pal", 1).meaning == "friend; companion"


# ---- in a word block: what the page gets and what the log keeps ----------------------------


class CandidatesOfTheStory(FakeCandidates):
    """As `FakeCandidates`, but section 1's candidates are three words of its text (the app
    has no dictionary: each is the word spelled so)."""

    def in_text(self, book_path, chapter, tracked, sections_before=0):
        if chapter != 1:
            return super().in_text(book_path, chapter, tracked, sections_before)
        found = [
            Candidate(spelled(word), "NOUN", 300 + 100 * number, 0.3 + 0.1 * number, meaning)
            for number, (word, meaning) in enumerate(DICTIONARY.items())
        ]
        return [c for c in found if c.word not in tracked], {"already_tracked": 0}


@pytest.fixture
def story_blocks(story, lexicon) -> WordBlocks:
    """The story's word blocks; every timed first card comes with a lead, so the cards of
    section 1's words are shown in the block before it."""
    blocks = fake_blocks(story, lexicon)
    blocks.candidates = CandidatesOfTheStory(lexicon)
    blocks.settings = replace(blocks.settings, first_card_after_probability=0.0)
    return blocks


EXPECTED_BACKS = {"학교": "school (the building); academy", "친구": "friend", "책": "book"}


def test_a_card_shows_the_meaning_ahead_and_its_line_says_what_was_shown(story, story_blocks):
    blocks = story_blocks
    path = book_path(story)
    step = blocks.start(BOOK, 0)
    sent = {}  # showing -> the item as the page gets it
    while not step.done:
        sent[step.item.showing] = step.to_dict()["item"]
        step = give(blocks, step, *GOOD)
    lines = {line["showing"]: line for line in logged(blocks, "item_shown")}
    assert set(lines) == set(sent)
    from_text, fallbacks = set(), set()
    for showing, line in lines.items():
        follow_up = sent[showing]["follow_up"]
        assert set(line) >= {"card_back", "extra", "memory", "lane", "reason", "with_reveal"}
        if line["item"] != "card":  # a probe item, an extra item: no card, no back
            assert line["card_back"] is None and follow_up["dictionary_meaning"] is None
            continue
        word = blocks.state.words[line["word"]]
        back = line["card_back"]
        # the line holds the text the page showed, whatever the lane of the word
        assert back["meaning"] == follow_up["meaning"]
        assert back == blocks.card_backs.back(path, word.word, word.gloss, 1).to_dict()
        spelling = blocks.spelling(word.word)
        assert sent[showing]["word"] == spelling  # the front shows the dictionary form
        if spelling in EXPECTED_BACKS:
            assert back["meaning"] == EXPECTED_BACKS[spelling]
            assert back["source"] == SOURCE_MEANING_IN_CONTEXT and back["fallback"] is None
            assert [shown["meaning"] for shown in back["uses"]] == back["meaning"].split("; ")
            # the dictionary meaning is not lost: it goes with the item, for "Definitions"
            assert follow_up["dictionary_meaning"] == word.gloss == DICTIONARY[spelling]
            from_text.add(spelling)
        else:  # no use in the written text has a stored meaning: as before
            assert back["meaning"] == word.gloss and follow_up["dictionary_meaning"] is None
            assert back["source"] == SOURCE_DICTIONARY and back["uses"] == []
            coming = blocks.card_backs.coming_uses(path, word.word, 1)
            assert back["coming_uses"] == len(coming)
            expected = FALLBACK_NO_STORED_MEANING if coming else FALLBACK_NO_COMING_USE
            assert back["fallback"] == expected
            fallbacks.add((word.lane, back["fallback"]))
    # two of the three words of the text have cards (lanes B and C; the third is in lane D)
    in_card_lanes = {w for w in EXPECTED_BACKS if blocks.state.words[spelled(w)].lane in "BC"}
    assert from_text == in_card_lanes and len(from_text) == 2
    assert ("A", FALLBACK_NO_COMING_USE) in fallbacks  # a word that is not in the book
    # nothing else of the log changed shape: the answers hold no back
    assert not any("card_back" in line for line in logged(blocks, "card_answer"))


def test_a_card_on_show_keeps_the_back_its_line_logged(story, story_blocks):
    blocks = story_blocks
    step = blocks.start(BOOK, 0)
    while step.item.word not in EXPECTED_BACKS or not step.item.meaning:
        step = give(blocks, step, *GOOD)
    word = step.item.word
    assert step.item.meaning == EXPECTED_BACKS[word]
    # the meanings ahead are written again while the card is on show: what was shown stands
    store(story, 1, {word: ["something else"]})
    store(story, 2, {})
    assert blocks.start(BOOK, 0) == step  # the page is loaded again
    restarted = WordBlocks(story.state.reader, blocks.reading_log, lambda: QuizBank([], []), None)
    restarted.candidates, restarted.now = blocks.candidates, blocks.now
    assert restarted.start(BOOK, 0) == step  # and so after a restart: the state is the log
    after = give(blocks, step, *GOOD)
    assert after.previous.item == step.item  # and as the item answered last, to change a tap

    # a card's line from before backs were logged has no `card_back`: it showed the gloss
    older = blocks.log.with_name("older.jsonl")
    with older.open("w", encoding="utf-8") as file:
        for event in read_events(blocks.log):
            event.pop("card_back", None)
            file.write(json.dumps(event, ensure_ascii=False) + "\n")
    state = LaneState.from_log(older)
    assert state.showings[step.item.showing].card_back is None
    blocks.loaded = state
    shown_then = blocks.shown_item(state.showings[step.item.showing])
    assert (shown_then.meaning, shown_then.dictionary_meaning) == (DICTIONARY[word], None)


def test_a_block_from_the_menu_looks_for_the_next_use_from_the_page_on_show(story, story_blocks):
    blocks = story_blocks
    step = blocks.start(BOOK, 0)
    while not step.done:
        step = give(blocks, step, *GOOD)
    run = blocks.start(BOOK, 1)
    while not run.done:
        run = give(blocks, run, *GOOD)
    word = blocks.state.words[SCHOOL]
    uses = blocks.card_backs.coming_uses(book_path(story), SCHOOL, 2)
    blocks.now.tick(days=30)  # every card is due
    assert not blocks.study_now(BOOK, 2, uses[1].eojeol).done
    block = next(b for b in blocks.state.blocks.values() if b.trigger == "menu")
    assert (block.first_section_ahead, block.first_eojeol_ahead) == (2, uses[1].eojeol)
    assert blocks.card_back(block, word).meaning == "academy"
    rebuilt = LaneState.from_log(blocks.log).blocks[block.id]
    assert (rebuilt.first_section_ahead, rebuilt.first_eojeol_ahead) == (2, uses[1].eojeol)
    at_the_end = next(b for b in blocks.state.blocks.values() if b.chapter == 1)
    assert (at_the_end.first_section_ahead, at_the_end.first_eojeol_ahead) == (2, 0)
    assert blocks.card_back(at_the_end, word).meaning == "school; academy"


LAST_USED = {"학교": "academy", "친구": "friends", "책": "book"}


def test_a_card_reviewed_after_the_words_last_use_shows_the_meaning_the_book_used(
    story, story_blocks
):
    blocks = story_blocks
    for chapter in (0, 1):
        step = blocks.start(BOOK, chapter)
        while not step.done:
            step = give(blocks, step, *GOOD)
    blocks.now.tick(days=30)  # every card is due at the end of the written text
    before = len(logged(blocks, "item_shown"))
    step = blocks.start(BOOK, 2)
    sent = {}  # spelling -> the item as the page gets it
    while not step.done:
        sent[step.item.word] = step.to_dict()["item"]
        step = give(blocks, step, *GOOD)
    shown_lines = logged(blocks, "item_shown")[before:]
    lines = {blocks.spelling(line["word"]): line for line in shown_lines}
    in_card_lanes = {w for w in LAST_USED if blocks.state.words[spelled(w)].lane in "BC"}
    assert len(in_card_lanes) == 2 and in_card_lanes <= set(sent)
    for word in in_card_lanes:
        back = lines[word]["card_back"]
        assert back["meaning"] == LAST_USED[word] == sent[word]["follow_up"]["meaning"]
        assert back["source"] == SOURCE_MEANING_OF_LAST_USE
        assert back["fallback"] == FALLBACK_NO_COMING_USE and back["coming_uses"] == 0
        assert [(shown["chapter"], shown["meaning"]) for shown in back["uses"]] == [
            (2, LAST_USED[word])
        ]
        # a meaning from the text: the dictionary meaning goes with the item, as with a coming one
        assert sent[word]["follow_up"]["dictionary_meaning"] == DICTIONARY[word]
    sources = {line["card_back"]["source"] for line in lines.values() if line["card_back"]}
    assert sources == {SOURCE_MEANING_OF_LAST_USE, SOURCE_DICTIONARY}  # words not in the book


def test_the_definitions_section_starts_with_the_dictionary_meaning_an_item_carries(story):
    screens = TestClient(story).get("/static/quiz_screens.js").text
    assert 'id === "definitions" ? item.follow_up.dictionary_meaning : null' in screens
    # with the list fetched, while it loads and when it cannot be loaded
    assert screens.count("...first()") == 3
