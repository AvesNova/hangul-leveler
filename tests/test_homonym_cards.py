"""Two words that share a spelling are two words to the cards: each is a candidate with its
own meaning, has its own card and back, its own evidence in the learner's log and its own
reading reviews. On a made-up retold book and a made-up dictionary whose 눈 is two nouns (the
eye and the snow); the record of the book's second section says which is which."""

import json
import shutil
from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest

from dictionary_tables import write_headwords
from glossary_runs import write_active_run
from leveler.app.card_back import SOURCE_MEANING_IN_CONTEXT, SOURCE_MEANING_OF_LAST_USE
from leveler.app.main import create_app
from leveler.app.reader import revision
from leveler.app.settings import AppSettings
from leveler.app.word_block import Step, WordBlocks
from leveler.books.word_record import BY_MODEL, SectionRecord, save_record
from leveler.lanes.assignment import Candidate
from leveler.lanes.lead_time_analysis import check_log, first_meetings_from_reading
from leveler.lanes.memory import review
from leveler.lanes.state import read_events
from leveler.learner.event_replay import QUIZ, observed_word, occasions
from leveler.learner.observations import read_log
from leveler.learner.quiz_session import QuizBank
from leveler.learner.reading_events import read_reading_events
from leveler.learner.reading_evidence import page_alignment
from leveler.rewrite.meanings import DEFAULT_LANGUAGES, WordAnswer, recorded_units
from leveler.rewrite.run import write_book
from leveler.scheduling.fsrs7 import Grade
from leveler.text import tags
from leveler.text.lexicon.krdict import KRDICT_FILE
from leveler.text.lexicon.words import StaleIdentity, UnknownWord
from private_repo import current_format_repo
from test_word_block import (
    BOOK,
    GOOD,
    HARD,
    FakeCandidates,
    fake_blocks,
    give,
    logged,
    run_block,
    word_on_show,
)
from test_word_record import EYE, KRDICT_ROWS, SNOW, whole_section_read

# The retold book. Its second section uses 눈 twice: first the eye, then the snow.
SECTIONS = [["민지가 학교에 갔다."], ["아이가 눈을 떴다.", "밖에 눈이 왔다."], ["민지가 웃었다."]]
MEANING_IN_CONTEXT = {EYE: "eyes", SNOW: "snow (falling)"}  # what the record holds for each use
DICTIONARY_MEANING = {EYE: "eye", SNOW: "snow"}  # each word's own equivalent in `KRDICT_ROWS`

# One word that is two entries of the dictionary, named by the first; not in the book.
TODAY_ROWS = """오늘,명사,1,1,today,This day.,초급,201,test
오늘,부사,2,1,today,On this day.,초급,202,test
"""
TODAY_NOUN, TODAY_ADVERB = "krdict:201", "krdict:202"


def write_retelling(private: Path) -> None:
    """The source book (it lists the name 민지) and its retelling in `SECTIONS`."""
    source = private / "books" / "story" / "book.md"
    source.parent.mkdir(parents=True)
    source.write_text("# 장\n\n민지가 학교에 갔다.", encoding="utf-8")
    write_active_run(source, ["민지"])
    records = [
        {
            "id": f"ch00-s{number:02d}-x",
            "title": f"장 ({number + 1}/{len(SECTIONS)})",
            "level": "at level",
            "lost_facts": 0,
            "quiz": [],
            "paragraphs": paragraphs,
        }
        for number, paragraphs in enumerate(SECTIONS)
    ]
    write_book(private / "books", "story", private / "run", records)


def record_the_two_words(app) -> tuple[str, str]:
    """Write the record of the second section as the meanings step does, from the code's
    analysis and a model's answers: the first 눈 is the eye, the second the snow. Returns the
    word ids of the two positions."""
    reader = app.state.reader
    analysed = reader.rendered_chapter(BOOK, 1, from_record=False)
    eye_position, snow_position = [
        word_id
        for word_id, unit in analysed["units"].items()
        if unit.kind == tags.KIND_CONTENT and unit.resolved.lemma == "눈"
    ]
    # code alone reads both as the first of the two equally basic words
    assert {analysed["units"][at].resolved.word for at in (eye_position, snow_position)} == {EYE}
    answers = {
        eye_position: WordAnswer(MEANING_IN_CONTEXT[EYE], EYE, None, None),
        snow_position: WordAnswer(MEANING_IN_CONTEXT[SNOW], SNOW, None, None),
    }
    entries = recorded_units(
        analysed["layout"].paragraph_texts,
        analysed["units"],
        reader.lexicon(revision(reader.settings.lexicon)),
        answers,
        {},
        Counter(),
    )
    assert (entries[snow_position].word, entries[snow_position].decided_by) == (SNOW, BY_MODEL)
    record = SectionRecord(analysed["version"], DEFAULT_LANGUAGES, "a-model", None, entries)
    save_record(reader.books()[BOOK], 1, record)
    return eye_position, snow_position


@pytest.fixture
def homonyms(tmp_path, lexicon_path, learner_args):
    """The app with the dictionary, a learner model, the retold book and the record of its
    second section; `app.state.positions` are the word ids of the eye and of the snow there."""
    private = current_format_repo(tmp_path / "external")
    dictionary = tmp_path / KRDICT_FILE
    dictionary.parent.mkdir(parents=True, exist_ok=True)
    dictionary.write_text(KRDICT_ROWS + TODAY_ROWS, encoding="utf-8")
    write_headwords(tmp_path, {"201": "today", "202": "today"})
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
    write_retelling(private)
    app = create_app(settings, load_quiz_bank=lambda: QuizBank([], []))
    app.state.positions = record_the_two_words(app)
    return app


def book_path(app) -> Path:
    return app.state.reader.books()[BOOK]


def word_index(app):
    reader = app.state.reader
    return reader.lexicon(revision(reader.settings.lexicon)).words


# ---- candidates ------------------------------------------------------------------------------


def test_two_words_of_one_spelling_are_two_candidates_each_with_its_own_meaning(homonyms):
    candidates = homonyms.state.word_blocks.candidates
    path, index = book_path(homonyms), word_index(homonyms)
    assert [word.identity for word in index.words("눈")] == [EYE, SNOW]

    found, _ = candidates.in_text(path, 1, tracked=set())
    spelled_alike = [candidate for candidate in found if index.headword(candidate.word) == "눈"]
    assert [candidate.word for candidate in spelled_alike] == [EYE, SNOW]  # in reading order
    assert [candidate.gloss for candidate in spelled_alike] == ["eye", "snow"]
    for word, meaning in DICTIONARY_MEANING.items():
        assert candidates.dictionary_meanings(word, tags.NOUN) == (meaning,)
    # a word that is the only one of its spelling has the meanings the popup lists for it
    (child,) = index.words("아이")
    popup = homonyms.state.reader.meanings("아이", tags.NOUN)
    assert candidates.dictionary_meanings(child.identity, tags.NOUN) == popup == ("child",)

    # tracking one of the two leaves the other a candidate
    for tracked, other in ((EYE, SNOW), (SNOW, EYE)):
        left, excluded = candidates.in_text(path, 1, tracked={tracked})
        assert other in {candidate.word for candidate in left}
        assert tracked not in {candidate.word for candidate in left}
        assert excluded["already_tracked"] == 1
    # each is first read at its own position, and both are words of the section
    eojeol = candidates.first_occurrences(path, 1, {EYE, SNOW})
    assert set(eojeol) == {EYE, SNOW} and eojeol[EYE] < eojeol[SNOW]
    assert candidates.first_occurrences(path, 1, {SNOW}, start=eojeol[EYE] + 1) == {
        SNOW: eojeol[SNOW]
    }
    assert {EYE, SNOW} <= candidates.words_of_sections(path, 1, 2)
    assert not {EYE, SNOW} & candidates.words_of_sections(path, 0, 1)
    # a section whose text has no per-word record offers no words: which of the words of a
    # spelling a position is, is not settled there
    assert candidates.has_record(path, 1) and not candidates.has_record(path, 0)
    with pytest.raises(ValueError, match="no per-word record"):
        candidates.in_text(path, 0, tracked=set())


# ---- the back of a card ------------------------------------------------------------------------


def test_the_back_of_a_card_is_the_meaning_of_the_coming_use_of_its_own_word(homonyms):
    backs = homonyms.state.word_blocks.card_backs
    path = book_path(homonyms)
    eye_position, snow_position = homonyms.state.positions

    # the snow's card: not the meaning of the eye, though that 눈 comes first in the text
    snow = backs.back(path, SNOW, DICTIONARY_MEANING[SNOW], first_section=1)
    assert (snow.meaning, snow.source, snow.fallback) == (
        "snow (falling)",
        SOURCE_MEANING_IN_CONTEXT,
        None,
    )
    assert [(use.chapter, use.word_id) for use in snow.uses] == [(1, snow_position)]
    assert (snow.coming_uses, snow.coming_uses_without_stored_meaning) == (1, 0)
    eye = backs.back(path, EYE, DICTIONARY_MEANING[EYE], first_section=1)
    assert (eye.meaning, eye.source) == ("eyes", SOURCE_MEANING_IN_CONTEXT)
    assert [(use.chapter, use.word_id) for use in eye.uses] == [(1, eye_position)]
    (eye_use,) = backs.coming_uses(path, EYE, 1)
    (snow_use,) = backs.coming_uses(path, SNOW, 1)
    assert eye_use.eojeol < snow_use.eojeol
    assert {EYE, SNOW} <= backs.recorded_words(path, 1)
    # between the two uses the eye is behind the reader and the snow still ahead
    assert backs.coming_uses(path, EYE, 1, snow_use.eojeol) == []
    assert backs.back(path, SNOW, "snow", 1, snow_use.eojeol).meaning == "snow (falling)"
    # with no use ahead, each card shows what the book last used its own word for
    for word, meaning in MEANING_IN_CONTEXT.items():
        behind = backs.back(path, word, DICTIONARY_MEANING[word], first_section=2)
        assert (behind.meaning, behind.source) == (meaning, SOURCE_MEANING_OF_LAST_USE)
    assert backs.last_use_behind(path, SNOW, 2) == snow_use
    assert backs.last_use_behind(path, EYE, 2) == eye_use


# ---- in a word block ---------------------------------------------------------------------------


class CandidatesWithTheTwoWords(FakeCandidates):
    """As `FakeCandidates`, but the second section's candidates are the two words spelled 눈."""

    def in_text(self, book_path, chapter, tracked, sections_before=0):
        if chapter != 1:
            return super().in_text(book_path, chapter, tracked, sections_before)
        found = [
            Candidate(word, tags.NOUN, 300, 0.4, meaning)
            for word, meaning in DICTIONARY_MEANING.items()
        ]
        return [c for c in found if c.word not in tracked], {"already_tracked": 0}


@pytest.fixture
def blocks(homonyms, lexicon) -> WordBlocks:
    """The app's word blocks with the two words as the second section's candidates; pages are
    read as the reader reads them, from the record."""
    blocks = fake_blocks(homonyms, lexicon, made_up_pages=False)
    blocks.candidates = CandidatesWithTheTwoWords(lexicon)
    return blocks


def test_a_card_word_stored_under_an_identity_the_dictionary_no_longer_has_is_refused(blocks):
    blocks.start(BOOK, 0)
    lines = blocks.log.read_text(encoding="utf-8").replace(EYE, "krdict:1")
    blocks.log.write_text(lines, encoding="utf-8")
    blocks.loaded = None  # as after a restart
    with pytest.raises(UnknownWord):
        blocks.state  # noqa: B018


def test_a_word_joined_to_another_stays_in_the_log_and_is_not_tracked(blocks):
    """The log as the conversion to data format 12 leaves it: the row of a tracked word that is
    one word with another now stands under `words_joined`, with the identity it had."""
    blocks.start(BOOK, 0)
    health = check_log(read_events(blocks.log))
    tracked = list(blocks.state.words)
    events = read_events(blocks.log)
    assignment = next(event for event in events if event["kind"] == "assignment")
    row = {**assignment["words"][0], "word": TODAY_ADVERB}

    assignment["words_joined"] = [{**row, "entry": TODAY_ADVERB, "joined_to": TODAY_NOUN}]
    write_log(blocks.log, events)
    blocks.loaded = None  # the server starts again on this log
    assert list(blocks.state.words) == tracked
    assert check_log(read_events(blocks.log)) == health

    # the same row among the tracked words would be refused
    assignment["words"].append(row)
    write_log(blocks.log, events)
    blocks.loaded = None
    with pytest.raises(StaleIdentity, match=f"{TODAY_ADVERB} is {TODAY_NOUN}"):
        _ = blocks.state


def write_log(path: Path, events: list[dict]) -> None:
    lines = [json.dumps(event, ensure_ascii=False) + "\n" for event in events]
    path.write_text("".join(lines), encoding="utf-8")


def start_with_the_two_cards(blocks: WordBlocks) -> Step:
    """Start the block after the first section and leave the two words spelled 눈 as the only
    words with cards: in the lane whose readings are reviews, taught before their section.
    The lanes are set once the words are assigned, before the block's first decision.
    Returns the step that shows one of them."""
    assign = blocks.assign_sections

    def assign_then_keep(*args):
        assign(*args)
        for word in blocks.state.words.values():
            if word.word in (EYE, SNOW):
                word.lane, word.first_card, word.lead_sections = "C", "lead", 0
            else:
                word.lane = "E"

    blocks.assign_sections = assign_then_keep
    try:
        step = blocks.start(BOOK, 0)
    finally:
        del blocks.assign_sections
    assert word_on_show(blocks, step) in (EYE, SNOW)
    return step


def test_the_two_words_have_separate_cards_that_show_one_spelling_and_their_own_backs(blocks):
    assert {blocks.spelling(EYE), blocks.spelling(SNOW)} == {"눈"}
    step = start_with_the_two_cards(blocks)
    assert {EYE, SNOW} <= set(blocks.state.words)  # both are tracked, each under its identity
    sent = {}  # distinct word -> the item as the page gets it
    while not step.done:
        if blocks.state.showings[step.item.showing].item == "card":  # not the fillers between
            sent[word_on_show(blocks, step)] = step.item
        step = give(blocks, step, *GOOD)
    assert set(sent) == {EYE, SNOW}
    for word in (EYE, SNOW):
        item = sent[word]
        assert item.word == "눈"  # the front is the dictionary form, never the identity
        assert item.to_dict()["word"] == "눈"
        assert item.meaning == MEANING_IN_CONTEXT[word]
        assert item.dictionary_meaning == DICTIONARY_MEANING[word]
    lines = {line["word"]: line for line in logged(blocks, "item_shown") if line["item"] == "card"}
    for word in (EYE, SNOW):  # the log names the distinct word and the back that was shown
        assert lines[word]["card_back"]["meaning"] == MEANING_IN_CONTEXT[word]
    # each has its own memory: one answered again does not review the other
    assert blocks.state.words[EYE].memory is not blocks.state.words[SNOW].memory
    cards = [answer["word"] for answer in logged(blocks, "card_answer")]
    assert cards.count(EYE) == cards.count(SNOW) == 1

    # the quiz, which shows a spelling alone, is told the spellings to keep out
    tracked = blocks.tracked_words()
    assert "눈" in tracked and not {EYE, SNOW} & tracked
    assert tracked == {blocks.spelling(word) for word in blocks.state.words}
    assert len(tracked) < len(blocks.state.words)  # two tracked words, one spelling


def test_a_cards_first_answer_is_evidence_about_its_distinct_word(blocks, homonyms):
    step = start_with_the_two_cards(blocks)
    run_block(blocks, step, lambda word: HARD if word == SNOW else GOOD)
    index = word_index(homonyms)
    settings = homonyms.state.settings
    written = read_log(settings.observations).observations
    evidence = [o for o in written if o.source.startswith("word-block/") and o.word == "눈"]
    by_word = {observation.distinct_word: observation for observation in evidence}
    assert len(evidence) == 2 and set(by_word) == {EYE, SNOW}  # one spelling, two words
    answers = {answer["word"]: answer for answer in logged(blocks, "card_answer")}
    for word, first_tap in ((EYE, "known"), (SNOW, "guess")):
        observation = by_word[word]
        assert observation.id == answers[word]["observation"]
        assert (observation.word, observation.part_of_speech) == ("눈", tags.NOUN)
        assert observation.answer == first_tap
        assert observed_word(observation, index) == word
    # without the distinct word the answer would be booked under the most basic word of the
    # spelling: both cards under the eye
    assert observed_word(replace(by_word[SNOW], distinct_word=None), index) == EYE
    quiz = [o for o in occasions([], evidence, index) if o.channel == QUIZ]
    assert sorted(occasion.word for occasion in quiz) == sorted([EYE, SNOW])
    # the fit keeps a strength for each
    learner = homonyms.state.reader.learner()
    assert {EYE, SNOW} <= set(learner.rows)


def read_second_section(blocks: WordBlocks, app, tapped: str) -> None:
    """Log the reading of the whole second section, as the reader shows it, on one page shown
    now and turned a minute later, with the word at `tapped` tapped after twenty seconds."""
    shown, advance = whole_section_read(app.state.reader, book_path(app), chapter=1)
    start = blocks.now()
    tap = advance.model_copy(
        update={
            "id": uuid4(),
            "kind": "tap",
            "word": tapped,
            "time": start + timedelta(seconds=20),
            "elapsed_ms": 20_000,
        }
    )
    events = [
        shown.model_copy(update={"time": start}),
        tap,
        advance.model_copy(update={"time": start + timedelta(seconds=60)}),
    ]
    blocks.reading_log.append(events)
    blocks.now.tick(seconds=60)


def test_a_reading_of_the_other_word_of_the_spelling_is_no_review_of_a_tracked_word(
    blocks, homonyms
):
    eye_position, snow_position = homonyms.state.positions
    run_block(blocks, start_with_the_two_cards(blocks), lambda word: GOOD)
    before = {word: blocks.state.words[word].memory for word in (EYE, SNOW)}
    blocks.now.tick(hours=2)
    page_start = blocks.now()
    read_second_section(blocks, homonyms, tapped=eye_position)  # the eye is looked up
    blocks.now.tick(days=1)
    blocks.start(BOOK, 1)

    reviews = [r for r in logged(blocks, "reading_review") if r["word"] in (EYE, SNOW)]
    assert {(r["word"], r["occurrence"], r["outcome"], r["grade"]) for r in reviews} == {
        (EYE, eye_position, "tap", "AGAIN"),
        (SNOW, snow_position, "no_tap", "GOOD"),  # the lookup of the eye is no lapse of it
    }
    assert len(reviews) == 2 and all(r["applied"] and r["lane"] == "C" for r in reviews)
    (of_snow,) = [r for r in reviews if r["word"] == SNOW]
    assert of_snow["memory_before"] == before[SNOW].to_dict()
    # read after the tap on the eye and before the page was turned (an estimated time)
    read_at = datetime.fromisoformat(of_snow["review_time"])
    assert timedelta(seconds=20) < read_at - page_start < timedelta(seconds=60)
    assert of_snow["reading_time_is_estimated"] is True
    expected, _ = review(before[SNOW], Grade.GOOD, read_at, 0.80, 0.5)
    assert of_snow["memory_after"] == expected.to_dict()

    # the lead-time look reads the same: the snow's first meeting is its own position, unopened
    reader = homonyms.state.reader
    meetings = first_meetings_from_reading(
        read_reading_events(blocks.reading_log.path),
        lambda shown: page_alignment(shown, reader.units_of_shown_page),
    )
    assert meetings[BOOK, 1, EYE].opened is True
    assert meetings[BOOK, 1, SNOW].opened is False
    assert meetings[BOOK, 1, SNOW].time > meetings[BOOK, 1, EYE].time
