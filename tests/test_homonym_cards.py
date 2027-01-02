"""Two words that share a spelling are two words to the cards: each has its own card and back,
its own evidence and its own reading reviews. On a made-up retold book and a made-up dictionary
whose 눈 is two nouns (the eye and the snow); the record of the book's second section says which is
which."""

import json
import shutil
from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest

from dictionary_tables import write_glosses_and_phrases, write_headwords
from glossary_runs import write_active_run
from leveler.app.main import create_app
from leveler.app.reader import revision
from leveler.app.settings import AppSettings
from leveler.app.study_blocks import StudyLogUnreadable
from leveler.books.word_record import BY_MODEL, SectionRecord, save_record
from leveler.learner.event_replay import QUIZ, observed_word, occasions
from leveler.learner.item_bank import Item
from leveler.learner.quiz_answers import PhoneAnswer
from leveler.learner.quiz_session import QuizBank
from leveler.learner.screen_times import ScreenTime, ScreenTimes
from leveler.rewrite.meanings import DEFAULT_LANGUAGES, WordAnswer, recorded_units
from leveler.rewrite.run import write_book
from leveler.scheduling.fsrs7 import Grade
from leveler.stored import append_jsonl
from leveler.study.settings import StudySettings
from leveler.study.word_memory import FROM_CARD, FROM_READING
from leveler.text import tags
from leveler.text.lexicon.krdict import KRDICT_FILE
from leveler.text.lexicon.words import StaleIdentity, UnknownWord
from private_repo import current_format_repo
from study_lines import NOW, PASS, StudyLog, numbers_of
from test_study_numbers import START
from test_word_record import EYE, KRDICT_ROWS, SNOW, whole_section_read

COME = "krdict:106"
BOOK = "story-rewrite"
# The retold book. Its second section uses 눈 twice: first the eye, then the snow.
SECTIONS = [["민지가 학교에 갔다."], ["아이가 눈을 떴다.", "밖에 눈이 왔다."], ["민지가 웃었다."]]
MEANING_IN_CONTEXT = {EYE: "eyes", SNOW: "snow (falling)"}  # what the record holds for each use
DICTIONARY_MEANING = {EYE: "eye", SNOW: "snow"}  # each word's own equivalent in `KRDICT_ROWS`

# One word that is two entries of the dictionary, named by the first; not in the book.
TODAY_ROWS = """오늘,명사,1,1,today,This day.,초급,201,test
오늘,명사,1,2,(no equivalent expression),These days.,초급,201,test
오늘,명사,1,3,nowadays,The present time.,초급,201,test
오늘,부사,2,1,today,On this day.,초급,202,test
"""
# A word whose English equivalents are only its romanisation.
WITHIN_ROWS = """내,의존 명사,0,1,nae,Within a range.,초급,301,test
내,의존 명사,0,2,nae,During a time.,초급,301,test
"""
WITHIN = "krdict:301"
TODAY_NOUN, TODAY_ADVERB = "krdict:201", "krdict:202"
PHRASES = [
    ("101", 1, "눈을 보다."),
    ("101", 1, "아이의 눈."),
    ("102", 1, "아이의 눈."),  # listed under both words: it does not say which
    ("102", 1, "오는 눈."),
    ("201", 2, "오늘의 아이."),  # of a sense with no meaning to show
    ("202", 1, "아이가 오늘 오다."),
    ("201", 1, "오늘 웃는 아이."),
    ("201", 3, "오늘 웃는 아이."),  # listed under two meanings: a back can not say which
    ("201", 1, "오늘 본 아이."),
    ("201", 2, "오늘 본 아이."),  # one of the two has no meaning to show
    ("201", 1, "오늘 아이가 웃다."),
    ("202", 1, "오늘 아이가 웃다."),  # listed twice with one meaning
]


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
            "number": number + 1,
            "count": len(SECTIONS),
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
    dictionary.write_text(KRDICT_ROWS + TODAY_ROWS + WITHIN_ROWS, encoding="utf-8")
    write_headwords(tmp_path, {"201": "today", "202": "today"})
    write_glosses_and_phrases(private, KRDICT_ROWS + TODAY_ROWS + WITHIN_ROWS, PHRASES)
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


# ---- the fronts --------------------------------------------------------------------------------


def test_two_words_of_a_spelling_are_homonyms_and_two_word_classes_of_a_word_are_not(homonyms):
    fronts = homonyms.state.study_blocks.fronts
    assert fronts.has_homonyms(EYE) and fronts.has_homonyms(SNOW)
    assert not fronts.has_homonyms(TODAY_NOUN)
    # a word has the phrases of all its entries
    assert [phrase.text for phrase in fronts.phrases(TODAY_NOUN)] == [
        "오늘 아이가 웃다.",
        "아이가 오늘 오다.",
    ]
    assert [s.meaning for s in fronts.senses(TODAY_NOUN)] == ["today", "nowadays", "today"]
    # and the phrase says which word of the spelling is asked
    assert [phrase.text for phrase in fronts.phrases(EYE)] == ["눈을 보다."]
    assert [phrase.text for phrase in fronts.phrases(SNOW)] == ["오는 눈."]


def test_a_back_adds_the_definition_when_the_equivalent_is_only_a_romanisation(homonyms):
    back = homonyms.state.study_blocks.fronts.back(
        WITHIN, {"kind": "bare", "sense": {"entry": "301", "number": 2}}, "nae"
    )
    assert back["meaning"] == "nae — During a time."
    assert back["first_sense"] == {"entry": "301", "number": 1, "meaning": "nae — Within a range."}


def test_a_word_that_is_not_the_most_basic_of_its_spelling_needs_a_phrase_to_be_asked(homonyms):
    fronts, settings = homonyms.state.study_blocks.fronts, StudySettings()
    words = (EYE, SNOW, COME, TODAY_NOUN, "spelled:없는말")

    def asked(chance_of_come: float) -> list[bool]:
        numbers = numbers_of(words, StudyLog(), chance=[0.4, 0.4, chance_of_come, 0.4, 0.4])
        return fronts.can_be_asked(numbers, settings).tolist()

    assert asked(0.8) == [True, True, True, True, False]
    assert asked(0.79) == [True, False, True, True, False]


# ---- in the study blocks -----------------------------------------------------------------------


def log_with_the_two_cards(app, words=(EYE, SNOW)) -> StudyLog:
    """Write a study log in which each of `words` was taught, passed, a day after `NOW`."""
    log = StudyLog()
    log.start()
    for number, word in enumerate(words):
        at = NOW + timedelta(minutes=number)
        log.answer(log.show(word, "teach", at), PASS if word == EYE else "guess", at)
    log.end(at=NOW + timedelta(minutes=5))
    path = app.state.reader.study_log
    path.parent.mkdir(parents=True, exist_ok=True)
    for line in log.lines:
        append_jsonl(path, line)
    return log


def test_a_card_word_stored_under_an_identity_the_dictionary_no_longer_has_is_refused(homonyms):
    log_with_the_two_cards(homonyms, ["krdict:1"])
    with pytest.raises(StudyLogUnreadable) as raised:
        homonyms.state.study_blocks.state  # noqa: B018
    assert isinstance(raised.value.__cause__, UnknownWord)


def test_a_card_word_that_is_one_with_another_word_now_is_refused(homonyms):
    log_with_the_two_cards(homonyms, [TODAY_ADVERB])
    with pytest.raises(StudyLogUnreadable, match=f"{TODAY_ADVERB} is {TODAY_NOUN}") as raised:
        homonyms.state.study_blocks.state  # noqa: B018
    assert isinstance(raised.value.__cause__, StaleIdentity)


def test_the_two_words_have_one_front_their_own_cards_and_one_spelling_for_the_quiz(homonyms):
    log_with_the_two_cards(homonyms)
    blocks = homonyms.state.study_blocks
    assert {blocks.fronts.spelling(word) for word in (EYE, SNOW)} == {"눈"}
    cards = blocks.state.cards
    assert set(cards) == {EYE, SNOW}
    for word, meaning in DICTIONARY_MEANING.items():
        front = {"kind": "bare", "sense": {"entry": word.split(":")[1], "number": 1}}
        assert blocks.fronts.back(word, front, "its gloss")["meaning"] == meaning
    # the vocabulary quiz, which shows a spelling alone, is told the spellings to keep out
    assert blocks.words_in_study() == {"눈"}


def test_a_bare_answer_to_a_shared_spelling_is_not_logged(homonyms):
    quiz, log = homonyms.state.quiz, homonyms.state.settings.observations
    # a plan from before shared spellings left the quiz
    quiz._bank = QuizBank([Item("눈", tags.NOUN, 500, "eye", "krdict")], [])
    plan = quiz.start("validation", 1)
    screens = tuple(
        ScreenTime(name, "2026-12-03T09:14:00+09:00", "2026-12-03T09:14:01+09:00", 1000, None)
        for name in plan.items[0].follow_up.screens
    )
    times = ScreenTimes("2026-12-03T09:10:00+09:00", "Asia/Seoul", screens)
    before = log.read_bytes()
    with pytest.raises(ValueError, match="several words are spelled '눈'"):
        quiz.record(plan.session_id, [PhoneAnswer("눈", "known", 900, "known", times)], [], [], [])
    assert log.read_bytes() == before


def test_a_cards_first_answer_is_evidence_about_its_distinct_word(homonyms):
    log_with_the_two_cards(homonyms)
    index = word_index(homonyms)
    evidence = homonyms.state.reader.block_answers()
    by_word = {observation.distinct_word: observation for observation in evidence}
    assert len(evidence) == 2 and set(by_word) == {EYE, SNOW}  # one spelling, two words
    for word, first_tap in ((EYE, "known"), (SNOW, "guess")):
        observation = by_word[word]
        assert (observation.word, observation.answer) == ("눈", first_tap)
        assert observed_word(observation, index) == word
    with pytest.raises(ValueError, match="눈"):  # without it, nobody could say which of the two
        observed_word(replace(by_word[SNOW], distinct_word=None), index)
    quiz = [o for o in occasions([], evidence, index) if o.channel == QUIZ]
    assert sorted(occasion.word for occasion in quiz) == sorted([EYE, SNOW])
    # the fit keeps a strength for each
    learner = homonyms.state.reader.learner()
    assert {EYE, SNOW} <= set(learner.rows)


def read_second_section(app, start: datetime, tapped: str) -> None:
    """Log the reading of the whole second section, as the reader shows it, on one page shown
    at `start` and turned a minute later, with the word at `tapped` tapped after twenty
    seconds."""
    shown, advance = whole_section_read(app.state.reader, book_path(app), chapter=1)
    tap = advance.model_copy(
        update={
            "id": uuid4(),
            "kind": "tap",
            "word": tapped,
            "time": start + timedelta(seconds=20),
            "elapsed_ms": 20_000,
        }
    )
    app.state.reader.reading_log.append(
        [
            shown.model_copy(update={"time": start}),
            tap,
            advance.model_copy(update={"time": start + timedelta(seconds=60)}),
        ]
    )


def test_a_reading_of_the_other_word_of_the_spelling_is_no_review_of_a_card(homonyms):
    eye_position, _ = homonyms.state.positions
    log_with_the_two_cards(homonyms)
    page_start = NOW + timedelta(hours=2)
    read_second_section(homonyms, page_start, tapped=eye_position)  # the eye is looked up
    blocks, now = homonyms.state.study_blocks, NOW + timedelta(days=1)
    homonyms.state.reader.card_start.write_text(json.dumps(START), encoding="utf-8")
    blocks.take_in_first_sights(now, homonyms.state.reader.learner())
    memories = blocks.numbers.logs.memories(now).memories
    (card, of_eye), (_, of_snow) = (memories[word].steps for word in (EYE, SNOW))
    assert card.event.source == FROM_CARD and of_eye.event.source == FROM_READING
    assert of_eye.event.grade == Grade.AGAIN
    assert of_snow.event.grade is None  # the lookup of the eye is no lapse of it
    # read after the tap on the eye and before the page was turned (an estimated time)
    assert timedelta(seconds=20) < of_snow.event.at - page_start < timedelta(seconds=60)
