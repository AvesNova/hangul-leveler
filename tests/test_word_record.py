"""The per-word record of a section's text (`books/word_record.py`): the stored file, and that
the page, the learner's evidence and the cards all read a position from it. On made-up books
with a made-up dictionary and a fake model."""

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest

from dictionary_tables import write_headwords
from glossary_runs import activate_for_whole_book, write_active_run
from leveler.app.reader import Reader, revision
from leveler.app.settings import AppSettings
from leveler.books.glossary.store import RunStore, glossary_dir
from leveler.books.glossary.terms import KIND_INVENTED as TERM_INVENTED
from leveler.books.glossary.terms import Term, TermList
from leveler.books.word_record import (
    BY_DEFAULT,
    BY_DICTIONARY,
    BY_MODEL,
    KIND_GRAMMAR,
    KIND_INVENTED,
    KIND_NAME,
    KIND_WORD,
    TRACKED_KINDS,
    Analysis,
    Construction,
    Part,
    RecordedUnit,
    RecordExists,
    SectionRecord,
    changes,
    load_record,
    record_file,
    record_revision,
    save_record,
    stored_record,
)
from leveler.learner.own_words import is_own, own_word
from leveler.learner.reading_events import ReadingEvent
from leveler.learner.reading_evidence import NO_TAP, reading_evidence
from leveler.learner.reading_pages import page_snapshot
from leveler.rewrite.meanings import DEFAULT_LANGUAGES, GRAMMAR_SYSTEM, write_section_record
from leveler.rewrite.run import write_book
from leveler.text import tags
from leveler.text.lexicon.krdict import KRDICT_FILE
from leveler.text.lexicon.words import spelled
from private_repo import answer_read_before, current_format_repo
from test_reading_log import _SNAPSHOT_FIELDS, shown_event, shown_page
from test_rewrite_meanings import fake_calls, letter_of, listed_units, section_model, words_reply

# ---- the stored record ------------------------------------------------------------------------

SNOW_WORD = RecordedUnit(
    end=1,
    form="눈",
    kind=KIND_WORD,
    dictionary_form="눈",
    word_class=tags.NOUN,
    word="krdict:102",
    parts=(),
    decided_by=BY_MODEL,
    analysed_as=None,
    meaning="snow",
    construction=None,
    title=False,
    gloss=None,
    description=None,
    analysis=Analysis((("눈", "NNG", 0, 1),), 0, "exact", None),
)
SUBJECT_MARKER = replace(
    SNOW_WORD,
    end=2,
    form="이",
    kind=KIND_GRAMMAR,
    dictionary_form="이",
    word_class="JKS",
    word=None,
    decided_by=BY_DICTIONARY,
    meaning="subject marker",
    construction=Construction("이/가", ("0:1",)),
    analysis=Analysis((("이", "JKS", 1, 2),), 0, "n/a", None),
)
SNOWMAN = replace(
    SNOW_WORD,
    end=6,
    form="눈사람",
    dictionary_form="눈사람",
    word=spelled("눈사람"),
    parts=(Part("눈", tags.NOUN, "krdict:102"), Part("사람", tags.NOUN, spelled("사람"))),
    decided_by=BY_DICTIONARY,
    meaning=None,
    analysis=Analysis((("눈", "NNG", 3, 4), ("사람", "NNG", 4, 6)), 1, "compound", None),
)
RECORD = SectionRecord(
    "a" * 16,
    DEFAULT_LANGUAGES,
    "a-model",
    "0123456789ab",
    {"0:0": SNOW_WORD, "0:1": SUBJECT_MARKER, "0:3": SNOWMAN},
    {"content_positions": 2, "positions": 3},
)


def with_entry(record: SectionRecord, word_id: str, **changed) -> str:
    """The stored text of `record` with fields of one entry changed, as a file could hold it."""
    data = json.loads(record.to_text())
    data["units"][word_id].update(changed)
    return json.dumps(data, ensure_ascii=False)


def test_a_record_reads_back_from_its_stored_text_as_it_was_written():
    text = RECORD.to_text()
    assert SectionRecord.from_text(text) == RECORD
    assert list(SectionRecord.from_text(text).units) == ["0:0", "0:1", "0:3"]  # reading order
    # one line per position, Korean as written
    unit_lines = [line for line in text.splitlines() if line.startswith(' "0:')]
    assert [json.loads("{" + line.rstrip(",") + "}") for line in unit_lines] == [
        {word_id: unit.to_json()} for word_id, unit in RECORD.units.items()
    ]
    assert '"form": "눈사람"' in text
    assert SNOWMAN.scored_words == ("krdict:102", spelled("사람"))  # a compound: its parts
    assert (SNOW_WORD.scored_words, SUBJECT_MARKER.scored_words) == (("krdict:102",), ())


@pytest.mark.parametrize(
    ("word_id", "changed", "message"),
    [
        ("0:0", {"lemma": "눈"}, "a record entry with keys"),  # a key the format does not have
        ("0:0", {"kind": "verb"}, "unknown kind 'verb'"),
        ("0:0", {"decided_by": "a person"}, "unknown decided_by 'a person'"),
        ("0:1", {"word": "krdict:102"}, "a grammar with word 'krdict:102'"),
        ("0:0", {"word": None}, "a word with word None"),
        (
            "0:0",
            {"construction": {"form": "이/가", "group": ["0:0"]}},
            "a word with a construction",
        ),
    ],
)
def test_a_malformed_entry_is_refused(word_id, changed, message):
    with pytest.raises(ValueError, match=message):
        SectionRecord.from_text(with_entry(RECORD, word_id, **changed))


def test_a_record_with_an_unknown_or_missing_field_is_refused():
    data = json.loads(RECORD.to_text())
    with pytest.raises(ValueError, match="a section record with keys"):
        SectionRecord.from_text(json.dumps({**data, "chapter_version": "a" * 16}))
    del data["languages"]
    with pytest.raises(ValueError, match="a section record with keys"):
        SectionRecord.from_text(json.dumps(data))
    entry = json.loads(RECORD.to_text())["units"]["0:0"]
    del entry["analysis"]
    with pytest.raises(ValueError, match="a record entry with keys"):
        RecordedUnit.from_json(entry)


def test_a_texts_record_is_written_once_unless_it_is_remade(tmp_path):
    book = tmp_path / "story" / "book.md"
    assert stored_record(book, 3) is None and record_revision(book, 3) is None
    assert load_record(book, 3, RECORD.text_version) is None
    path = save_record(book, 3, RECORD)
    assert path == record_file(book, 3) == tmp_path / "story" / "words" / "03.json"
    assert stored_record(book, 3) == RECORD == load_record(book, 3, RECORD.text_version)
    written = (path.read_text(encoding="utf-8"), record_revision(book, 3))
    assert written[1] is not None

    again = replace(RECORD, units={**RECORD.units, "0:0": replace(SNOW_WORD, meaning="eye")})
    with pytest.raises(RecordExists, match="already records text aaaaaaaaaaaaaaaa"):
        save_record(book, 3, again)
    assert (path.read_text(encoding="utf-8"), record_revision(book, 3)) == written
    save_record(book, 3, again, remake=True)
    assert stored_record(book, 3) == again
    assert not (path.parent / "replaced").exists()  # the same text: nothing is kept
    assert stored_record(book, 2) is None  # another section has its own file


def test_the_record_of_an_earlier_text_is_kept_and_found_by_its_version(tmp_path):
    book = tmp_path / "story" / "book.md"
    save_record(book, 0, RECORD)
    later = replace(RECORD, text_version="b" * 16, units={"0:0": SNOW_WORD})
    save_record(book, 0, later)  # another text of the section: no `remake` needed
    kept = tmp_path / "story" / "words" / "replaced" / f"00.{'a' * 16}.json"
    assert kept.is_file()
    assert stored_record(book, 0) == later
    assert load_record(book, 0, "b" * 16) == later
    assert load_record(book, 0, "a" * 16) == RECORD
    assert load_record(book, 0, "c" * 16) is None
    # the record of the text the section has now is still written once
    with pytest.raises(RecordExists):
        save_record(book, 0, later)
    # a third text: both earlier records are kept
    save_record(book, 0, replace(RECORD, text_version="c" * 16))
    assert [load_record(book, 0, version * 16).text_version[0] for version in "abc"] == [
        "a",
        "b",
        "c",
    ]
    assert load_record(book, 0, "b" * 16) == later


def test_changes_list_what_a_remade_record_says_differently():
    assert changes(RECORD, RECORD) == []
    remade = replace(
        RECORD,
        units={
            "0:0": replace(SNOW_WORD, word="krdict:101", meaning="eye"),
            "0:1": replace(SUBJECT_MARKER, construction=Construction("이/가", ("0:0", "0:1"))),
            "0:3": replace(SNOWMAN, kind=KIND_NAME, word=None, parts=(), meaning="Snowman"),
            "0:7": SUBJECT_MARKER,
        },
    )
    assert changes(RECORD, remade) == [
        "0:0 눈: word 'krdict:102' -> 'krdict:101'",
        "0:0 눈: meaning 'snow' -> 'eye'",
        "0:1 이: construction changed",
        "0:3 눈사람: kind 'word' -> 'name'",
        f"0:3 눈사람: word {spelled('눈사람')!r} -> None",
        f"0:3 눈사람: parts {SNOWMAN.parts!r} -> ()",
        "0:3 눈사람: meaning None -> 'Snowman'",
        "0:7 이: added",
    ]
    assert changes(remade, RECORD)[-1] == "0:7 이: removed"
    # what no reader or learner sees is no change
    unseen = replace(RECORD, model="another-model", counts={}, prompt_version=None)
    assert changes(RECORD, unseen) == []
    with pytest.raises(ValueError, match="the records are of different texts"):
        changes(RECORD, replace(RECORD, text_version="b" * 16))


# ---- a reader with a dictionary that has a homonym -------------------------------------------

EYE = "krdict:101"  # what code alone gives 눈: the first of two words of the most basic level
SNOW = "krdict:102"
KRDICT_ROWS = """lemma,pos,homonym,sense,equivalent,definition,level,krdict_id,source
눈,명사,1,1,eye,The organ you see with.,초급,101,test
눈,명사,2,1,snow,Frozen rain that falls in winter.,초급,102,test
아이,명사,0,1,child,A young person.,초급,103,test
보다,동사,1,1,see; look at,To know a thing with the eyes.,초급,104,test
웃다,동사,0,1,laugh; smile,To show joy with the face.,초급,105,test
오다,동사,0,1,come,To move to this place.,초급,106,test
"""
REWRITE = "story-rewrite"


def reader_with_dictionary(tmp_path, lexicon_path) -> Reader:
    """A reader on an empty private repository whose data directory holds `KRDICT_ROWS`."""
    private = current_format_repo(tmp_path / "private")
    answer_read_before(private, "book", "story")
    dictionary = tmp_path / KRDICT_FILE
    dictionary.parent.mkdir(parents=True)
    dictionary.write_text(KRDICT_ROWS, encoding="utf-8")
    write_headwords(tmp_path)
    settings = AppSettings(
        lexicon=lexicon_path,
        private_repo=private,
        data_dir=tmp_path,
        observations=tmp_path / "no-observations.jsonl",
        facts=tmp_path / "no-facts.json",
        cache_dir=tmp_path / "cache",
        prepare_plans_on_startup=False,
    )
    return Reader(settings)


def plain_book(reader: Reader, text: str) -> Path:
    """A book as it is, not retold: one chapter with `text`."""
    path = reader.books_dir / "book" / "book.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# 장\n\n{text}", encoding="utf-8")
    return path


def retold_book(reader: Reader, paragraphs: list[str]) -> Path:
    """A retold book of one section with `paragraphs`; its source book lists the name 민지."""
    source = reader.books_dir / "story" / "book.md"
    source.parent.mkdir(parents=True)
    source.write_text("# 장\n\n민지가 눈을 보았다.", encoding="utf-8")
    write_active_run(source, ["민지"])
    section = {
        "id": "ch00-s01-x",
        "title": "장 (1/1)",
        "level": "at level",
        "lost_facts": 0,
        "number": 1,
        "count": 1,
        "paragraphs": paragraphs,
    }
    write_book(reader.books_dir, "story", reader.settings.private_repo / "run", [section])
    return reader.books()[REWRITE]


def model_that_reads_snow(names: tuple[str, ...] = (), chosen: str = "snow"):
    """A fake glosser: of lettered words it picks the one described as `chosen` ("none": none
    of them), the written forms in `names` it calls names, and every grammar piece is its own
    point."""

    def decide(unit):
        if unit.written in names:
            return {"kind": "name"}
        if not unit.lettered:
            return {}
        return {"entry": "none" if chosen == "none" else letter_of(unit, chosen)}

    def model(system, messages):
        if system == GRAMMAR_SYSTEM:
            return section_model("job")(system, messages)
        return words_reply(listed_units(messages), decide)

    return model


def write_record(reader: Reader, path: Path, chapter: int, model) -> SectionRecord:
    """Write the record of the section's text as `leveler rewrite meanings` does: from the
    code's analysis of it and the answers of `model`."""
    book = path.parent.name
    analysed = reader.rendered_chapter(book, chapter, from_record=False)
    calls_directory = path.parent / "words"
    record = write_section_record(
        fake_calls(calls_directory, model),
        reader.lexicon(revision(reader.settings.lexicon)),
        DEFAULT_LANGUAGES,
        analysed["version"],
        analysed["layout"].paragraph_texts,
        analysed["units"],
        f"{book}/{chapter}",
    )
    save_record(path, chapter, record)
    return record


def page_of(reader: Reader, path: Path, chapter: int = 0) -> dict:
    title, body = reader.chapters(path)[chapter]
    return reader.page(path, chapter, title, body)


def whole_section_read(reader: Reader, path: Path, chapter: int = 0) -> list[ReadingEvent]:
    """The events of a reader who had the whole section's text, as it is now, on one page and
    turned it after a minute: the "shown" event the page logs, and the "advance"."""
    book = path.parent.name
    analysed = reader.rendered_chapter(book, chapter)
    layout = analysed["layout"]
    place = {"chapter": chapter, "version": analysed["version"], "end": len(layout.groups)}
    snapshot = page_snapshot(layout, 0, len(layout.groups))
    shown = shown_page(snapshot, analysed["units"], book=book).model_copy(update=place)
    advance = shown_event(
        kind="advance",
        book=book,
        baseline=None,
        visit=shown.visit,
        page_view=shown.page_view,
        elapsed_ms=60_000,
        **place,
        **dict.fromkeys(_SNAPSHOT_FIELDS),
    )
    return [shown, advance]


def without_identity(words: dict[str, dict]) -> dict[str, dict]:
    """A page's words without the distinct word of each: what its popups are drawn from."""
    return {
        word_id: {name: value for name, value in word.items() if name != "word"}
        for word_id, word in words.items()
    }


def ids_of(units: dict[str, RecordedUnit], form: str) -> list[str]:
    """The positions of a record that are written as `form`."""
    return [word_id for word_id, unit in units.items() if unit.form == form]


def test_the_page_the_evidence_and_the_cards_give_every_position_the_same_kind_and_word(
    tmp_path, lexicon_path
):
    reader = reader_with_dictionary(tmp_path, lexicon_path)
    path = retold_book(reader, ["민지가 눈을 보았다. 토리가 웃었다.", "눈이 왔다."])
    by_code = reader.rendered_chapter(REWRITE, 0, from_record=False)["units"]
    record = write_record(reader, path, 0, model_that_reads_snow(names=("토리",)))

    page = page_of(reader, path)
    for_cards = reader.rendered_chapter(REWRITE, 0)["units"]
    shown, advance = whole_section_read(reader, path)
    as_evidence = {(unit.start, unit.end): unit for unit in reader.units_of_shown_page(shown)}
    assert list(page["words"]) == list(for_cards) == list(shown.spans) == list(record.units)
    assert len(as_evidence) == len(record.units)
    for word_id, entry in record.units.items():
        on_page, card_unit = page["words"][word_id], for_cards[word_id]
        evidence_unit = as_evidence[shown.spans[word_id]]
        kinds = {on_page["kind"], card_unit.kind, evidence_unit.kind, entry.tappable_kind}
        assert len(kinds) == 1, (word_id, kinds)
        words = {
            on_page["word"],
            card_unit.resolved.word or None,
            evidence_unit.word or None,
            entry.word,
        }
        assert len(words) == 1, (word_id, words)
        assert (entry.word is not None) == (entry.kind in TRACKED_KINDS)

    # the homonym: the word the model chose, not the one code alone gives
    first_snow, second_snow = ids_of(record.units, "눈")
    for snow in (first_snow, second_snow):
        assert by_code[snow].resolved.word == EYE
        assert (record.units[snow].word, record.units[snow].decided_by) == (SNOW, BY_MODEL)
        assert page["words"][snow]["word"] == SNOW and page["words"][snow]["kind"] == "content"
    # the name the model found: a content word to code, a name everywhere once recorded
    (found_name,) = ids_of(record.units, "토리")
    assert (by_code[found_name].kind, by_code[found_name].resolved.word) == (
        "content",
        spelled("토리"),
    )
    assert record.units[found_name].kind == KIND_NAME
    assert (page["words"][found_name]["kind"], page["words"][found_name]["word"]) == ("name", None)
    assert page["words"][found_name]["baseline"] is None
    # the name the book's list holds is a name to both
    (listed_name,) = ids_of(record.units, "민지")
    assert by_code[listed_name].kind == page["words"][listed_name]["kind"] == "name"

    # the evidence of the page read: one outcome per word position, under the recorded word, and
    # one per name, under the book's own word (the source book's)
    evidence = reading_evidence([shown, advance], reader.units_of_shown_page)
    assert {row.outcome for row in evidence} == {NO_TAP}
    names = [own_word("story", "민지"), own_word("story", "토리")]
    of_dictionary = [row for row in evidence if not is_own(row.word)]
    assert sorted(row.word for row in of_dictionary) == sorted(
        entry.word for entry in record.units.values() if entry.kind in TRACKED_KINDS
    )
    assert sorted(row.word for row in evidence if is_own(row.word)) == names
    booked = [row.word for row in evidence]
    assert booked.count(SNOW) == 2 and EYE not in booked
    assert spelled("토리") not in booked and spelled("민지") not in booked
    assert page["difficulty"]["content_tokens"] == len(of_dictionary)


def test_a_section_read_as_the_book_has_it_gets_a_record_the_page_is_built_from(
    tmp_path, lexicon_path
):
    reader = reader_with_dictionary(tmp_path, lexicon_path)
    path = plain_book(reader, "아이가 눈을 보았다.")
    before = page_of(reader, path)
    assert before["context"] == {} and before["constructions"] == {}
    (snow,) = [word_id for word_id, word in before["words"].items() if word["lemma"] == "눈"]
    assert before["words"][snow]["word"] == EYE

    record = write_record(reader, path, 0, model_that_reads_snow())
    assert record.text_version == before["version"]
    assert record_file(path, 0) == path.parent / "words" / "00.json"

    def no_analysis(*arguments, **options):
        raise AssertionError("a text that has its record is not analysed again")

    reader.background.wait()
    reader.analyse_blocks = reader.resolve_page = no_analysis
    page = page_of(reader, path)
    assert page["version"] == before["version"]
    assert page["paragraphs"] == before["paragraphs"] and page["layout"] == before["layout"]
    assert list(page["words"]) == list(record.units)
    # the popup of each position is what the analysis gave it, drawn from the record alone
    assert without_identity(page["words"]) == without_identity(before["words"])
    # every position shows the meaning the record holds for it, as written
    assert page["context"] == {word_id: unit.meaning for word_id, unit in record.units.items()}
    assert page["context"][snow] == "눈 here" and None not in page["context"].values()
    grammar = [word_id for word_id, unit in record.units.items() if unit.kind == KIND_GRAMMAR]
    assert grammar and page["constructions"] == {
        word_id: {"form": record.units[word_id].dictionary_form, "group": [word_id]}
        for word_id in grammar
    }
    # identities are the record's
    assert page["words"][snow]["word"] == SNOW
    assert {word_id: word["word"] for word_id, word in page["words"].items()} == {
        word_id: unit.word for word_id, unit in record.units.items()
    }
    # so is what the cards and the evidence read
    assert reader.rendered_chapter("book", 0)["units"][snow].meaning == "눈 here"
    shown, advance = whole_section_read(reader, path)
    booked = [row.word for row in reading_evidence([shown, advance], reader.units_of_shown_page)]
    assert SNOW in booked and EYE not in booked


def test_a_listed_invented_term_keeps_its_gloss_in_the_record_and_on_the_page(
    tmp_path, lexicon_path
):
    reader = reader_with_dictionary(tmp_path, lexicon_path)
    path = plain_book(reader, "루미나크가 눈을 보았다.")
    store = RunStore(glossary_dir(path) / "20260101-000000-test")
    store.create({"run_id": store.run_id, "settings": {"step_characters": 8000}})
    term = Term("루미나크", TERM_INVENTED, "lights the market", 1, 0, gloss="glow moth")
    store.write_terms(TermList([term]))
    activate_for_whole_book(path, store.run_id)
    before = page_of(reader, path)
    (moth,) = [word_id for word_id, word in before["words"].items() if word["lemma"] == "루미나크"]
    assert (before["words"][moth]["kind"], before["words"][moth]["meanings"]) == (
        "name",
        ("glow moth", "lights the market"),
    )
    assert before["words"][moth]["description"] is True

    record = write_record(reader, path, 0, model_that_reads_snow())
    entry = record.units[moth]
    assert (entry.kind, entry.gloss, entry.word) == (KIND_INVENTED, "glow moth", None)
    assert entry.description == "lights the market"  # what the list said by this passage
    assert (entry.decided_by, entry.meaning) == (BY_DICTIONARY, None)  # no model was asked
    page = page_of(reader, path)
    assert without_identity(page["words"]) == without_identity(before["words"])
    assert moth not in page["context"]
    assert reader.rendered_chapter("book", 0)["units"][moth].gloss == "glow moth"
    # an invented word is no distinct word of the learner: no card can be made of it
    index = reader.lexicon(revision(reader.settings.lexicon)).words
    words = {index.headword(unit.word) for unit in record.units.values() if unit.word}
    assert "눈" in words and "루미나크" not in words


def test_a_gloss_event_says_whether_a_description_was_shown():
    fields = dict(
        id=uuid4(),
        visit=uuid4(),
        page_view=uuid4(),
        book="book",
        chapter=0,
        version="a" * 16,
        time=datetime.now(UTC),
        elapsed_ms=0,
        start=0,
        end=3,
        word="0:0",
    )
    shown = ReadingEvent(kind="gloss", meaning_shown=True, description_shown=True, **fields)
    assert shown.description_shown is True
    assert ReadingEvent(kind="gloss", meaning_shown=False, **fields).description_shown is None
    with pytest.raises(ValueError, match="Only gloss events"):
        ReadingEvent(kind="tap", description_shown=True, **fields)


def word_of_snow(reader: Reader, events: list[ReadingEvent]) -> list[str]:
    """The distinct words the evidence of a page read books its 눈 under."""
    index = reader.lexicon(revision(reader.settings.lexicon)).words
    evidence = reading_evidence(events, reader.units_of_shown_page)
    return [row.word for row in evidence if index.headword(row.word) == "눈"]


def test_a_page_of_an_earlier_text_is_read_by_the_record_kept_for_that_text(tmp_path, lexicon_path):
    reader = reader_with_dictionary(tmp_path, lexicon_path)
    path = plain_book(reader, "아이가 눈을 보았다.")
    first = write_record(reader, path, 0, model_that_reads_snow())
    read_first = whole_section_read(reader, path)
    assert word_of_snow(reader, read_first) == [SNOW]

    # the section is written again: its new text has no record yet and is read as code
    # analyses it; the page of the first text is still read by the first text's record
    plain_book(reader, "아이가 눈을 보았다. 아이가 웃었다.")
    read_second = whole_section_read(reader, path)
    assert read_second[0].version != first.text_version
    assert page_of(reader, path)["context"] == {}
    assert word_of_snow(reader, read_second) == [EYE]
    assert word_of_snow(reader, read_first) == [SNOW]

    # the new text gets its record (the model picks no word: the most basic one stays); the
    # first text's record is kept beside it, and each page is read by its own text's record
    second = write_record(reader, path, 0, model_that_reads_snow(chosen="none"))
    kept = path.parent / "words" / "replaced" / f"00.{first.text_version}.json"
    assert kept.is_file() and stored_record(path, 0) == second
    assert load_record(path, 0, first.text_version) == first
    (snow,) = ids_of(second.units, "눈")
    assert (second.units[snow].word, second.units[snow].decided_by) == (EYE, BY_DEFAULT)
    assert word_of_snow(reader, read_first) == [SNOW]
    assert word_of_snow(reader, read_second) == [EYE]
    assert page_of(reader, path)["context"][snow] == "눈 here"
    spans_of_first = reader.units_of_shown_page(read_first[0])
    assert [(unit.lemma, unit.kind, unit.word or None) for unit in spans_of_first] == [
        (unit.dictionary_form, unit.tappable_kind, unit.word) for unit in first.units.values()
    ]


def test_a_page_of_a_text_without_a_record_is_read_by_the_codes_analysis(tmp_path, lexicon_path):
    reader = reader_with_dictionary(tmp_path, lexicon_path)
    path = plain_book(reader, "토리가 눈을 보았다.")
    read_unrecorded = whole_section_read(reader, path)  # read before any record was written
    by_code = reader.units_of_shown_page(read_unrecorded[0])
    assert word_of_snow(reader, read_unrecorded) == [EYE]

    # another text of the section gets a record: the page of the unrecorded text reads as before
    plain_book(reader, "눈이 왔다.")
    write_record(reader, path, 0, model_that_reads_snow())
    read_recorded = whole_section_read(reader, path)
    assert word_of_snow(reader, read_recorded) == [SNOW]
    assert load_record(path, 0, read_unrecorded[0].version) is None
    assert reader.units_of_shown_page(read_unrecorded[0]) == by_code
    assert word_of_snow(reader, read_unrecorded) == [EYE]
    (name,) = [unit for unit in by_code if unit.lemma == "토리"]
    assert (name.kind, name.word) == ("content", spelled("토리"))  # no model looked at it
