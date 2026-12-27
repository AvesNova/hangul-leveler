"""Matching KRDict entries to Standard dictionary headwords (`text/lexicon/headword_mapping.py`).
Every definition here is made up for the test."""

import csv

import pytest

from leveler.cli import main
from leveler.text.lexicon.headword_mapping import (
    BASIS_LOW_SCORE,
    BASIS_MATCH,
    BASIS_NOT_FOUND,
    BASIS_PAIR,
    BASIS_SAME_CLASS,
    HeadwordMatcher,
    build_headword_table,
    chinese_characters,
    letter_pairs,
    origin_letters,
    spelling,
    unplaced_file,
)
from leveler.text.lexicon.krdict import KRDICT_FILE, STANDARD_HEADWORDS_FILE
from leveler.text.lexicon.standard_dictionary import (
    HeadwordSection,
    SourceEntry,
    StandardHeadword,
    krdict_source_entries,
    standard_headwords,
)
from leveler.text.lexicon.words import WordIndex

BOAT_TEXT = "물 위로 사람을 태우고 다니는 탈것"
FRUIT_TEXT = "가을에 나는 노랗고 달콤한 열매"


def headword(code: str, word: str, origin: str, *sections: tuple[str, str]) -> StandardHeadword:
    return StandardHeadword(
        code, word, origin, tuple(HeadwordSection(name, (text,)) for name, text in sections)
    )


def entry(entry_id: str, word: str, word_class: str, text: str, origin: str = "") -> SourceEntry:
    return SourceEntry(entry_id, word, word_class, int(entry_id), origin, (text,))


BOAT = headword("20", "배02", "", ("명사", BOAT_TEXT))
FRUIT = headword("30", "배03", "", ("명사", FRUIT_TEXT))
DOUBLE = headword("80", "배08", "倍", ("명사", "어떤 수를 두 번 합한 만큼"))


def placed(entries, *headwords):
    """entry id -> (key, basis) of each entry of one spelling."""
    placements = HeadwordMatcher(headwords).place(entries)
    return {p.entry.entry_id: (p.key, p.basis) for p in placements}


def test_a_headword_is_found_by_its_spelling_without_number_and_marks():
    assert [spelling(word) for word in ("배02", "가락-국수", "가^나01")] == [
        "배",
        "가락국수",
        "가나",
    ]


def test_the_origin_is_compared_by_chinese_characters_or_latin_letters():
    assert origin_letters("尖銳하다") == "尖銳"
    assert origin_letters("Café") == "cafe" and chinese_characters("café") == ""
    assert origin_letters("하다") == ""


def test_how_a_short_form_is_made_is_no_part_of_its_meaning():
    assert letter_pairs("‘그것’의 준말") == {"준말"}


def test_entries_go_to_the_headwords_their_definitions_and_origins_fit():
    entries = [
        entry("1", "배", "명사", "노랗고 달콤한 열매"),
        entry("2", "배", "명사", "사람을 태우고 물 위로 다니는 탈것"),
        entry("3", "배", "명사", "두 번 합한 만큼", "倍"),
    ]
    assert placed(entries, BOAT, FRUIT, DOUBLE) == {
        "1": ("stdict:30", BASIS_MATCH),
        "2": ("stdict:20", BASIS_MATCH),
        "3": ("stdict:80", BASIS_MATCH),
    }


def test_entries_of_two_word_classes_can_share_a_headword():
    today = headword("7", "오늘", "", ("명사", "지금 지나가는 이날"), ("부사", "지금 이날에"))
    found = placed(
        [entry("1", "오늘", "명사", "지금 지나는 이날"), entry("2", "오늘", "부사", "이날에")],
        today,
    )
    assert found == {"1": ("stdict:7", BASIS_MATCH), "2": ("stdict:7", BASIS_MATCH)}


def test_of_two_entries_of_one_class_on_one_headword_the_better_one_has_it():
    found = placed(
        [entry("1", "배", "명사", "태우고 떠나는 일"), entry("2", "배", "명사", BOAT_TEXT)], BOAT
    )
    assert found == {"1": ("", BASIS_SAME_CLASS), "2": ("stdict:20", BASIS_MATCH)}


def test_an_entry_no_headword_fits_has_no_key():
    counter = entry("1", "배", "의존 명사", "전혀 상관없는 풀이", "杯")
    assert placed([counter], DOUBLE) == {"1": ("", BASIS_LOW_SCORE)}
    assert placed([counter]) == {"1": ("", BASIS_NOT_FOUND)}


def test_a_noun_and_its_determiner_the_standard_dictionary_lacks_are_one_word():
    noun = entry("1", "가나적", "명사", "가나에 관한 것")
    determiner = entry("2", "가나적", "관형사", "가나에 관한")
    pair = ("pair:가나적", BASIS_PAIR)
    assert placed([noun, determiner]) == {"1": pair, "2": pair}
    # only that pair: not another word class, not another ending
    assert set(placed([noun, entry("2", "가나적", "부사", "가나처럼")]).values()) == {
        ("", BASIS_NOT_FOUND)
    }
    # when one of the two has a headword, the other goes with it
    fits_noun = headword("5", "가나-적", "假名", ("명사", "가나에 관한 것"))
    known = entry("1", "가나적", "명사", "가나에 관한 것", "假名")
    unlike = entry("2", "가나적", "관형사", "다르게 적은 풀이")
    assert placed([known, unlike], fits_noun) == {
        "1": ("stdict:5", BASIS_MATCH),
        "2": ("stdict:5", BASIS_PAIR),
    }


STANDARD_XML = """<?xml version="1.0" encoding="UTF-8"?>
<channel>
 <item><target_code>20</target_code><word_info><word><![CDATA[배02]]></word>
  <pos_info><pos>명사</pos><comm_pattern_info><sense_info><type>일반어</type>
   <definition><![CDATA[물 위로 다니는 탈것]]></definition></sense_info></comm_pattern_info>
  </pos_info>
  <pos_info><pos>의존 명사</pos><comm_pattern_info><sense_info>
   <definition><![CDATA[탈것을 세는 말]]></definition></sense_info></comm_pattern_info></pos_info>
 </word_info></item>
 <item><target_code>80</target_code><word_info><word><![CDATA[배08]]></word>
  <original_language_info><original_language><![CDATA[倍]]></original_language>
  </original_language_info>
  <pos_info><pos>명사</pos></pos_info></word_info></item>
</channel>
"""
KRDICT_XML = """<?xml version="1.0" encoding="UTF-8"?>
<LexicalResource><Lexicon>
 <LexicalEntry att="id" val="1"><feat att="homonym_number" val="1" />
  <feat att="lexicalUnit" val="단어" /><feat att="partOfSpeech" val="명사" />
  <Lemma><feat att="writtenForm" val="배" /></Lemma>
  <Sense att="id" val="1"><feat att="definition" val="물 위로 다니는\x08 탈것" />
   <SenseExample><feat att="example" val="배를 타다." /></SenseExample></Sense></LexicalEntry>
 <LexicalEntry att="id" val="2"><feat att="homonym_number" val="2" />
  <feat att="lexicalUnit" val="단어" /><feat att="partOfSpeech" val="의존 명사" />
  <Lemma><feat att="writtenForm" val="배" /></Lemma>
  <Sense att="id" val="1"><feat att="definition" val="탈것을 세는 말" /></Sense></LexicalEntry>
 <LexicalEntry att="id" val="3"><feat att="lexicalUnit" val="속담" />
  <Lemma><feat att="writtenForm" val="배 타기" /></Lemma></LexicalEntry>
</Lexicon></LexicalResource>
"""
GLOSSES = """lemma,pos,homonym,sense,equivalent,definition,level,krdict_id
배,명사,1,1,boat,,초급,1
배,의존 명사,2,1,boatload,,없음,2
-배,접사,0,1,-bae,,없음,9
"""


@pytest.fixture
def sources(tmp_path):
    """The two dictionaries' directories and a data directory with our KRDict table."""
    for name, text in (("standard", STANDARD_XML), ("krdict", KRDICT_XML)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "001.xml").write_text(text, encoding="utf-8")
    glosses = tmp_path / "data" / KRDICT_FILE
    glosses.parent.mkdir(parents=True)
    glosses.write_text(GLOSSES, encoding="utf-8")
    return tmp_path


def test_the_dictionary_files_are_read(sources):
    boat, double = standard_headwords(sources / "standard")
    assert (boat.code, boat.headword, boat.origin) == ("20", "배02", "")
    assert [section.word_class for section in boat.sections] == ["명사", "의존 명사"]
    assert (double.origin, double.sections[0].definitions) == ("倍", ())
    entries = list(krdict_source_entries(sources / "krdict"))
    assert [found.entry_id for found in entries] == ["1", "2"]  # single words only
    assert entries[0].definitions == ("물 위로 다니는 탈것",)
    with pytest.raises(FileNotFoundError):
        list(standard_headwords(sources / "data"))


def test_the_table_is_built_and_read_as_the_words_it_makes(sources, capsys):
    data = sources / "data"
    directories = [str(sources / "standard"), str(sources / "krdict")]
    main(["lexicon", "headwords", *directories, "--data-dir", str(data)])
    assert "2 entries, 2 match" in capsys.readouterr().out
    table = data / STANDARD_HEADWORDS_FILE
    with open(table, encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [(row["krdict_id"], row["headword_key"], row["standard_headword"]) for row in rows] == [
        ("1", "stdict:20", "배02"),
        ("2", "stdict:20", "배02"),
    ]
    # nothing of a definition is copied from either dictionary
    assert "탈것" not in table.read_text(encoding="utf-8")
    assert len(unplaced_file(table).read_text(encoding="utf-8").splitlines()) == 1
    (boat,) = WordIndex.load(data).words("배")
    assert boat.identity == "krdict:1" and len(boat.entries) == 2


def test_an_entry_the_dictionary_files_lack_stops_the_build(sources):
    glosses = sources / "data" / KRDICT_FILE
    glosses.write_text(GLOSSES + "배,부사,3,1,boatly,,없음,4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="1 entries .* are not in .* .first: 4"):
        build_headword_table(sources / "standard", sources / "krdict", sources / "data")
