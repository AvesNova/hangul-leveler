"""The distinct words of the dictionary and their identities (`text/lexicon/words.py`)."""

import csv

import pytest

from leveler.text import tags
from leveler.text.lexicon.krdict import KRDICT_FILE
from leveler.text.lexicon.words import (
    DictionaryEntry,
    StaleIdentity,
    UnknownWord,
    WordIndex,
    distinct_words,
    is_spelled,
    spelled,
)

EYE = DictionaryEntry("72704", "눈", "명사", 1, "초급", ("eye", "seeing ability"))
MESH = DictionaryEntry("41542", "눈", "명사", 3, "고급", ("mesh",))
SNOW = DictionaryEntry("20198", "눈", "명사", 4, "초급", ("snow",))
TODAY_NOUN = DictionaryEntry("68206", "오늘", "명사", 1, "초급", ("today",))
TODAY_ADVERB = DictionaryEntry("68207", "오늘", "부사", 2, "초급", ("today",))
WRITE = DictionaryEntry("65172", "쓰다", "동사", 1, "초급", ("write",))
WEAR = DictionaryEntry("65173", "쓰다", "동사", 2, "초급", ("wear", "put on"))
BITTER = DictionaryEntry("16488", "쓰다", "형용사", 4, "초급", ("bitter",))
SEE = DictionaryEntry("61190", "보다", "동사", 1, "초급", ("see", "look at"))
TRY = DictionaryEntry("61191", "보다", "보조 동사", 2, "초급", ("boda",))
THAN = DictionaryEntry("26847", "보다", "부사", 4, "초급", ("more",))


def index_of(*entries: DictionaryEntry) -> WordIndex:
    return WordIndex.from_entries(entries)


def test_entries_of_one_word_class_are_distinct_words():
    words = distinct_words([SNOW, EYE, MESH])
    assert [word.identity for word in words] == ["krdict:72704", "krdict:41542", "krdict:20198"]
    assert all(len(word.entries) == 1 for word in words)


def test_one_word_used_in_two_word_classes_is_one_distinct_word():
    (today,) = distinct_words([TODAY_ADVERB, TODAY_NOUN])
    assert today.identity == "krdict:68206"  # the first entry names the word
    assert today.word_classes == {tags.NOUN, tags.ADV}


def test_another_word_class_with_another_meaning_is_another_word():
    words = distinct_words([WRITE, WEAR, BITTER])
    assert [word.identity for word in words] == ["krdict:65172", "krdict:65173", "krdict:16488"]


def test_an_auxiliary_entry_belongs_to_the_only_main_predicate():
    see, than = distinct_words([SEE, TRY, THAN])
    assert [entry.entry_id for entry in see.entries] == ["61190", "61191"]
    assert than.identity == "krdict:26847"


def test_an_auxiliary_entry_stays_apart_when_there_are_several_main_predicates():
    auxiliary = DictionaryEntry("9", "쓰다", "보조 동사", 5, "중급", ("sseuda",))
    assert len(distinct_words([WRITE, WEAR, auxiliary])) == 3


def test_candidates_are_narrowed_by_the_exact_word_class_then_the_coarse_one():
    index = index_of(WRITE, WEAR, BITTER)
    (bitter,) = index.candidates("쓰다", tags.PRED, ("형용사",))
    assert bitter.identity == "krdict:16488"
    assert len(index.candidates("쓰다", tags.PRED, ("동사",))) == 2
    assert len(index.candidates("쓰다", tags.PRED)) == 3
    # the analyser and the dictionary disagree on the class: every word of the headword
    assert len(index.candidates("쓰다", tags.NOUN)) == 3
    assert index.candidates("없다", tags.PRED) == ()


def test_the_default_word_is_the_most_basic_then_the_first():
    index = index_of(MESH, SNOW, EYE)
    assert index.default("눈", tags.NOUN, ("명사",)) == "krdict:72704"
    assert index_of(MESH, SNOW).default("눈", tags.NOUN) == "krdict:20198"


def test_a_form_without_an_entry_is_named_by_its_spelling():
    index = index_of(EYE)
    identity = index.default("클록", tags.NOUN)
    assert identity == spelled("클록") == "spelled:클록"
    assert is_spelled(identity) and not is_spelled("krdict:72704")
    assert index.headword(identity) == "클록"
    assert index.word(identity) is None
    assert index.canonical(identity) == identity


def test_a_stored_identity_is_read_as_the_word_its_entry_belongs_to_now():
    index = index_of(TODAY_NOUN, TODAY_ADVERB)
    assert index.canonical("krdict:68207") == "krdict:68206"
    assert index.headword("krdict:68207") == "오늘"
    assert index.word("krdict:68206").gloss() == "today"


def test_stored_identities_that_are_compared_as_written_must_still_name_their_word():
    index = index_of(TODAY_NOUN, TODAY_ADVERB, EYE)
    index.require_canonical(["krdict:68206", "krdict:72704", "spelled:클록"], "a log")
    # the adverb's entry belongs to the word the noun's entry names: a card stored under it
    # would never meet its word in a text
    with pytest.raises(StaleIdentity, match="1 identities in a log .*krdict:68207 is krdict:68206"):
        index.require_canonical(["krdict:68206", "krdict:68207"], "a log")
    with pytest.raises(UnknownWord):
        index.require_canonical(["krdict:1"], "a log")


def test_an_identity_of_an_entry_the_dictionary_lacks_is_refused():
    index = index_of(EYE)
    with pytest.raises(UnknownWord):
        index.canonical("krdict:1")
    with pytest.raises(UnknownWord):
        index.word("krdict:1")


def test_the_index_is_loaded_from_the_dictionary_table(tmp_path):
    path = tmp_path / KRDICT_FILE
    path.parent.mkdir(parents=True)
    fields = ["lemma", "pos", "homonym", "sense", "equivalent", "definition", "level", "krdict_id"]
    rows = [
        ("눈", "명사", "1", "1", "eye", "", "초급", "72704"),
        ("눈", "명사", "1", "2", "seeing ability; eye", "", "초급", "72704"),
        ("눈", "명사", "4", "1", "snow", "", "초급", "20198"),
        ("이", "조사", "7", "1", "i", "", "없음", "86289"),  # grammar: not a content word
        ("새", "명사", "1", "1", "bird", "", "", "5"),  # no level given
    ]
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(rows)
    index = WordIndex.load(tmp_path)
    eye, snow = index.words("눈")
    assert eye.equivalents == ("eye", "seeing ability")
    assert snow.identity == "krdict:20198"
    assert index.words("이") == ()
    assert index.words("새")[0].level == "없음"
    assert WordIndex.load(tmp_path / "nowhere").words("눈") == ()
