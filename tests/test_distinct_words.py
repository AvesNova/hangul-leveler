"""The distinct words of the dictionary and their identities (`text/lexicon/words.py`)."""

from dataclasses import replace

import pytest

from dictionary_tables import write_headwords
from leveler.learner.features import NO_ENTRY, UNKNOWN, WordFeatureSource
from leveler.text import tags
from leveler.text.analyser import READER_MODEL, Morph, shared_analyser, units_from_morphs
from leveler.text.lexicon.krdict import KRDICT_FILE, STANDARD_HEADWORDS_FILE
from leveler.text.lexicon.table import Entry, Lexicon, Resolved
from leveler.text.lexicon.words import (
    DictionaryEntry,
    StaleIdentity,
    UnknownWord,
    WordIndex,
    distinct_words,
    is_spelled,
    spelled,
)
from leveler.text.resolver import Resolver
from leveler.text.scorer import scored_words

EYE = DictionaryEntry("72704", "눈", "명사", 1, "초급", ("eye", "seeing ability"))
MESH = DictionaryEntry("41542", "눈", "명사", 3, "고급", ("mesh",))
SNOW = DictionaryEntry("20198", "눈", "명사", 4, "초급", ("snow",))
TODAY = "standard:오늘"  # keys of the headwords in the standard dictionary, opaque to the code
TODAY_NOUN = DictionaryEntry("68206", "오늘", "명사", 1, "초급", ("today",), "", TODAY)
TODAY_ADVERB = DictionaryEntry("68207", "오늘", "부사", 2, "초급", ("today",), "", TODAY)
WRITE = DictionaryEntry("65172", "쓰다", "동사", 1, "초급", ("write",))
WEAR = DictionaryEntry("65173", "쓰다", "동사", 2, "초급", ("wear", "put on"))
BITTER = DictionaryEntry("16488", "쓰다", "형용사", 4, "초급", ("bitter",))
SEE = DictionaryEntry("61190", "보다", "동사", 1, "초급", ("see", "look at"), "", "standard:보다01")
TRY = DictionaryEntry("61191", "보다", "보조 동사", 2, "초급", ("boda",), "", "standard:보다01")
THAN = DictionaryEntry("26847", "보다", "부사", 4, "초급", ("more",), "", "standard:보다02")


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


def test_the_headword_decides_and_not_the_equivalents():
    # one headword, no equivalent in common; two headwords, the same equivalent
    grow = DictionaryEntry("1", "크다", "동사", 1, "초급", ("grow",), "", "standard:크다")
    big = DictionaryEntry("2", "크다", "형용사", 2, "초급", ("big",), "", "standard:크다")
    assert len(distinct_words([grow, big])) == 1
    assert len(distinct_words([grow, replace(big, equivalents=("grow",), headword_key="b")])) == 2


def test_an_entry_without_a_headword_is_a_word_of_its_own():
    words = distinct_words([replace(TODAY_NOUN, headword_key=""), TODAY_ADVERB])
    assert [word.identity for word in words] == ["krdict:68206", "krdict:68207"]
    words = distinct_words([replace(entry, headword_key="") for entry in (WRITE, WEAR, BITTER)])
    assert [word.identity for word in words] == ["krdict:65172", "krdict:65173", "krdict:16488"]


def test_an_auxiliary_entry_belongs_to_the_word_of_its_headword():
    see, than = distinct_words([SEE, TRY, THAN])
    assert [entry.entry_id for entry in see.entries] == ["61190", "61191"]
    assert than.identity == "krdict:26847"


def test_two_entries_of_one_word_class_under_one_headword_are_refused():
    with pytest.raises(ValueError, match="krdict:65172 and krdict:65173 are two 동사 entries"):
        distinct_words([replace(WRITE, headword_key="same"), replace(WEAR, headword_key="same")])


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


def test_the_default_word_is_that_of_the_most_basic_entry_however_entries_are_joined():
    # an advanced noun, first in the dictionary, is one word with a basic counter; a basic noun
    # of another word stands between them (as in 섬 "straw sack", "island", the counter)
    sack = DictionaryEntry("11", "섬", "명사", 1, "고급", ("sack",), "", "standard:섬01")
    island = DictionaryEntry("12", "섬", "명사", 2, "초급", ("island",), "", "standard:섬03")
    counter = DictionaryEntry("13", "섬", "의존 명사", 3, "초급", ("seom",), "", "standard:섬01")
    joined = index_of(sack, island, counter)
    apart = index_of(*(replace(entry, headword_key="") for entry in (sack, island, counter)))
    for index in (joined, apart):
        assert index.default("섬", "") == "krdict:12"
        assert index.default("섬", tags.NOUN) == "krdict:12"
        assert index.default("섬", tags.NOUN, ("명사",)) == "krdict:12"
    # the counter asked for by its class is named by the first entry of its word
    assert joined.default("섬", tags.NOUN, ("의존 명사",)) == "krdict:11"
    assert apart.default("섬", tags.NOUN, ("의존 명사",)) == "krdict:13"


def test_a_words_class_and_level_come_from_its_most_basic_entry():
    # one word whose most basic entry is neither its first nor its last, as the first and as a
    # later word
    facts = {"눈": {"pos": "명사", "level": "고급", "origin_kind": "native", "sem": "body > eye"}}
    advanced = replace(EYE, level="고급", headword_key="key")
    basic = DictionaryEntry("9", "눈", "부사", 9, "중급", ("by eye",), "", "key")
    last = DictionaryEntry("10", "눈", "감탄사", 10, "고급", ("look",), "", "key")
    other = replace(MESH, homonym=0)
    for entries, origin, topic in (
        ([advanced, basic, last], "native", "body"),
        ([other, advanced, basic, last], UNKNOWN, UNKNOWN),
    ):
        index = index_of(*entries)
        source = WordFeatureSource(Lexicon([], words=index), facts)
        features = source.features_of_word_at_rank(index.canonical(basic.identity), 5)
        assert features.facts == (origin, "부사", "중급", topic)


def test_a_word_the_facts_file_lacks_still_has_its_own_class_and_level():
    # the facts file holds no pronouns: the index alone knows this one; "no entry" is for a word
    # that neither has
    index = index_of(DictionaryEntry("21", "우리", "대명사", 0, "초급", ("we",)))
    source = WordFeatureSource(Lexicon([], words=index), {})
    assert source.features_of_word_at_rank("krdict:21", 5).facts == (
        UNKNOWN,
        "대명사",
        "초급",
        UNKNOWN,
    )
    assert source.features_of_word_at_rank(spelled("클록"), 5).facts == (NO_ENTRY,) * 4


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


KRDICT_ROWS = """lemma,pos,homonym,sense,equivalent,definition,level,krdict_id
눈,명사,1,1,eye,,초급,72704
눈,명사,1,2,seeing ability; eye,,초급,72704
눈,명사,4,1,snow,,초급,20198
이,조사,7,1,i,,없음,86289
새,명사,1,1,bird,,,5
오늘,명사,1,1,today,,초급,68206
오늘,부사,2,1,today,,초급,68207
"""  # 이: grammar, not a content word; 새: no level given


@pytest.fixture
def dictionary(tmp_path):
    """A data directory with the dictionary and its table of headwords."""
    path = tmp_path / KRDICT_FILE
    path.parent.mkdir(parents=True)
    path.write_text(KRDICT_ROWS, encoding="utf-8")
    write_headwords(tmp_path, {"68206": TODAY, "68207": TODAY})
    return tmp_path


def test_the_index_is_loaded_from_the_dictionary_and_its_headwords(dictionary):
    index = WordIndex.load(dictionary)
    eye, snow = index.words("눈")
    assert eye.equivalents == ("eye", "seeing ability")
    assert snow.identity == "krdict:20198"
    assert index.words("이") == ()
    assert index.words("새")[0].most_basic_entry.level == "없음"
    assert [len(word.entries) for word in index.words("오늘")] == [2]
    write_headwords(dictionary)  # a table changed on disk is read again
    assert [len(word.entries) for word in WordIndex.load(dictionary).words("오늘")] == [1, 1]


def test_without_a_dictionary_the_index_is_empty(tmp_path):
    assert WordIndex.load(tmp_path).words("눈") == ()


def test_a_dictionary_without_a_fitting_table_of_headwords_is_refused(dictionary):
    table = dictionary / STANDARD_HEADWORDS_FILE
    rows = table.read_text(encoding="utf-8")
    table.write_text(rows + "68207,오늘,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="entry 68207 has two rows"):
        WordIndex.load(dictionary)
    table.write_text(rows.replace("72704,", "72705,"), encoding="utf-8")
    with pytest.raises(ValueError, match="1 entries have no row and 1 rows have no entry"):
        WordIndex.load(dictionary)
    table.write_text(rows.replace("72704,눈", "72704,새"), encoding="utf-8")
    with pytest.raises(ValueError, match="entry 72704 is '새' there and '눈' here"):
        WordIndex.load(dictionary)
    table.write_text(rows.replace("headword_key", "key"), encoding="utf-8")
    with pytest.raises(ValueError, match="has no column headword_key .*leveler lexicon headwords"):
        WordIndex.load(dictionary)
    table.write_text(rows.replace(f"68207,오늘,{TODAY}", "68207,오늘"), encoding="utf-8")
    with pytest.raises(ValueError, match="the row of entry 68207 is cut short"):
        WordIndex.load(dictionary)
    table.unlink()
    with pytest.raises(FileNotFoundError, match="leveler lexicon headwords"):
        WordIndex.load(dictionary)


# ---- the distinct word of a resolved unit (`Lexicon.resolve`) --------------------------------

FREQUENCY_ROWS = [
    Entry("눈", tags.NOUN, 300, "test", {"test": 300}, {}),
    Entry("사람", tags.NOUN, 40, "test", {"test": 40}, {}),
]


def resolved_unit(lexicon: Lexicon, form: str, tag: str) -> Resolved:
    """The one unit a single morpheme makes, resolved in `lexicon`."""
    (unit,) = units_from_morphs([Morph(form, tag, 0, len(form))])
    return lexicon.resolve(unit)


def test_a_resolved_unit_is_the_most_basic_word_its_dictionary_form_can_be():
    # two nouns of one headword: the advanced one comes first in the dictionary
    lexicon = Lexicon(FREQUENCY_ROWS, words=index_of(MESH, SNOW))
    snow = resolved_unit(lexicon, "눈", "NNG")
    assert (snow.lemma, snow.match) == ("눈", "exact")
    assert (snow.word, snow.part_words) == ("krdict:20198", ())
    assert scored_words(snow) == ["krdict:20198"]
    # a form the dictionary lacks is the word spelled so, matched in the lexicon or not
    assert resolved_unit(lexicon, "사람", "NNG").word == spelled("사람")
    unmatched = resolved_unit(lexicon, "클록", "NNG")
    assert (unmatched.match, unmatched.word) == ("none", spelled("클록"))
    # a unit that is never looked up is no word
    particle = resolved_unit(lexicon, "을", "JKO")
    assert (particle.match, particle.word, particle.part_words) == ("n/a", "", ())


def test_without_a_dictionary_a_resolved_unit_is_the_word_spelled_as_its_lemma():
    resolved = resolved_unit(Lexicon(FREQUENCY_ROWS), "눈", "NNG")
    assert (resolved.lemma, resolved.word, resolved.part_words) == ("눈", spelled("눈"), ())


def test_a_compound_is_the_word_spelled_as_written_and_each_part_is_identified():
    lexicon = Lexicon(FREQUENCY_ROWS, words=index_of(MESH, SNOW))
    resolver = Resolver(shared_analyser(READER_MODEL), lexicon)
    compound = resolver.fall_back(resolved_unit(lexicon, "눈사람", "NNG"))
    assert (compound.match, compound.lemma) == ("compound", "눈사람")
    assert [part.lemma for part in compound.parts] == ["눈", "사람"]
    assert compound.word == spelled("눈사람")
    assert compound.part_words == ("krdict:20198", spelled("사람"))
    assert scored_words(compound) == ["krdict:20198", spelled("사람")]  # scored by its parts
