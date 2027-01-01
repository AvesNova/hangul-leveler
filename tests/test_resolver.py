"""Fallbacks for words the lexicon does not match, on a tiny hand-built lexicon."""

from leveler.text.analyser import READER_MODEL, Morph, shared_analyser, units_from_morphs
from leveler.text.fallbacks import derive_adverb, split_compound
from leveler.text.lexicon.krdict import KrdictIndex
from leveler.text.lexicon.table import Entry, Lexicon
from leveler.text.lexicon.words import spelled
from leveler.text.resolver import Resolver
from leveler.text.scorer import COMPOUND_DISCOUNT, unit_reading_probability


def _entry(lemma, pos, rank):
    return Entry(lemma, pos, rank, "test", {"test": rank}, {})


LEXICON = Lexicon(
    [
        _entry("떨다", "PRED", 1500),
        _entry("손", "NOUN", 130),
        _entry("크다", "PRED", 60),
        _entry("어떻다", "PRED", 80),
        _entry("조용하다", "PRED", 900),
        _entry("전", "NOUN", 400),
        _entry("학생", "NOUN", 100),
        _entry("책상", "NOUN", 500),
        _entry("위", "NOUN", 90),
        _entry("엘리베이터", "NOUN", 2600),
        _entry("수", "NOUN", 9),
        _entry("개", "NOUN", 20),
        _entry("쪽", "NOUN", 273),
    ]
)


def _resolve(text, lexicon=LEXICON, names=frozenset()):
    resolver = Resolver(shared_analyser(), lexicon, names)
    return [r for r in resolver.resolve(text) if r.unit.category == "content"]


def _only(text, surface, **kwargs):
    """The one content unit of `text` written as `surface`."""
    (found,) = [
        r for r in _resolve(text, **kwargs) if "".join(m.form for m in r.unit.morphs) == surface
    ]
    return found


def test_derived_adverbs_use_their_base_word():
    quiet = _only("그는 조용히 웃었다.", "조용히")
    assert (quiet.lemma, quiet.match, quiet.matched_from) == ("조용하다", "derived", "조용히")
    assert quiet.entry.rank == 900
    lexicon = Lexicon([_entry("어떻다", "PRED", 80), _entry("가깝다", "PRED", 700),
                       _entry("많다", "PRED", 30)])  # fmt: skip
    for adverb, base in [("어떻게", "어떻다"), ("가까이", "가깝다"), ("많이", "많다")]:
        derived = derive_adverb(lexicon, adverb, "ADV")
        assert derived is not None and derived.lemma == base
    assert derive_adverb(lexicon, "어떻게", "NOUN") is None  # only adverbs
    assert derive_adverb(lexicon, "깨끗이", "ADV") is None  # no 깨끗하다 / 깨끗다 in the lexicon


def test_compound_is_the_product_of_its_parts():
    (unit,) = units_from_morphs([Morph("전학생", "NNG", 0, 3)])
    resolver = Resolver(shared_analyser(READER_MODEL), LEXICON)
    r = resolver.fall_back(LEXICON.resolve(unit))
    assert r.match == "compound"
    assert [e.lemma for e in r.parts] == ["전", "학생"]
    assert (r.word, r.part_words) == (spelled("전학생"), (spelled("전"), spelled("학생")))
    probabilities = {spelled("전"): 0.9, spelled("학생"): 0.5}
    assert (
        unit_reading_probability(r, lambda word, *_: probabilities.get(word))
        == COMPOUND_DISCOUNT * 0.9 * 0.5
    )
    assert (
        unit_reading_probability(r, lambda word, *_: {spelled("전"): 0.9}.get(word)) == 0.0
    )  # an unknown part: unknown


def test_proper_nouns_are_never_split_into_compounds():
    # names split into common pieces would look known; the book glossary decides them
    (unit,) = units_from_morphs([Morph("전학생", "NNP", 0, 3)])
    resolver = Resolver(shared_analyser(READER_MODEL), LEXICON)
    assert resolver.fall_back(LEXICON.resolve(unit)).match == "none"


def test_compound_needs_every_part_in_the_lexicon():
    assert [e.lemma for e in split_compound(LEXICON, "책상위")] == ["책상", "위"]  # no space
    assert split_compound(LEXICON, "전쿠키") is None
    assert split_compound(LEXICON, "학") is None


def test_typo_is_corrected_to_the_one_frequent_neighbour():
    r = _only("엘레베이터를 탔다.", "엘레베이터")
    assert (r.lemma, r.match, r.matched_from) == ("엘리베이터", "corrected", "엘레베이터")
    assert r.rank == 2600


def test_typo_correction_is_conservative():
    lexicon = Lexicon([*LEXICON.entries.values(), _entry("엘리베이터", "NOUN", 2600),
                       _entry("엘레베이타", "NOUN", 2700)])  # fmt: skip
    assert (
        _only("엘레베이터를 탔다.", "엘레베이터", lexicon=lexicon).match == "none"
    )  # two neighbours: a tie
    assert (
        _only("쿠키를 먹었다.", "쿠키").match == "none"
    )  # too short to correct (and no neighbour)
    krdict = Lexicon(
        list(LEXICON.entries.values()), krdict=KrdictIndex({"엘레베이터": {"NOUN": "중급"}})
    )
    assert (
        _only("엘레베이터를 탔다.", "엘레베이터", lexicon=krdict).match == "none"
    )  # a real KRDict word


def test_kiwi_lemma_error_is_repaired_from_an_alternative_analysis():
    resolver = Resolver(shared_analyser(READER_MODEL), LEXICON)
    found = [r for r in resolver.resolve("손을 떠느라 컵을 놓쳤다.") if r.lemma == "떨다"]
    assert [(r.match, r.matched_from) for r in found] == [("exact", "떠다")]
    assert "떠다" not in {r.lemma for r in resolver.resolve("손을 떠느라")}


def test_lemma_in_krdict_is_not_repaired():
    krdict = KrdictIndex({"떠다": {"PRED": "고급"}})
    lexicon = Lexicon(list(LEXICON.entries.values()), krdict=krdict)
    lemmas = {
        r.lemma for r in Resolver(shared_analyser(READER_MODEL), lexicon).resolve("손을 떠느라")
    }
    assert "떠다" in lemmas


def test_word_class_fallback_prefers_krdict_level_over_another_pos_rank():
    krdict = KrdictIndex({"수": {"NOUN": "초급", "DET": "중급"}})
    lexicon = Lexicon([_entry("수", "NOUN", 9)], krdict=krdict)
    entry, how = lexicon.lookup("수", "DET")
    assert how == "krdict-pos" and entry.rank is None and entry.levels == {"krdict": "중급"}
    assert lexicon.lookup("수", "NOUN")[1] == "exact"
    plain = Lexicon([_entry("수", "NOUN", 9)])
    assert plain.lookup("수", "DET")[1] == "other-pos"  # nothing better: cross POS


# --- word evidence and the join rule ------------------------------------------------------


def test_word_evidence_levels_and_is_word():
    lexicon = Lexicon(
        [
            _entry("자주", "ADV", 30000),
            _entry("아주먼", "NOUN", 30001),
            _entry("목록만", "NOUN", None),
        ],
        krdict=KrdictIndex({"사전어": {"NOUN": "초급"}, "자주": {"ADV": "초급"}}),
    )
    assert lexicon.word_evidence("사전어") == "dictionary"
    assert lexicon.word_evidence("자주") == "dictionary"  # KRDict wins over frequency
    assert Lexicon([_entry("자주", "ADV", 30000)]).word_evidence("자주") == "frequent"
    assert lexicon.word_evidence("아주먼") == "tail"
    assert lexicon.word_evidence("목록만") == "tail"  # a row without a rank is no evidence
    assert lexicon.word_evidence("어디에도") == "none"
    assert [lexicon.is_word(w) for w in ("사전어", "자주", "아주먼", "어디에도")] == [
        True, True, False, False,
    ]  # fmt: skip


def _joined(text, entries, krdict):
    lexicon = Lexicon(entries, krdict=KrdictIndex(krdict))
    resolver = Resolver(shared_analyser(READER_MODEL), lexicon)
    return [r for r in resolver.resolve(text) if r.unit.category == "content"]


def test_a_run_that_is_a_dictionary_word_is_shown_as_one_unit():
    krdict = {"오색찬란하다": {"PRED": "고급"}, "사나워지다": {"PRED": "중급"}}
    entries = [_entry("찬란하다", "PRED", 9000), _entry("오색찬란하다", "PRED", 20000)]
    (word,) = [r for r in _joined("오색찬란한 불빛", entries, krdict) if "오색" in r.lemma]
    assert word.lemma == "오색찬란하다"
    assert [m.form for m in word.unit.morphs][0] == "오색"
    assert word.entry is not None and word.rank == 20000  # a real resolution, for scoring
    kiwi_split = [r.lemma for r in _joined("오색찬란한 불빛", entries, {})]
    assert "오색찬란하다" in kiwi_split  # frequent enough (rank <= 30000) without KRDict too


def test_auxiliary_and_connective_endings_join_inside_one_word():
    krdict = {"사나워지다": {"PRED": "중급"}}
    lemmas = [r.lemma for r in _joined("바람이 사나워졌다.", [], krdict)]
    assert "사나워지다" in lemmas and "사납다" not in lemmas
    spaced = [r.lemma for r in _joined("바람이 사나워 졌다.", [], krdict)]
    assert "사나워지다" not in spaced  # never across a space


def test_a_lemma_only_in_the_rare_tail_does_not_join():
    entries = [_entry("오색찬란하다", "PRED", 63000)]
    lemmas = [r.lemma for r in _joined("오색찬란한 불빛", entries, {})]
    assert "오색찬란하다" not in lemmas


def test_names_never_join():
    lexicon = Lexicon([], krdict=KrdictIndex({"도윤있다": {"PRED": "초급"}}))
    resolver = Resolver(shared_analyser(READER_MODEL), lexicon, frozenset({"도윤"}))
    assert all("도윤있다" != r.lemma for r in resolver.resolve("도윤있다"))


def test_a_quotative_ending_never_joins_into_one_word():
    from leveler.text.resolver import _JOINING_ENDINGS

    assert "다고" not in _JOINING_ENDINGS and "ㄴ다고" not in _JOINING_ENDINGS
    assert {"아", "어"} <= _JOINING_ENDINGS
